// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-independent emission frame construction for low functions.
//
// The emission frame is the shared producer contract for low emitters: it runs
// the scheduler and allocator over one prepared target-low function and returns
// the arena-owned frame that packet emitters consume. Its nested tables are
// compiler-owned state from that single construction. It assumes ordinary pass
// pipelines have already prepared the low IR. This layer does not run
// source optimization passes, emit bytes, text, JSON, or target artifacts.
// Native placement trials use the scheduler and allocator's retained costs
// and restore the accepted frame when a proposed movement is unprofitable.
// Each target emitter owns artifact decisions.

#ifndef LOOM_CODEGEN_LOW_FRAME_H_
#define LOOM_CODEGEN_LOW_FRAME_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation.h"
#include "loom/codegen/low/allocation_materialization.h"
#include "loom/codegen/low/loop_execution.h"
#include "loom/codegen/low/loop_placement.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/codegen/low/planning_statistics.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/codegen/low/storage_lease.h"
#include "loom/error/emitter.h"
#include "loom/ir/ir.h"
#include "loom/target/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

// Computes the immutable residency view for one target-bound function snapshot.
// Called once after target resolution and storage inventory, before scheduling.
// Frame construction rejects a targetless function before calling the query.
// The target interprets retained facts only; it does not inspect IR or retain
// pass state. The returned model is borrowed and must outlive the frame.
typedef loom_target_residency_view_t (
    *loom_low_emission_frame_residency_query_fn_t)(
    const loom_low_resolved_target_t* target,
    const loom_low_storage_layout_space_sizes_t* storage_sizes);

// Options controlling emission frame construction for one low function.
typedef struct loom_low_emission_frame_options_t {
  // Descriptor registry available to scheduling and allocation.
  const loom_low_descriptor_registry_t* descriptor_registry;
  // Optional already resolved function target. This carries producer-owned
  // descriptor/profile facts directly into the model without resolving them a
  // second time. When present, |function_target_facts| is ignored.
  const loom_low_resolved_target_t* resolved_target;
  // Optional borrowed invocation-refined facts for the function. These facts
  // already include the function contract and remain immutable for the build.
  // When omitted, frame construction resolves the target from authored IR.
  const loom_target_facts_t* function_target_facts;
  // Optional analysis-derived memory summaries for the scheduled low function.
  const loom_low_memory_access_map_t* memory_accesses;
  // Optional producer-proven execution counts for natural Low loops.
  const loom_low_loop_execution_map_t* loop_execution;
  // Optional target query for the function-local residency view. Its presence
  // requires concrete target facts for the function.
  loom_low_emission_frame_residency_query_fn_t residency_query;
  // Optional target-provided descriptor pair-affinity table.
  loom_low_schedule_pair_affinity_list_t schedule_pair_affinities;
  // Immutable instruction preferences for the selected representation contract.
  loom_low_placement_instruction_preferences_t instruction_preferences;
  // Optional target-provided implicit state reads for structural low
  // materializations that emit target packets without descriptor rows.
  loom_low_schedule_structural_state_read_list_t
      schedule_structural_state_reads;
  // Optional target-provided schedule models for structural low operations
  // that emit native packets without descriptor rows.
  loom_low_schedule_structural_model_list_t schedule_structural_models;
  // Candidate selection strategy used by the scheduler.
  loom_low_schedule_strategy_t schedule_strategy;
  // Optional structured scheduler feedback to emit.
  loom_low_schedule_diagnostic_flags_t schedule_diagnostic_flags;
  // Schedule retention requested by the final instruction emitter.
  loom_low_schedule_flags_t schedule_flags;
  // Repair-owned loop latches using source order and whole update payloads.
  iree_bitmap_t ordered_latches;
  // Allocation retention requested by downstream target planning.
  loom_low_allocation_flags_t allocation_flags;
  // Whether the current function snapshot contains traffic introduced by an
  // earlier allocation-repair iteration.
  bool has_allocation_repair;
  // Explicit per-class register budgets passed to scheduling and allocation.
  const loom_low_allocation_budget_t* allocation_budgets;
  // Number of entries in |allocation_budgets|.
  iree_host_size_t allocation_budget_count;
  // Fixed locations for precolored SSA values passed to allocation.
  const loom_low_allocation_fixed_value_t* allocation_fixed_values;
  // Number of entries in |allocation_fixed_values|.
  iree_host_size_t allocation_fixed_value_count;
  // Borrowed incoming locations indexed by formal argument, passed unchanged
  // through allocation repair. These constrain entry, not SSA lifetimes.
  const loom_low_allocation_abi_location_t* allocation_entry_locations;
  // Number of entries in |allocation_entry_locations|.
  iree_host_size_t allocation_entry_location_count;
  // Sparse invocation-entry coordinates for non-argument SSA values, passed
  // unchanged through allocation repair.
  const loom_low_allocation_entry_value_t* allocation_entry_values;
  // Number of entries in |allocation_entry_values|.
  iree_host_size_t allocation_entry_value_count;
  // Borrowed outgoing locations indexed by function result, passed unchanged
  // through allocation repair. These constrain exits, not SSA lifetimes.
  const loom_low_allocation_abi_location_t* allocation_exit_locations;
  // Number of entries in |allocation_exit_locations|.
  iree_host_size_t allocation_exit_location_count;
  // Callee convention facts consumed before allocation in every repair round.
  loom_low_call_contract_provider_t call_contracts;
  // Storage spaces supported by synchronous final transport in this emitter.
  // This does not authorize hiding asynchronous target instructions in moves.
  loom_low_storage_space_set_t synchronous_storage_spaces;
  // Whole-function target-owned location ranges passed to allocation.
  const loom_low_allocation_reserved_range_t* allocation_reserved_ranges;
  // Number of entries in |allocation_reserved_ranges|.
  iree_host_size_t allocation_reserved_range_count;
  // Optional target storage-lease provider queried over the final schedule
  // before allocation.
  const loom_low_storage_lease_provider_t* storage_lease_provider;
  // Optional structured allocation feedback to emit.
  loom_low_allocation_diagnostic_flags_t allocation_diagnostic_flags;
  // Structured diagnostic emitter shared by scheduling and allocation.
  iree_diagnostic_emitter_t emitter;
  // Optional caller-owned coarse planning statistics output. The build resets
  // and populates this record without scanning completed tables.
  loom_low_planning_statistics_t* statistics;
} loom_low_emission_frame_options_t;

// Emission-ready production frame for one prepared target-low function. The
// frame and its nested tables borrow from the caller-provided module and arena.
typedef struct loom_low_emission_frame_t {
  // Module containing the prepared low function.
  const loom_module_t* module;
  // Prepared target-low function operation.
  const loom_op_t* function_op;
  // Resolved target context shared by the nested schedule/allocation tables.
  loom_low_resolved_target_t target;
  // Residency policy and fixed ceiling used by this frame and its comparisons.
  loom_target_residency_view_t residency;
  // Schedule table for the prepared function.
  loom_low_schedule_table_t schedule;
  // Allocation table for the prepared function.
  loom_low_allocation_table_t allocation;
  // Distinct spill reservations created across repairs while reaching this
  // frame.
  uint64_t materialized_spill_storage_count;
  // Total reserved spill bytes after reuse, excluding inter-reservation
  // padding.
  uint64_t materialized_spill_storage_bytes;
  // Strongest byte alignment required by materialized spill storage.
  uint64_t materialized_spill_storage_minimum_alignment;
  // Cumulative spill stores materialized while reaching this frame.
  uint64_t materialized_spill_store_count;
  // Cumulative materialized spill-store byte traffic.
  uint64_t materialized_spill_store_bytes;
  // Cumulative spill reloads materialized while reaching this frame.
  uint64_t materialized_reload_count;
  // Cumulative materialized spill-reload byte traffic.
  uint64_t materialized_reload_bytes;
  // Materialized spill records retained while reaching this frame.
  loom_low_allocation_materialized_spill_list_t materialized_spills;
} loom_low_emission_frame_t;

// Summary from target structural spill-traffic lowering.
typedef struct loom_low_emission_frame_lower_spill_traffic_result_t {
  // Number of user-facing diagnostics emitted while lowering spill traffic.
  uint32_t error_count;
  // True when target lowering replaced at least one spill or reload operation.
  bool lowered_traffic;
  // Scratch-arena-owned helper value IDs created by target lowering that
  // require registers during subsequent allocation rounds.
  // The frame retains the original spill-plan values independently.
  const loom_value_id_t* required_register_value_ids;
  // Number of entries in |required_register_value_ids|.
  iree_host_size_t required_register_value_count;
  // Scratch-arena-owned IDs for fresh register values whose definitions write
  // physical storage outside their semantic execution domain. The frame
  // retains these facts across repair rounds.
  const loom_value_id_t* expanded_execution_value_ids;
  // Number of entries in |expanded_execution_value_ids|.
  iree_host_size_t expanded_execution_value_count;
  // Scratch-arena-owned IDs for target-created, single-result definitions
  // private to one consumer setup chain. The frame retains their per-user
  // placement across subsequent scheduling rounds.
  const loom_value_id_t* per_user_placement_value_ids;
  // Number of entries in |per_user_placement_value_ids|.
  iree_host_size_t per_user_placement_value_count;
} loom_low_emission_frame_lower_spill_traffic_result_t;

// Target callback that rewrites structural low.spill/low.reload traffic into
// target packets before the next emission-frame scheduling/allocation round.
// Its facts replace the generic materializer's facts for that traffic. Every
// register value created by the rewrite must be returned as a required-register
// value so target spill helpers cannot recursively spill. Existing store
// payloads remain independently spillable; the frame separately retains values
// whose own spill plans have already been materialized.
// Definitions reported in |expanded_execution_value_ids| must acquire fresh
// storage at their own definition point. Values reported in
// |per_user_placement_value_ids| must also appear in
// |required_register_value_ids|, be the sole results of their definitions, and
// be private to one consumer setup chain.
typedef iree_status_t (*loom_low_emission_frame_lower_spill_traffic_fn_t)(
    void* user_data, loom_module_t* module, loom_op_t* low_func_op,
    iree_diagnostic_emitter_t emitter, iree_arena_allocator_t* arena,
    loom_low_emission_frame_lower_spill_traffic_result_t* out_result);

// Target callback for restrictions that depend on the final spill-free frame.
// Register allocation already enforces every operand's low-subset bound.
typedef iree_status_t (*loom_low_emission_frame_validate_fn_t)(
    void* user_data, const loom_low_emission_frame_t* frame,
    iree_arena_allocator_t* arena, bool* out_accepted);

typedef enum loom_low_spill_schedule_policy_e {
  LOOM_LOW_SPILL_SCHEDULE_NONE = 0,
  // Keep the issue model and try dependency-ready source order for local
  // spills in blocks that fit or return a loop's sole backedge payload.
  // Accept a spill-free trial, or a cheaper plan for whole loop updates.
  LOOM_LOW_SPILL_SCHEDULE_LOCAL_SPILLS,
  // Compare one alternate order before mutating the IR for that allocation.
  // On initial unspillable bank overflow, accept a spill-free pressure order
  // before recreating any producers. Otherwise preserve the original repair.
  // On the first predicted memory traffic, try dependency-ready source
  // order. Prefer avoiding memory spills. When fewer stack transfers
  // require more repeated definitions, compare their excess writes and
  // the number of displaced live ranges.
  LOOM_LOW_SPILL_SCHEDULE_COMPARE_TRAFFIC,
} loom_low_spill_schedule_policy_t;

// Options controlling final spill-free emission frame construction.
typedef struct loom_low_emission_frame_spill_free_options_t {
  // Alternative schedule considered before allocation repair.
  loom_low_spill_schedule_policy_t schedule_policy;
  // Materialization contract used when final allocation exposes new spills.
  loom_low_allocation_materialization_options_t materialization_options;
  // Target-owned lowering callback for authored or generic spill traffic.
  // Target-planned materialization uses this only for authored traffic present
  // before the first frame.
  loom_low_emission_frame_lower_spill_traffic_fn_t lower_spill_traffic;
  // Caller-owned data passed to |lower_spill_traffic|.
  void* lower_spill_traffic_user_data;
  // Optional target cost query used by reversible loop placement.
  loom_low_loop_placement_cost_query_fn_t loop_placement_cost_query;
  // Caller-owned data passed to |loop_placement_cost_query|.
  void* loop_placement_cost_query_user_data;
  // Optional final target validation callback.
  loom_low_emission_frame_validate_fn_t validate_frame;
  // Caller-owned data passed to |validate_frame|.
  void* validate_frame_user_data;
} loom_low_emission_frame_spill_free_options_t;

// Schedules, allocates, and validates one target-low function for target
// emitters. This path synthesizes a physical allocation and therefore admits
// only functions with an absent or virtual allocation mode. Assigned or fixed
// modes emit a semantic diagnostic and return OK with |out_accepted| false;
// a caller accepting those modes must carry their retained allocation table.
// Targetless Low has no machine schedule model and is likewise rejected before
// scheduling; callers must provide authored or invocation-refined target facts.
// |arena| must outlive |out_frame|. Schedule or allocation diagnostics return a
// partial frame with the corresponding table |error_count| set and
// |out_accepted| false; later emission stages have not consumed that frame.
// Infrastructure failures return a status and also leave |out_accepted| false.
iree_status_t loom_low_emission_frame_build(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* options,
    iree_arena_allocator_t* arena, loom_low_emission_frame_t* out_frame,
    bool* out_accepted);

// Builds an emission frame and greedily materializes target-lowerable spill
// traffic until the final frame contains no spill assignments or spill plans.
// Static storage reservations first move to the entry prefix in declaration
// order. Repair appends new reservations so target-lowered offsets stay stable.
// Each iteration materializes the accepted allocation snapshot as a batch.
// Materialized plan values enter a monotonic required-register set. A target
// may select final traffic recipes from the immutable batch before mutation or
// lower generic traffic afterward; either path publishes its helper values into
// that same set. Each batch therefore retires distinct spillable program
// values, and allocation reports an unsatisfiable required set instead of using
// an arbitrary iteration ceiling. The batch plan captures current IR once and
// applies its accepted traffic in retained execution order.
//
// Like loom_low_emission_frame_build, this path synthesizes allocation and
// admits only absent or virtual allocation modes. It rejects assigned or fixed
// modes before spill lowering or other IR mutation.
// Materialization and final-frame validation diagnostics return OK with
// |out_accepted| false. Allocation diagnostics may return a partial frame
// containing the schedule and allocation failure table for reporting. Later
// emission stages have not validated that frame. A diagnostic emitter is
// optional and does not control the semantic result. Both option structures
// are required compiler-owned inputs.
iree_status_t loom_low_emission_frame_build_spill_free(
    loom_module_t* module, loom_op_t* low_func_op,
    const loom_low_emission_frame_options_t* frame_options,
    const loom_low_emission_frame_spill_free_options_t* spill_free_options,
    iree_arena_allocator_t* arena, loom_low_emission_frame_t* out_frame,
    bool* out_accepted);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_FRAME_H_
