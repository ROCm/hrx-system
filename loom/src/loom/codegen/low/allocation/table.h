// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Completed allocation tables and read-only table queries.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_TABLE_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_TABLE_H_

#include "iree/base/api.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/move.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/function_requirements.h"
#include "loom/codegen/low/placement.h"
#include "loom/codegen/low/register_requirements.h"
#include "loom/codegen/low/storage_layout.h"
#include "loom/codegen/low/storage_lease.h"
#include "loom/codegen/low/storage_transport.h"
#include "loom/codegen/low/target_binding.h"
#include "loom/ir/ir.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/cfg_loop.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_allocation_storage_lease_unit_index_t
    loom_low_allocation_storage_lease_unit_index_t;

enum loom_low_allocation_flag_bits_e {
  // Retain coalesced branch inputs indexed by destination value ordinal.
  LOOM_LOW_ALLOCATION_FLAG_RETAIN_COALESCED_INCOMING_INDEX = 1u << 0,
  // Retain storage-release action chains indexed by insertion schedule node.
  LOOM_LOW_ALLOCATION_FLAG_RETAIN_STORAGE_RELEASE_ACTION_INDEX = 1u << 1,
  // Register-only repairs exhausted a class with deferred spill transfers.
  LOOM_LOW_ALLOCATION_FLAG_ALLOW_DEFERRED_SPILLS = 1u << 2,
};
typedef uint32_t loom_low_allocation_flags_t;

#define LOOM_LOW_ALLOCATION_EDGE_COPY_INDEX_NONE UINT32_MAX

typedef enum loom_low_allocation_remark_kind_e {
  // Unknown or uninitialized remark kind.
  LOOM_LOW_ALLOCATION_REMARK_UNKNOWN = 0,
  // An interval could not fit in the configured register budget.
  LOOM_LOW_ALLOCATION_REMARK_SPILL = 1,
} loom_low_allocation_remark_kind_t;

enum loom_low_allocation_copy_kind_e {
  // Unknown or uninitialized copy decision kind.
  LOOM_LOW_ALLOCATION_COPY_UNKNOWN = 0,
  // The copy source and result share one assigned location.
  LOOM_LOW_ALLOCATION_COPY_COALESCED = 1,
  // The copy must remain a target move/copy after allocation.
  LOOM_LOW_ALLOCATION_COPY_MATERIALIZED = 2,
};
typedef uint16_t loom_low_allocation_copy_kind_t;

typedef enum loom_low_allocation_value_scratch_flag_bits_e {
  // The lease acquired the module value-ordinal scratch map and must release
  // it.
  LOOM_LOW_ALLOCATION_VALUE_SCRATCH_FLAG_ACQUIRED = 1u << 0,
} loom_low_allocation_value_scratch_flag_bits_t;

// Bitset of loom_low_allocation_value_scratch_flag_bits_t values.
typedef uint16_t loom_low_allocation_value_scratch_flags_t;

// Allocation decision facts retained for pressure repair and reporting.
typedef struct loom_low_allocation_remark_t {
  // Remark category.
  loom_low_allocation_remark_kind_t kind;
  // Assignment index associated with this remark.
  uint32_t assignment_index;
  // Budget that was exceeded, or UINT32_MAX when no fixed budget was active.
  uint32_t budget_units;
  // Units requested by the assignment.
  uint32_t required_units;
} loom_low_allocation_remark_t;

// Spill materialization plan for one spilled assignment.
typedef struct loom_low_allocation_spill_plan_t {
  // SSA value represented by the spilled assignment.
  loom_value_id_t value_id;
  // Spilled assignment index in |assignments|.
  uint32_t assignment_index;
  // Spill slot ordinal assigned to this interval.
  uint32_t slot_index;
  // Storage space used by the spill slot.
  loom_low_spill_slot_space_t slot_space;
  // Slot size in bytes.
  uint32_t byte_size;
  // Required slot alignment in bytes.
  uint32_t byte_alignment;
  // Predicted stores needed by the current synthetic spill plan. Actual
  // materialization may differ after earlier spill rewrites in the same frame.
  uint32_t store_count;
  // Predicted operand-use reloads in the current synthetic spill plan. Actual
  // materialization may differ after earlier spill rewrites in the same frame.
  uint32_t reload_count;
  // Defined register parts for a partial value; zero denotes a complete value.
  // Native transport preserves exactly these parts without reading other bits.
  uint32_t defined_parts;
} loom_low_allocation_spill_plan_t;

// Distinct fixed retained-read blockers encountered by spilled assignments, in
// spill-decision order. Each assignment attempt owns its list independently of
// the immutable fixed-value facts shared by alternative colorings. An index is
// present iff it is the last entry or its successor is nonzero.
typedef struct loom_low_allocation_retained_fixed_values_t {
  // Arena-owned successors indexed by fixed value; each successor is encoded
  // as index plus one. Zero terminates the list and marks absent non-tail
  // entries. NULL for an empty list; otherwise sized to the fixed-value count.
  uint32_t* next_indices_plus_one;
  // First fixed-value index plus one, or zero for an empty list.
  uint32_t first_index_plus_one;
  // Last fixed-value index plus one, or zero for an empty list.
  uint32_t last_index_plus_one;
} loom_low_allocation_retained_fixed_values_t;

// Copy/coalescing decision for one low.copy op.
typedef struct loom_low_allocation_copy_decision_t {
  // Source SSA value consumed by the low.copy op.
  loom_value_id_t source_value_id;
  // Result SSA value produced by the low.copy op.
  loom_value_id_t result_value_id;
  // Assignment index for |source_value_id|.
  uint32_t source_assignment_index;
  // Assignment index for |result_value_id|.
  uint32_t result_assignment_index;
  // Whether allocation coalesced or must materialize the copy.
  loom_low_allocation_copy_kind_t kind;
} loom_low_allocation_copy_decision_t;

// Copy required to materialize one Low direct-branch payload into a destination
// block argument location.
typedef struct loom_low_allocation_edge_copy_t {
  // Operand index in the owning Low direct-branch payload.
  uint16_t payload_index;
  // Coalesced segments forward source storage; materialized segments read
  // their source before establishing the destination value.
  loom_low_allocation_copy_kind_t kind;
  // Function-local value ordinal providing this copied segment. A decomposed
  // aggregate may name a constituent rather than the entire branch operand.
  loom_value_ordinal_t source_ordinal;
  // Function-local ordinal of the destination block argument.
  loom_value_ordinal_t destination_ordinal;
  // Previous coalesced edge-copy index for |destination_ordinal|, or
  // LOOM_LOW_ALLOCATION_EDGE_COPY_INDEX_NONE when absent or materialized.
  uint32_t next_coalesced_incoming_copy_index;
  // Assignment index for |destination_ordinal|.
  uint32_t destination_assignment_index;
  // Unit offset inside the source assignment.
  uint32_t source_unit_offset;
  // Unit offset inside the destination assignment.
  uint32_t destination_unit_offset;
  // Number of assignment units copied by this segment.
  uint32_t unit_count;
} loom_low_allocation_edge_copy_t;

static_assert(sizeof(loom_low_allocation_edge_copy_t) == 32,
              "edge-copy segments must retain their compact allocation shape");

// Consecutive straight-line blocks reading an optional loop reload. Every
// traversal reaches all of them in order before it can issue another reload.
typedef struct loom_low_loop_reload_readers_t {
  // First block in the guaranteed path.
  uint16_t first_block;
  // Exclusive block limit, or zero when no pending reload was identified.
  uint16_t block_limit;
} loom_low_loop_reload_readers_t;

// Contiguous edge-copy group for one Low direct-branch terminator.
typedef struct loom_low_allocation_edge_copy_group_t {
  // Low direct-branch terminator that owns this outgoing edge.
  const loom_op_t* terminator_op;
  // Source-order ordinal of |terminator_op| in its low function body.
  uint32_t source_ordinal;
  // Shared readers of pending loop inputs issued on this edge.
  loom_low_loop_reload_readers_t reload_readers;
  // First edge-copy record for |terminator_op|.
  iree_host_size_t copy_start;
  // Number of edge-copy records for |terminator_op|.
  iree_host_size_t copy_count;
  // Final sequential physical moves emitted before |terminator_op|.
  loom_low_move_group_t move_group;
} loom_low_allocation_edge_copy_group_t;

// The high bit of an exact packet-transfer relation index distinguishes a
// materialized run from a forwarded run. Placement relation tables use the
// remaining compact index domain.
#define LOOM_LOW_ALLOCATION_PACKET_TRANSFER_MATERIALIZED_BIT \
  UINT32_C(0x80000000)
#define LOOM_LOW_ALLOCATION_PACKET_TRANSFER_RELATION_INDEX_MASK \
  UINT32_C(0x7FFFFFFF)

// One maximal live run within an exact packet-local structural transfer.
//
// The referenced placement relation owns the source/result value ordinals and
// base unit offsets. Uniform groups retain no rows; this table exists only when
// allocation split one group across forwarded, materialized, or dead units.
typedef struct loom_low_allocation_packet_transfer_t {
  // Placement relation index with MATERIALIZED_BIT set for a physical copy.
  uint32_t encoded_relation_index;
  // Unit offset within the placement relation.
  uint32_t relation_unit_offset;
  // Number of consecutive live units with the same transfer kind.
  uint32_t unit_count;
} loom_low_allocation_packet_transfer_t;

static_assert(
    sizeof(loom_low_allocation_packet_transfer_t) == 12,
    "packet transfer runs must retain their compact allocation shape");

static inline uint32_t loom_low_allocation_packet_transfer_relation_index(
    const loom_low_allocation_packet_transfer_t* transfer) {
  return transfer->encoded_relation_index &
         LOOM_LOW_ALLOCATION_PACKET_TRANSFER_RELATION_INDEX_MASK;
}

static inline bool loom_low_allocation_packet_transfer_is_materialized(
    const loom_low_allocation_packet_transfer_t* transfer) {
  return (transfer->encoded_relation_index &
          LOOM_LOW_ALLOCATION_PACKET_TRANSFER_MATERIALIZED_BIT) != 0;
}

enum loom_low_allocation_packet_transfer_group_flag_bits_e {
  // At least one result range forwards its source dependency.
  LOOM_LOW_ALLOCATION_PACKET_TRANSFER_GROUP_FLAG_FORWARDED = 1u << 0,
  // At least one result range is materialized by a physical move.
  LOOM_LOW_ALLOCATION_PACKET_TRANSFER_GROUP_FLAG_MATERIALIZED = 1u << 1,
  // The group indexes exact packet-transfer rows. Uniform groups omit them.
  LOOM_LOW_ALLOCATION_PACKET_TRANSFER_GROUP_FLAG_EXACT = 1u << 2,
};
typedef uint8_t loom_low_allocation_packet_transfer_group_flags_t;

// Final transfer facts for one packet-local parallel move operation.
typedef struct loom_low_allocation_packet_move_group_t {
  // Source-order ordinal of the owning low.copy, low.move, low.slice, or
  // low.concat.
  uint32_t source_ordinal;
  // First exact row in the allocation's packet-transfer table.
  uint32_t transfer_start;
  // Number of exact rows, or zero for a uniform or dead group.
  uint32_t transfer_count;
  // Structural placement cause that produced the group.
  loom_low_placement_cause_t cause;
  // Forwarded, materialized, and exact-range facts for the group.
  loom_low_allocation_packet_transfer_group_flags_t transfer_flags;
  // Final sequential physical moves emitted by the owning operation.
  loom_low_move_group_t move_group;
} loom_low_allocation_packet_move_group_t;

#if UINTPTR_MAX == UINT64_MAX
static_assert(sizeof(loom_low_allocation_packet_move_group_t) == 48,
              "packet transfer groups must retain their compact shape");
#else
static_assert(sizeof(loom_low_allocation_packet_move_group_t) == 32,
              "packet transfer groups must retain their compact shape");
#endif  // UINTPTR_MAX == UINT64_MAX

// Call transport belongs to the call that consumes the arguments. Each group
// indexes the allocation's common move and cycle-scratch tables after parallel
// move resolution.
typedef struct loom_low_allocation_call_moves_t {
  // Source-order ordinal of the retained low.func.call.
  uint32_t source_ordinal;
  // Complete semantic argument count, including storage ABI operands.
  uint16_t argument_count;
  // Complete semantic result count, including storage ABI results.
  uint16_t result_count;
  // Register and call-packet transport before transferring control.
  loom_low_move_group_t arguments;
  // Register and call-packet transport after the callee returns.
  loom_low_move_group_t results;
} loom_low_allocation_call_moves_t;

// Return transport belongs to the exit that produces the function results.
// The group indexes the allocation's common move and cycle-scratch tables after
// parallel move resolution.
typedef struct loom_low_allocation_exit_moves_t {
  // Source-order ordinal of the owning low.return.
  uint32_t source_ordinal;
  // Complete semantic result count, including storage ABI results.
  uint16_t result_count;
  // Register transport immediately before leaving the function body.
  loom_low_move_group_t results;
} loom_low_allocation_exit_moves_t;

// Assignment-backed storage lease over target-visible physical units.
//
// Each record corresponds to one entry in |storage_leases.records|. The lease
// record names the scheduled packet attachment and target release class; this
// allocation-side record names the concrete assignment subrange that must
// remain unavailable for incompatible reuse while the lease is active.
// Provisional spilled assignments have an empty lease ending at zero; spill
// materialization and frame rebuilding establish their final register leases.
typedef struct loom_low_allocation_storage_lease_t {
  // Index into |storage_leases.records|.
  uint32_t lease_record_index;
  // Assignment carrying the leased value.
  uint32_t assignment_index;
  // SSA value whose assignment owns the leased units.
  loom_value_id_t value_id;
  // Write point immediately after the issuing packet reads its inputs.
  uint32_t start_point;
  // Program point where allocation may reuse the leased units, or zero for a
  // provisional spilled assignment with no physical reservation.
  uint32_t end_point;
  // Release action covering this lease, or STORAGE_RELEASE_ACTION_INDEX_NONE.
  uint32_t release_action_index;
  // Descriptor-set-local register class owning the leased units.
  uint16_t descriptor_reg_class_id;
  // Target-visible storage kind for the leased units.
  loom_low_allocation_location_kind_t location_kind;
  // First unit of the assignment subrange, interpreted by |location_kind|.
  uint32_t location_base;
  // Number of contiguous physical units leased.
  uint32_t location_count;
} loom_low_allocation_storage_lease_t;

// Allocation table for one target-low function body. All arrays are
// arena-owned by the caller-provided arena passed to
// loom_low_allocate_function.
typedef struct loom_low_allocation_table_t {
  // Module containing the allocated low function.
  loom_module_t* module;
  // Target-low function operation allocated by this table.
  const loom_op_t* function_op;
  // Last entry live-in/resource declaration retained for body rewrite anchors.
  // NULL for an empty preamble; borrows the unchanged source declarations.
  const loom_op_t* entry_preamble_end;
  // Last operation in the contiguous entry traffic prefix. NULL when ordinary
  // traffic begins immediately; borrows the unchanged source operation.
  const loom_op_t* entry_traffic_end;
  // Resolved target context selected by |function_op|.
  loom_low_resolved_target_t target;
  // Final invocation-owned cells consumed by STORAGE assignments and moves.
  const loom_low_storage_transport_t* storage_transport;
  // Packed authored storage layout for the immutable function snapshot.
  loom_low_storage_layout_t storage_layout;
  // Immutable source call boundaries shared with spill planning.
  loom_low_call_boundary_index_t call_boundaries;
  // Liveness analysis that produced the allocated intervals.
  loom_liveness_analysis_t liveness;
  // Borrowed structural register requirements in the liveness value domain.
  // NULL when the function snapshot has no structural requirements.
  const loom_low_register_requirement_t* register_requirements;
  // Producer reconstruction flags in the liveness value domain, retained when
  // pressure required victim ranking. NULL if no ranking needed the analysis.
  const uint8_t* rematerialization_flags;
  // Arena-owned physical reservations indexed by assignment segment ranges.
  // Borrows |liveness.segments| when no tied-source refinement is required.
  const loom_liveness_segment_t* storage_segments;
  // Placement relations consumed while assigning intervals.
  loom_low_placement_table_t placement;
  // Resolved fixed SSA value locations consumed by this allocation.
  const loom_low_allocation_resolved_fixed_value_t* fixed_values;
  // Number of records in |fixed_values|.
  iree_host_size_t fixed_value_count;
  // Allocation mode requested on the low function, or 0 for the default.
  uint8_t allocation_mode;
  // Number of error diagnostics emitted while attempting allocation.
  uint32_t error_count;
  // Per-interval assignments in allocation order.
  const loom_low_allocation_assignment_t* assignments;
  // Number of records in |assignments|.
  iree_host_size_t assignment_count;
  // Dense resource extents retained from assignment and move planning.
  struct {
    // Maximum one-past-last assigned or move-scratch location indexed by
    // descriptor register class ID. Excludes the descriptor's ABI-fixed range,
    // which does not consume allocatable register resources.
    const uint32_t* ends_by_reg_class;
    // Maximum one-past-last assignment or move location within each descriptor
    // register class's ABI-fixed range. Zero denotes an unused fixed range.
    const uint32_t* fixed_ends_by_reg_class;
    // Number of entries in both extent arrays.
    iree_host_size_t count;
  } physical_extents;
  // Assignment indices by liveness local value ordinal. Entries without an
  // assignment contain UINT32_MAX.
  const uint32_t* assignment_indices_by_value_ordinal;
  // First live storage program point for each assigned unit.
  const uint32_t* unit_start_points;
  // One-past-last live program point for each assigned unit.
  const uint32_t* unit_end_points;
  // Number of records in |unit_start_points| and |unit_end_points|.
  iree_host_size_t unit_point_count;
  // Spill materialization plans in spill-decision order.
  const loom_low_allocation_spill_plan_t* spill_plans;
  // Number of records in |spill_plans|.
  iree_host_size_t spill_plan_count;
  // Distinct retained-read blockers published by the accepted coloring.
  loom_low_allocation_retained_fixed_values_t retained_fixed_values;
  // Allocation decision facts in spill order, independent of diagnostics.
  const loom_low_allocation_remark_t* remarks;
  // Number of records in |remarks|.
  iree_host_size_t remark_count;
  // Terminal hard-allocation failure when |error_count| is non-zero.
  loom_low_allocation_failure_t failure;
  // Copy/coalescing decisions in source order.
  const loom_low_allocation_copy_decision_t* copy_decisions;
  // Number of records in |copy_decisions|.
  iree_host_size_t copy_decision_count;
  // Final parallel entry transport, executed once before all body block
  // labels. CFG backedges never execute this group. Sources are external ABI
  // coordinates; destinations are the finalized entry-value assignments.
  loom_low_move_group_t entry_moves;
  // Edge-copy records grouped by Low direct-branch terminator source order.
  const loom_low_allocation_edge_copy_t* edge_copies;
  // Number of records in |edge_copies|.
  iree_host_size_t edge_copy_count;
  // First coalesced incoming edge-copy index by local value ordinal, or NULL
  // when the consumer did not request the retained relation.
  const uint32_t* first_coalesced_incoming_copy_by_value_ordinal;
  // Per-direct-branch groups indexing |edge_copies|.
  const loom_low_allocation_edge_copy_group_t* edge_copy_groups;
  // Number of records in |edge_copy_groups|.
  iree_host_size_t edge_copy_group_count;
  // Exact live packet-local transfer runs grouped by |packet_move_groups|.
  const loom_low_allocation_packet_transfer_t* packet_transfers;
  // Number of records in |packet_transfers|.
  iree_host_size_t packet_transfer_count;
  // Packet-local transfer groups in source order.
  const loom_low_allocation_packet_move_group_t* packet_move_groups;
  // Number of records in |packet_move_groups|.
  iree_host_size_t packet_move_group_count;
  // Call transport in source order; absent for call-free functions.
  const loom_low_allocation_call_moves_t* call_moves;
  // Number of records in |call_moves|.
  iree_host_size_t call_move_count;
  // Return transport in source order; absent without register ABI results.
  const loom_low_allocation_exit_moves_t* exit_moves;
  // Number of records in |exit_moves|.
  iree_host_size_t exit_move_count;
  // Final sequential physical move rows shared by all move groups.
  const loom_low_move_t* moves;
  // Number of final move rows across all retained move groups.
  iree_host_size_t move_count;
  // Final invocation-owned transport cells, indexed by MOVE_STORAGE locations.
  const loom_low_move_storage_t* move_storage;
  // Number of cells; zero when every cycle has a free register.
  iree_host_size_t move_storage_count;
  // Indices into |moves| for the first row writing each cycle-scratch location.
  const iree_host_size_t* scratch_move_indices;
  // Number of packet-local final move rows, excluding boundary transport.
  iree_host_size_t packet_move_count;
  // Target storage-lease facts consumed by this allocation.
  loom_low_storage_lease_table_t storage_leases;
  // Assignment-backed storage-lease records in storage-lease table order.
  const loom_low_allocation_storage_lease_t* storage_lease_instances;
  // Number of records in |storage_lease_instances|.
  iree_host_size_t storage_lease_instance_count;
  // Physical-unit index over |storage_lease_instances| retained from
  // allocation, or NULL when no register-like leases were materialized.
  const loom_low_allocation_storage_lease_unit_index_t*
      storage_lease_unit_index;
  // Allocator-requested storage release actions in allocation order.
  const loom_low_storage_release_action_t* storage_release_actions;
  // Number of records in |storage_release_actions|.
  iree_host_size_t storage_release_action_count;
  // First storage-release action index per schedule node. Nodes without an
  // action contain LOOM_LOW_STORAGE_RELEASE_ACTION_INDEX_NONE. NULL when the
  // consumer did not request the retained relation or there are no actions.
  const uint32_t* first_storage_release_action_by_node;
  // Number of assignments whose location kind is SPILL_SLOT.
  iree_host_size_t spill_count;
  // Predicted spill traffic after pricing closed, replayable producers.
  uint64_t spill_traffic_bytes;
  // Estimated extra result bytes at whole-value reconstruction sites.
  uint64_t spill_reconstruction_bytes;
  // Number of low.copy ops coalesced into one location.
  iree_host_size_t coalesced_copy_count;
  // Number of low.copy ops that must remain materialized.
  iree_host_size_t materialized_copy_count;
  // Resolved whole-function target-owned location ranges.
  const loom_low_allocation_resolved_reserved_range_t* reserved_ranges;
  // Number of records in |reserved_ranges|.
  iree_host_size_t reserved_range_count;
  // Function CFG used to construct this allocation. Its block adjacency
  // remains valid while spill materialization rewrites branch payloads without
  // changing topology; edge terminator pointers remain snapshot facts.
  loom_cfg_graph_t cfg_graph;
  // Canonical loop intervals derived from |cfg_graph|. Spill repair preserves
  // topology, so the execution domains remain valid across a repair batch.
  loom_cfg_loop_forest_t loop_forest;
} loom_low_allocation_table_t;

// Active allocation-owned lease over the module value-ordinal scratch map.
typedef struct loom_low_allocation_value_scratch_t {
  // Module whose scratch map is borrowed by this lease.
  loom_module_t* module;
  // Allocation table whose liveness value order defines the active map.
  const loom_low_allocation_table_t* table;
  // Value IDs indexed by allocation-local ordinal.
  const loom_value_id_t* value_ids;
  // Number of records in |value_ids|.
  iree_host_size_t value_count;
  // Lease lifecycle flags.
  loom_low_allocation_value_scratch_flags_t flags;
} loom_low_allocation_value_scratch_t;

// Acquires |table|'s local value map in module ordinal scratch.
iree_status_t loom_low_allocation_acquire_value_scratch(
    const loom_low_allocation_table_t* table,
    loom_low_allocation_value_scratch_t* out_scratch);

// Releases an allocation value scratch lease.
void loom_low_allocation_release_value_scratch(
    loom_low_allocation_value_scratch_t* scratch);

// Returns the assignment for |value_ordinal|, or NULL when that local value has
// no assignment. |out_assignment_index| is optional.
const loom_low_allocation_assignment_t*
loom_low_allocation_assignment_for_value_ordinal(
    const loom_low_allocation_table_t* table,
    loom_value_ordinal_t value_ordinal, uint32_t* out_assignment_index);

// Maps |value_id| through the active module value-ordinal scratch map to its
// assignment, or NULL when the active local domain has no assignment for the
// value. |out_assignment_index| is optional.
const loom_low_allocation_assignment_t*
loom_low_allocation_try_map_active_value_assignment(
    const loom_low_allocation_table_t* table, loom_value_id_t value_id,
    uint32_t* out_assignment_index);

// Maps |value_id| through the active module value-ordinal scratch map to its
// assignment. The value must have an assignment; missing entries are compiler
// bugs.
const loom_low_allocation_assignment_t*
loom_low_allocation_map_active_value_assignment(
    const loom_low_allocation_table_t* table, loom_value_id_t value_id,
    uint32_t* out_assignment_index);

// Finds the edge-copy group for the source-order node, or NULL when the node
// has no edge-copy payload.
const loom_low_allocation_edge_copy_group_t*
loom_low_allocation_find_edge_copy_group_by_source_ordinal(
    const loom_low_allocation_table_t* table, uint32_t source_ordinal);

// Finds the packet-local transfer group for the source-order node, or NULL when
// the node has no packet-local structural transfer relations.
const loom_low_allocation_packet_move_group_t*
loom_low_allocation_find_packet_move_group_by_source_ordinal(
    const loom_low_allocation_table_t* table, uint32_t source_ordinal);

// Returns the retained register transport for a call, or NULL when allocation
// was performed without a target call contract.
const loom_low_allocation_call_moves_t*
loom_low_allocation_find_call_moves_by_source_ordinal(
    const loom_low_allocation_table_t* table, uint32_t source_ordinal);

// Returns retained function-exit transport for |source_ordinal|, or NULL.
const loom_low_allocation_exit_moves_t*
loom_low_allocation_find_exit_moves_by_source_ordinal(
    const loom_low_allocation_table_t* table, uint32_t source_ordinal);

// Resolves the descriptor-set register class spelling for |assignment|.
iree_status_t loom_low_allocation_assignment_register_class_name(
    const loom_low_allocation_table_t* table,
    const loom_low_allocation_assignment_t* assignment,
    iree_string_view_t* out_register_class_name);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_TABLE_H_
