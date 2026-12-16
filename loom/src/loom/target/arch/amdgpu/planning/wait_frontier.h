// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Bounded AMDGPU wait state propagated across scheduled control flow.

#ifndef LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_FRONTIER_H_
#define LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_FRONTIER_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation/storage_lease_index.h"
#include "loom/codegen/low/allocation/table.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/target/arch/amdgpu/planning/wait_completion.h"
#include "loom/target/arch/amdgpu/planning/wait_counters.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"
#include "loom/util/cfg_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

// One bit for each normalized low memory space.
typedef uint8_t loom_amdgpu_wait_memory_space_flags_t;

enum {
  // Number of normalized memory-space alias classes from GENERIC through
  // WASM_MEMORY.
  LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT =
      LOOM_LOW_MEMORY_SPACE_WASM_MEMORY - LOOM_LOW_MEMORY_SPACE_GENERIC + 1u,
};

typedef enum loom_amdgpu_wait_memory_access_flag_bits_e {
  // Outstanding asynchronous reads.
  LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_READ = 1u << 0,
  // Outstanding asynchronous writes.
  LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_WRITE = 1u << 1,
} loom_amdgpu_wait_memory_access_flag_bits_t;
typedef uint8_t loom_amdgpu_wait_memory_access_flags_t;

typedef enum loom_amdgpu_wait_xcnt_group_flag_bits_e {
  // Outstanding vector-memory translation source reads.
  LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_VMEM = 1u << 0,
  // Outstanding scalar-memory translation source reads.
  LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_SMEM = 1u << 1,
} loom_amdgpu_wait_xcnt_group_flag_bits_t;
typedef uint8_t loom_amdgpu_wait_xcnt_group_flags_t;

typedef enum loom_amdgpu_wait_frontier_node_flag_bits_e {
  // Every dependency-participating read has a source-refined memory summary.
  LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ = 1u << 0,
  // Every dependency-participating write has a source-refined memory summary.
  LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE = 1u << 1,
  // Consumes preceding reads and writes independently of its own access spaces.
  LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_ORDERS_MEMORY = 1u << 2,
  // Non-atomic VMEM read bypasses the cache path that orders same-wave writes.
  LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_BYPASSING_VMEM_READ = 1u << 3,
} loom_amdgpu_wait_frontier_node_flag_bits_t;
typedef uint8_t loom_amdgpu_wait_frontier_node_flags_t;

// Target wait classification for one schedule node.
typedef struct loom_amdgpu_wait_frontier_node_t {
  // Counter classes advanced by asynchronous reads, including external results.
  loom_amdgpu_wait_counter_mask_t read_counter_mask;
  // Counter classes advanced by asynchronous writes, including external
  // effects.
  loom_amdgpu_wait_counter_mask_t write_counter_mask;
  // Counter classes fully drained after this node issued.
  loom_amdgpu_wait_counter_mask_t drained_after_production_counter_mask;
  // Gfx125x XCNT translation group produced by this node, or zero.
  loom_amdgpu_wait_xcnt_group_flags_t xcnt_group_flags;
  // Normalized memory spaces read by this node.
  loom_amdgpu_wait_memory_space_flags_t read_space_flags;
  // Normalized memory spaces written by this node.
  loom_amdgpu_wait_memory_space_flags_t write_space_flags;
  // Source refinement, ordering, and cache-path facts for this node.
  loom_amdgpu_wait_frontier_node_flags_t flags;
  // Completion-order class for asynchronous VMEM results.
  uint8_t vmem_result_order_class;
  // Same-class ordered requests issued later in this block, saturated at
  // UINT16_MAX. Leaving the block issues them all; if this producer remains
  // pending, their ordered completions must remain pending too.
  uint16_t younger_vmem_result_count;
} loom_amdgpu_wait_frontier_node_t;

static_assert(sizeof(loom_amdgpu_wait_frontier_node_t) == 14,
              "wait frontier node facts must remain compact");

// Only known completion classes provide issue-order bounds.
enum {
  LOOM_AMDGPU_WAIT_VMEM_ORDER_COUNT =
      LOOM_AMDGPU_VMEM_RESULT_ORDER_CLASS_COUNT -
      LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER,
};

// Ordered VMEM issues on paths increasing in CFG reverse postorder. Each
// array starts at NOSAMPLER and saturates independently at UINT16_MAX.
typedef struct loom_amdgpu_wait_vmem_block_t {
  // One-based reverse postorder position, or zero for an unreachable block.
  uint16_t position;
  // Issues in this block, counted during producer suffix classification.
  uint16_t issue_counts[LOOM_AMDGPU_WAIT_VMEM_ORDER_COUNT];
  // Minimum issues before this block since entry or the last backedge.
  uint16_t preceding_counts[LOOM_AMDGPU_WAIT_VMEM_ORDER_COUNT];
  // Minimum issues after this block before exit or the next backedge.
  uint16_t following_counts[LOOM_AMDGPU_WAIT_VMEM_ORDER_COUNT];
} loom_amdgpu_wait_vmem_block_t;

// Propagates the local issue counts in otherwise zero-initialized |blocks|.
void loom_amdgpu_wait_vmem_propagate_counts(
    const loom_cfg_graph_t* graph, loom_amdgpu_wait_vmem_block_t* blocks);

// For a known |order_class|, returns a lower bound on ordered issues in whole
// blocks between the endpoints, excluding their separate suffix and prefix.
uint32_t loom_amdgpu_wait_vmem_intervening_count(
    const loom_amdgpu_wait_vmem_block_t* blocks, uint16_t producer_block,
    uint16_t consumer_block, loom_amdgpu_vmem_result_order_class_t order_class);

// Outstanding counter masks indexed by aliasing consumer memory space.
typedef struct loom_amdgpu_wait_memory_state_t {
  // Packed read counters in the low 16 bits and write counters in the high
  // 16 bits for each normalized consumer space.
  uint32_t access_counter_masks[LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT];
} loom_amdgpu_wait_memory_state_t;

// Incoming memory effects completed on every path through one block.
typedef struct loom_amdgpu_wait_memory_completion_t {
  // Consumer alias classes whose incoming reads are completed by writes.
  loom_amdgpu_wait_memory_space_flags_t read_space_flags;
  // Consumer alias classes whose incoming writes are completed by reads.
  loom_amdgpu_wait_memory_space_flags_t write_space_flags;
} loom_amdgpu_wait_memory_completion_t;

// Cross-block wait frontier for one scheduled function.
typedef struct loom_amdgpu_wait_frontier_t {
  // Schedule whose CFG and block order define the frontier.
  const loom_low_schedule_table_t* schedule;
  // Final physical allocation used to map scheduled result ordinals.
  const loom_low_allocation_table_t* allocation;
  // Per-node target wait classifications.
  const loom_amdgpu_wait_frontier_node_t* nodes;
  // Memory dependency state.
  struct {
    // Per-block completed incoming alias classes, excluding local producers.
    loom_amdgpu_wait_memory_completion_t* incoming_completions;
    // Conservative transitive outgoing state for every block.
    loom_amdgpu_wait_memory_state_t* static_outgoing_states;
    // Conservative outgoing state recorded after each processed block.
    loom_amdgpu_wait_memory_state_t* resolved_outgoing_states;
    // Conservative incoming state active while the current block is processed.
    loom_amdgpu_wait_memory_state_t active_state;
    // Per-block source-refined classes completed by unrefined accesses.
    loom_amdgpu_wait_memory_completion_t* refined_incoming_completions;
    // Source-refined transitive outgoing state over forward CFG edges.
    loom_amdgpu_wait_memory_state_t* refined_static_outgoing_states;
    // Source-refined outgoing state recorded after each processed block.
    loom_amdgpu_wait_memory_state_t* refined_resolved_outgoing_states;
    // Source-refined incoming state active while the current block is
    // processed.
    loom_amdgpu_wait_memory_state_t refined_active_state;
  } memory;
  // Assignment-backed storage leases that remain active across block edges.
  struct {
    // Number of allocation storage-lease instances in the packed domain.
    iree_host_size_t lease_count;
    // Number of packed state words per block.
    iree_host_size_t word_count;
    // First lease per producer node, or UINT32_MAX. Present when exact incoming
    // result completions are retained; records for each producer are
    // contiguous.
    const uint32_t* first_indices_by_node;
    // Lease membership grouped by release counter.
    struct {
      // Inline words for a one-word storage frontier.
      uint64_t inline_words[LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT];
      // Words indexed by AMDGPU wait-counter slot. Points into |inline_words|
      // for one-word frontiers and otherwise into the arena; present whenever
      // |active_words| is present.
      uint64_t* words;
    } release_membership;
    // Conservative transitive outgoing words for every block.
    uint64_t* static_outgoing_words;
    // Per-block incoming result instances completed by retained dependencies.
    // Static and resolved transfers filter these bits from incoming state;
    // locally issued instances remain live. NULL when counter drains suffice.
    uint64_t* completed_incoming_words;
    // Refined outgoing words recorded after each processed block.
    uint64_t* resolved_outgoing_words;
    // Incoming words active while the current block is processed.
    uint64_t* active_words;
    // Physical/temporal index membership mirroring |active_words| transitions.
    loom_low_allocation_storage_lease_selection_t active_selection;
  } storage_leases;
  // Gfx125x XCNT translation groups that may be active across block edges.
  struct {
    // Conservative transitive outgoing flags for every block.
    loom_amdgpu_wait_xcnt_group_flags_t* static_outgoing_flags;
    // Refined outgoing flags recorded after each processed block.
    loom_amdgpu_wait_xcnt_group_flags_t* resolved_outgoing_flags;
    // Incoming and locally produced groups active in the current block.
    loom_amdgpu_wait_xcnt_group_flags_t active_flags;
    // Incoming groups whose source leases have been removed in this block.
    loom_amdgpu_wait_xcnt_group_flags_t drained_group_flags;
  } xcnt;
  // Counters already removed from incoming state in the active block. Local
  // producers are published at end_block, never added to the incoming bitmaps.
  uint32_t incoming_drain_counter_mask;
  // Incoming counter classes completed on every path through each block.
  // Younger local producers can remain pending when only a prefix retires.
  uint32_t* incoming_completion_counter_masks;
  // Per-block worklist and resolved-state bits.
  uint8_t* block_flags;
  // Current block index, or UINT16_MAX outside block processing.
  uint16_t active_block_index;
} loom_amdgpu_wait_frontier_t;

// Returns the normalized memory-space bit for |memory_space|.
loom_amdgpu_wait_memory_space_flags_t loom_amdgpu_wait_memory_space_flag(
    loom_low_memory_space_t memory_space);

// Returns the completion class usable for ordered VMEM counter bounds.
static inline loom_amdgpu_vmem_result_order_class_t
loom_amdgpu_wait_frontier_node_vmem_completion_order(
    const loom_amdgpu_wait_frontier_node_t* node) {
  // Generic-address requests may complete through LDS instead of VMEM.
  if (node->vmem_result_order_class == LOOM_AMDGPU_VMEM_RESULT_ORDER_NONE ||
      node->read_counter_mask != LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM_LOAD ||
      iree_any_bit_set(
          node->read_space_flags,
          loom_amdgpu_wait_memory_space_flag(LOOM_LOW_MEMORY_SPACE_GENERIC))) {
    return LOOM_AMDGPU_VMEM_RESULT_ORDER_UNKNOWN;
  }
  return (loom_amdgpu_vmem_result_order_class_t)node->vmem_result_order_class;
}

// Initializes bounded cross-block state from the schedule CFG, allocation,
// retained node classifications/completion facts, and counter dependencies.
// Cross-block result uses filter incoming lease instances at their consumers;
// dependencies must reflect the final allocation's coalesced edge transport.
// Dynamically retained storage is owned by |arena|; inline state lives in
// |out_frontier|.
iree_status_t loom_amdgpu_wait_frontier_initialize(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_wait_frontier_node_t* nodes,
    const loom_amdgpu_wait_completion_node_t* completion_nodes,
    const loom_amdgpu_wait_dependency_t* dependencies,
    iree_host_size_t dependency_count,
    const uint32_t* planned_block_drain_counter_masks,
    iree_arena_allocator_t* arena, loom_amdgpu_wait_frontier_t* out_frontier);

// Begins processing |block_index| and selects predecessor state. Processed
// predecessors contribute refined state; backedges and forward-unknown
// predecessors contribute conservative static state.
void loom_amdgpu_wait_frontier_begin_block(
    loom_amdgpu_wait_frontier_t* frontier, uint16_t block_index);

// Returns counter masks from incoming producers in aliasing memory spaces and
// selected access classes.
uint32_t loom_amdgpu_wait_frontier_memory_query(
    const loom_amdgpu_wait_frontier_t* frontier,
    loom_amdgpu_wait_memory_space_flags_t space_flags,
    loom_amdgpu_wait_memory_access_flags_t access_flags);

// Returns full-drain counters needed by the current node's incoming memory
// antidependencies.
uint32_t loom_amdgpu_wait_frontier_memory_dependency_mask(
    const loom_amdgpu_wait_frontier_t* frontier,
    const loom_amdgpu_wait_frontier_node_t* node);

// Returns true when incoming memory or result-lease state proves
// |producer_node|'s incoming work in |counter_mask| complete. A producer in the
// active block must not have issued yet; this query cannot prove completion of
// a locally issued instance. Exact result completion remains valid while
// unrelated work in the same memory space is pending. Untracked counters are
// inconclusive; unresolved predecessors and backedges retain conservative
// state.
bool loom_amdgpu_wait_frontier_producer_is_complete(
    const loom_amdgpu_wait_frontier_t* frontier, uint32_t producer_node,
    uint32_t counter_mask);

// Returns true when assignment-backed storage lease |lease_index| may still be
// active on entry to the current program point.
bool loom_amdgpu_wait_frontier_storage_lease_is_active(
    const loom_amdgpu_wait_frontier_t* frontier, iree_host_size_t lease_index);

// Retires one active assignment-backed storage lease after its exact producer
// has been proven complete without a full counter drain.
void loom_amdgpu_wait_frontier_retire_storage_lease(
    loom_amdgpu_wait_frontier_t* frontier, iree_host_size_t lease_index);

// Returns gfx125x translation groups that may still retain source state at the
// current program point.
loom_amdgpu_wait_xcnt_group_flags_t
loom_amdgpu_wait_frontier_active_xcnt_groups(
    const loom_amdgpu_wait_frontier_t* frontier);

// Applies the implicit gfx125x group transition before a translation packet.
// Source leases from other groups are released; same-group leases remain.
void loom_amdgpu_wait_frontier_prepare_xcnt_producer(
    loom_amdgpu_wait_frontier_t* frontier,
    loom_amdgpu_wait_xcnt_group_flags_t group_flags);

// Records a gfx125x translation packet in the active group.
void loom_amdgpu_wait_frontier_note_xcnt_producer(
    loom_amdgpu_wait_frontier_t* frontier,
    loom_amdgpu_wait_xcnt_group_flags_t group_flags);

// Removes fully drained counter classes from active frontier state.
void loom_amdgpu_wait_frontier_drain(loom_amdgpu_wait_frontier_t* frontier,
                                     uint32_t counter_mask);

// Publishes the refined outgoing state for the active block.
void loom_amdgpu_wait_frontier_end_block(loom_amdgpu_wait_frontier_t* frontier);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_FRONTIER_H_
