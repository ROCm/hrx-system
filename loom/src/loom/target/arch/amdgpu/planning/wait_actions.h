// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Sparse AMDGPU wait-action accumulation and immutable table publication.

#ifndef LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_ACTIONS_H_
#define LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_ACTIONS_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/allocation.h"
#include "loom/codegen/low/packet_hazard_plan.h"
#include "loom/codegen/low/packet_progress.h"
#include "loom/codegen/low/schedule/types.h"
#include "loom/target/arch/amdgpu/planning/wait_classification.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"
#include "loom/util/cfg_graph.h"
#include "loom/util/segmented_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

struct loom_amdgpu_wait_plan_action_t;

// A partial incoming wait retained ordered loads issued in intervening
// blocks. Only their later consumers are candidates for sharing a wait.
typedef struct loom_amdgpu_wait_load_prefix_t {
  // Loads issued since the partial wait, excluded from grouping.
  uint16_t younger_count;
  // Completion class of the retained loads, or NONE outside a series.
  uint8_t order_class;
} loom_amdgpu_wait_load_prefix_t;

// Account for an ordered issue in the same counter domain. Beyond UINT16_MAX
// no logical wait threshold can exclude all the younger work.
static inline void loom_amdgpu_wait_load_prefix_issue(
    loom_amdgpu_wait_load_prefix_t* prefix,
    loom_amdgpu_vmem_result_order_class_t order_class) {
  if (prefix->order_class != order_class ||
      prefix->younger_count == UINT16_MAX) {
    prefix->order_class = LOOM_AMDGPU_VMEM_RESULT_ORDER_NONE;
  } else {
    ++prefix->younger_count;
  }
}

// Transient placement of waits for a series of ordered incoming results.
typedef struct loom_amdgpu_wait_load_groups_t {
  // Ordered loads eligible for grouping at the current packet.
  loom_amdgpu_wait_load_prefix_t prefix;
  // Outgoing prefixes by block, allocated only for a non-linear transfer.
  loom_amdgpu_wait_load_prefix_t* outgoing;
  // Stable earlier action in the same straight-line region, if any.
  struct loom_amdgpu_wait_plan_action_t* site;
  // Number of younger loads issued when |site| was reached.
  uint16_t site_younger_count;
  // Number of pending load counts per group, zero before the first reader.
  uint16_t width;
  // Lowest retained count in this group, excluding younger issues.
  uint16_t lower_bound;
  // A full wait at the site still covers all coupled counter issues.
  bool site_can_drain;
} loom_amdgpu_wait_load_groups_t;

// Sparse append state and its exact retained action sequence.
typedef struct loom_amdgpu_wait_actions_t {
  // Stable segments populated in action order.
  loom_segmented_storage_t segments;
  // Current append segment, or NULL before the first action.
  void* tail;
  // Number of populated actions in |tail|.
  iree_host_size_t tail_count;
  // Contiguous retained action rows after finalization.
  const struct loom_amdgpu_wait_plan_action_t* actions;
  // Total number of populated action rows.
  iree_host_size_t action_count;
  // Number of actions that become canonical residual hazards.
  iree_host_size_t hazard_event_count;
  // Placement state discarded with the transient append segments.
  loom_amdgpu_wait_load_groups_t loads;
} loom_amdgpu_wait_actions_t;

// Initializes an empty action builder.
void loom_amdgpu_wait_actions_initialize(loom_amdgpu_wait_actions_t* actions);

// Appends |action| to the sparse transient stream.
iree_status_t loom_amdgpu_wait_actions_append(
    loom_amdgpu_wait_actions_t* actions,
    const struct loom_amdgpu_wait_plan_action_t* action,
    iree_arena_allocator_t* transient_arena);

// Transfers placement state to |block_index| after the first block.
// Only a straight-line edge can carry a mutable wait. Other edges can still
// carry the ordered prefix common to all incoming paths.
iree_status_t loom_amdgpu_wait_actions_begin_block(
    loom_amdgpu_wait_actions_t* actions, const loom_cfg_graph_t* graph,
    uint16_t block_index, iree_arena_allocator_t* transient_arena);

// Plans a VMEM result wait at its reader or strengthens an earlier action
// that proves the same completion. On return |action->target_count| is the
// progress established at this reader, including intervening issues.
iree_status_t loom_amdgpu_wait_actions_append_load(
    loom_amdgpu_wait_actions_t* actions,
    struct loom_amdgpu_wait_plan_action_t* action, uint16_t maximum,
    loom_amdgpu_vmem_result_order_class_t order_class, bool intervening_only,
    iree_arena_allocator_t* transient_arena);

// Copies the sparse stream into exact retained storage.
iree_status_t loom_amdgpu_wait_actions_finalize(
    loom_amdgpu_wait_actions_t* actions, iree_arena_allocator_t* arena);

// Projects immutable action and classification facts into common Low tables.
iree_status_t loom_amdgpu_wait_actions_build_hazard_plan(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_wait_classification_t* classification,
    const uint64_t* elided_wait_nodes, iree_host_size_t progress_event_count,
    const loom_amdgpu_wait_actions_t* actions, iree_arena_allocator_t* arena,
    loom_low_packet_hazard_plan_t* out_hazard_plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMDGPU_PLANNING_WAIT_ACTIONS_H_
