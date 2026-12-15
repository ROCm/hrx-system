// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/vector/sink_single_use_reads.h"

#include "loom/analysis/read_motion.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/rewrite/rewriter.h"

//===----------------------------------------------------------------------===//
// Statistics
//===----------------------------------------------------------------------===//

#define LOOM_SINK_SINGLE_USE_READS_STATISTICS(V, statistics_type)     \
  V(statistics_type, read_ops_checked, "read-ops-checked",            \
    "Number of read-only producer ops checked for sinking.")          \
  V(statistics_type, read_ops_sunk, "read-ops-sunk",                  \
    "Number of read-only producer ops sunk toward their single use.") \
  V(statistics_type, blocks_checked, "blocks-checked",                \
    "Number of blocks checked for sinkable read ops.")

LOOM_PASS_STATISTICS_DEFINE(loom_sink_single_use_reads_statistics,
                            loom_sink_single_use_reads_statistics_t,
                            LOOM_SINK_SINGLE_USE_READS_STATISTICS)

static const loom_pass_info_t loom_sink_single_use_reads_pass_info_storage = {
    .name = IREE_SVL("sink-single-use-reads"),
    .description = IREE_SVL(
        "Shorten the lifetimes of single-use vector reads and scalar reads "
        "spanning a group of other loads."),
    .kind = LOOM_PASS_FUNCTION,
    .statistic_layout = &loom_sink_single_use_reads_statistics_layout,
};

const loom_pass_info_t* loom_sink_single_use_reads_pass_info(void) {
  return &loom_sink_single_use_reads_pass_info_storage;
}

//===----------------------------------------------------------------------===//
// Sinking
//===----------------------------------------------------------------------===//

typedef struct loom_sink_single_use_reads_context_t {
  // Pass instance owning diagnostics, statistics, and scratch storage.
  loom_pass_t* pass;
  // Module being transformed.
  loom_module_t* module;
  // Rewriter used for IR movement.
  loom_rewriter_t* rewriter;
  // Typed statistics storage for this pass invocation.
  loom_sink_single_use_reads_statistics_t* statistics;
  // Pending regions with reads, initially backed by the caller's inline array.
  loom_region_t** regions;
  // Number of pending regions.
  iree_host_size_t region_count;
  // Allocated entries in |regions|.
  iree_host_size_t region_capacity;
} loom_sink_single_use_reads_context_t;

static iree_status_t loom_sink_single_use_reads_push_children(
    loom_sink_single_use_reads_context_t* context, loom_op_t* op) {
  loom_region_t* const* children = loom_op_regions(op);
  for (uint8_t i = 0; i < op->region_count; ++i) {
    if (!loom_region_has_read_effects(children[i])) {
      continue;
    }
    if (context->region_count == context->region_capacity) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          context->pass->arena, context->region_count,
          context->region_count + 1, sizeof(*context->regions),
          &context->region_capacity, (void**)&context->regions));
    }
    context->regions[context->region_count++] = children[i];
  }
  return iree_ok_status();
}

// An operand is already an edge from its producer to |user|. A single ordinary
// use and no embedded uses make this the only point needing the loaded value.
static loom_op_t* loom_sink_single_use_reads_operand(
    loom_sink_single_use_reads_context_t* context, loom_value_id_t id,
    const loom_op_t* user, const loom_op_t* barrier) {
  const loom_value_t* value = loom_module_value(context->module, id);
  if (loom_value_is_block_arg(value) || !loom_value_has_single_use(value) ||
      loom_value_has_attribute_uses(value)) {
    return NULL;
  }
  loom_op_t* producer = loom_value_def_op(value);
  if (!producer || producer->parent_block != user->parent_block ||
      (barrier && producer->block_ordinal <= barrier->block_ordinal) ||
      producer->result_count != 1 ||
      !loom_motion_op_is_ordinary_load(context->module, producer) ||
      loom_module_value_has_type_uses(context->module, id)) {
    return NULL;
  }
  ++context->statistics->read_ops_checked;
  return producer;
}

// Inspect each operand once. A single wide input is worth sinking on its
// own, even when the same user takes scalar inputs like a fragment scale.
static loom_op_t* loom_sink_single_use_reads_select(
    loom_sink_single_use_reads_context_t* context, loom_op_t* user,
    const loom_op_t* barrier, const loom_op_t** latest_group_start) {
  const loom_value_id_t* operands = loom_op_const_operands(user);
  loom_op_t* first = NULL;
  loom_op_t* wide = NULL;
  uint16_t read_count = 0;
  uint16_t wide_count = 0;
  for (uint16_t i = 0; i < user->operand_count; ++i) {
    loom_op_t* read =
        loom_sink_single_use_reads_operand(context, operands[i], user, barrier);
    if (!read) {
      continue;
    }
    ++read_count;
    if (!first || read->block_ordinal < first->block_ordinal) {
      first = read;
    }
    const loom_type_t type =
        loom_module_value_type(context->module, operands[i]);
    uint64_t element_count = 0;
    if (loom_type_is_vector(type) &&
        loom_type_static_element_count(type, &element_count) &&
        element_count > 1) {
      wide = read;
      ++wide_count;
    }
  }
  if (wide_count == 1) {
    return wide;
  }

  // Otherwise keep simultaneous inputs together. Remember the latest start
  // of any group consumed so far. An earlier read that is still live spans
  // that entire group, regardless of the order of the user's operands.
  if (read_count > 1) {
    if (!*latest_group_start ||
        first->block_ordinal > (*latest_group_start)->block_ordinal) {
      *latest_group_start = first;
    }
    return NULL;
  }

  // Keep the head start on memory latency for a single lane unless moving
  // it removes a live value from a completed group. This also keeps a
  // trailing lane alongside the rest of a split vector load.
  if (first && *latest_group_start &&
      first->block_ordinal < (*latest_group_start)->block_ordinal) {
    return first;
  }
  return NULL;
}

static iree_status_t loom_sink_single_use_reads_process_block(
    loom_sink_single_use_reads_context_t* context, loom_block_t* block) {
  ++context->statistics->blocks_checked;
  // Insertion can relabel block ordinals. Retain the operation itself as
  // the lower bound of the current read-only interval.
  const loom_op_t* barrier = NULL;
  const loom_op_t* latest_group_start = NULL;
  bool has_reads = false;
  loom_op_t* op = NULL;
  loom_block_for_each_op(block, op) {
    if (op->region_count) {
      IREE_RETURN_IF_ERROR(
          loom_sink_single_use_reads_push_children(context, op));
    }
    if (!loom_motion_read_can_cross_op(context->module, op)) {
      barrier = op;
      latest_group_start = NULL;
      has_reads = false;
      continue;
    }
    const loom_trait_flags_t traits =
        loom_op_effective_traits(context->module, op);
    if (loom_traits_may_read(traits)) {
      has_reads = true;
      continue;
    }
    if (!has_reads || !iree_any_bit_set(traits, LOOM_TRAIT_PURE)) {
      continue;
    }
    loom_op_t* producer = loom_sink_single_use_reads_select(
        context, op, barrier, &latest_group_start);
    if (!producer || producer->next_op == op) {
      continue;
    }
    // Both positions precede the cursor. Its successor remains the next
    // unvisited operation and the single-use read cannot be selected again.
    IREE_RETURN_IF_ERROR(
        loom_rewriter_move_before(context->rewriter, producer, op));
    ++context->statistics->read_ops_sunk;
    loom_pass_mark_changed(context->pass);
  }
  return iree_ok_status();
}

iree_status_t loom_sink_single_use_reads_run(loom_pass_t* pass,
                                             loom_module_t* module,
                                             loom_func_like_t function) {
  loom_region_t* body = loom_func_like_body(function);
  if (!loom_region_has_read_effects(body)) {
    return iree_ok_status();
  }

  loom_rewriter_t rewriter;
  loom_rewriter_initialize(&rewriter, module, pass->arena);
  loom_region_t* regions[8] = {body};
  loom_sink_single_use_reads_context_t context = {
      .pass = pass,
      .module = module,
      .rewriter = &rewriter,
      .statistics = loom_sink_single_use_reads_statistics(pass),
      .regions = regions,
      .region_count = 1,
      .region_capacity = IREE_ARRAYSIZE(regions),
  };

  iree_status_t status = iree_ok_status();
  while (context.region_count && iree_status_is_ok(status)) {
    loom_region_t* region = context.regions[--context.region_count];
    loom_block_t* block = NULL;
    loom_region_for_each_block(region, block) {
      status = loom_sink_single_use_reads_process_block(&context, block);
      if (!iree_status_is_ok(status)) {
        break;
      }
    }
  }
  loom_rewriter_deinitialize(&rewriter);
  if (iree_status_is_ok(status)) {
    // Moving a load within its block and read-only interval preserves its
    // memory observation, SSA dependencies, and enclosing predicates.
    pass->preserved_analyses |= LOOM_PASS_ANALYSIS_VALUE_FACTS;
  }
  return status;
}
