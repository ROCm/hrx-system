// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/wait_frontier.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/util/cfg_graph.h"

enum {
  LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_QUEUED = 1u << 0,
  LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_RESOLVED = 1u << 1,
  LOOM_AMDGPU_WAIT_MEMORY_SPACE_FLAG_MASK =
      ((1u << LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT) - 1u)
      << LOOM_LOW_MEMORY_SPACE_GENERIC,
  LOOM_AMDGPU_WAIT_MEMORY_WRITE_COUNTER_SHIFT = 16,
  LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD = 64,
};

static_assert(LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT <= 8,
              "memory-space frontier flags must fit in one byte");
static_assert(LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT <= 16,
              "memory frontier counter masks must fit in 16 bits");
static_assert(LOOM_AMDGPU_WAIT_COUNTER_MASK_ALL ==
                  (1u << LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT) - 1u,
              "memory frontier counter masks must use dense low bits");
static_assert(sizeof(loom_amdgpu_wait_memory_state_t) ==
                  LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT * sizeof(uint32_t),
              "memory frontier state must not acquire padding");
static_assert(sizeof(loom_amdgpu_wait_memory_completion_t) == 2,
              "memory completions must retain two compact alias sets");

// Include the adjacent block on this path. Starting the minimum at UINT16_MAX
// also saturates sums too large to represent.
static void loom_amdgpu_wait_vmem_minimize_counts(uint16_t* minimum,
                                                  const uint16_t* issues,
                                                  const uint16_t* adjacent) {
  for (uint32_t i = 0; i < LOOM_AMDGPU_WAIT_VMEM_ORDER_COUNT; ++i) {
    minimum[i] = (uint16_t)iree_min(minimum[i], issues[i] + adjacent[i]);
  }
}

void loom_amdgpu_wait_vmem_propagate_counts(
    const loom_cfg_graph_t* graph, loom_amdgpu_wait_vmem_block_t* blocks) {
  // Cut DFS backedges to form increasing paths. The entry and every backedge
  // target can start a path with no preceding issues.
  const loom_cfg_block_index_span_t order = graph->reverse_postorder;
  for (iree_host_size_t i = 0; i < order.count; ++i) {
    const uint16_t block_index = order.values[i];
    loom_amdgpu_wait_vmem_block_t* block = &blocks[block_index];
    block->position = (uint16_t)(i + 1);
    if (i == 0 || graph->blocks[block_index].is_dfs_backedge_target) {
      continue;
    }
    const loom_cfg_block_index_span_t predecessors =
        loom_cfg_graph_predecessors(graph, block_index);
    memset(block->preceding_counts, 0xFF, sizeof(block->preceding_counts));
    for (iree_host_size_t j = 0; j < predecessors.count; ++j) {
      const loom_amdgpu_wait_vmem_block_t* predecessor =
          &blocks[predecessors.values[j]];
      if (predecessor->position == 0) {
        continue;  // Unreachable predecessor.
      }
      loom_amdgpu_wait_vmem_minimize_counts(block->preceding_counts,
                                            predecessor->issue_counts,
                                            predecessor->preceding_counts);
    }
  }
  // An exit or any edge back to an earlier position ends a path here.
  for (iree_host_size_t i = order.count; i > 0; --i) {
    const uint16_t block_index = order.values[i - 1];
    loom_amdgpu_wait_vmem_block_t* block = &blocks[block_index];
    const loom_cfg_block_index_span_t successors =
        loom_cfg_graph_successors(graph, block_index);
    if (successors.count == 0) {
      continue;
    }
    memset(block->following_counts, 0xFF, sizeof(block->following_counts));
    for (iree_host_size_t j = 0; j < successors.count; ++j) {
      const loom_amdgpu_wait_vmem_block_t* successor =
          &blocks[successors.values[j]];
      if (successor->position <= block->position) {
        memset(block->following_counts, 0, sizeof(block->following_counts));
        break;
      }
      loom_amdgpu_wait_vmem_minimize_counts(block->following_counts,
                                            successor->issue_counts,
                                            successor->following_counts);
    }
  }
}

uint32_t loom_amdgpu_wait_vmem_intervening_count(
    const loom_amdgpu_wait_vmem_block_t* blocks, uint16_t producer_block,
    uint16_t consumer_block,
    loom_amdgpu_vmem_result_order_class_t order_class) {
  const loom_amdgpu_wait_vmem_block_t* producer = &blocks[producer_block];
  const loom_amdgpu_wait_vmem_block_t* consumer = &blocks[consumer_block];
  if (producer->position == 0 || consumer->position == 0) {
    return 0;
  }
  const uint32_t i = order_class - LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER;
  const int32_t preceding = consumer->preceding_counts[i];
  const int32_t following = producer->following_counts[i];
  if (producer->position > consumer->position) {
    // Every path crosses a backedge. Work before the first crossing and
    // after the last crossing is disjoint, even over multiple iterations.
    return (uint32_t)(following + preceding);
  }
  // Any increasing path extends the cheapest prefix through the producer
  // to a prefix of the consumer. The difference bounds the intervening
  // issues from below. The symmetric suffix proof can be stronger. Either
  // difference is also safe on a path crossing a backedge.
  const int32_t prefix =
      preceding - producer->preceding_counts[i] - producer->issue_counts[i];
  const int32_t suffix =
      following - consumer->following_counts[i] - consumer->issue_counts[i];
  return (uint32_t)iree_max(0, iree_max(prefix, suffix));
}

loom_amdgpu_wait_memory_space_flags_t loom_amdgpu_wait_memory_space_flag(
    loom_low_memory_space_t memory_space) {
  const loom_low_memory_space_t normalized_space =
      loom_low_memory_access_normalize_space(memory_space);
  return (loom_amdgpu_wait_memory_space_flags_t)(1u << normalized_space);
}

static bool loom_amdgpu_wait_memory_state_union_changed(
    loom_amdgpu_wait_memory_state_t* target,
    const loom_amdgpu_wait_memory_state_t* source) {
  bool changed = false;
  for (uint32_t space = 0; space < LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT;
       ++space) {
    const uint32_t access_counter_masks = target->access_counter_masks[space] |
                                          source->access_counter_masks[space];
    changed |= access_counter_masks != target->access_counter_masks[space];
    target->access_counter_masks[space] = access_counter_masks;
  }
  return changed;
}

static bool loom_amdgpu_wait_memory_state_is_empty(
    const loom_amdgpu_wait_memory_state_t* state) {
  for (uint32_t space = 0; space < LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT;
       ++space) {
    if (state->access_counter_masks[space] != 0) {
      return false;
    }
  }
  return true;
}

static uint64_t* loom_amdgpu_wait_frontier_storage_lease_block_words(
    const loom_amdgpu_wait_frontier_t* frontier, uint64_t* states,
    iree_host_size_t block_index) {
  return states + block_index * frontier->storage_leases.word_count;
}

static const uint64_t*
loom_amdgpu_wait_frontier_const_storage_lease_block_words(
    const loom_amdgpu_wait_frontier_t* frontier, const uint64_t* states,
    iree_host_size_t block_index) {
  return states + block_index * frontier->storage_leases.word_count;
}

static const uint64_t*
loom_amdgpu_wait_frontier_const_storage_lease_counter_words(
    const loom_amdgpu_wait_frontier_t* frontier, uint32_t counter_slot) {
  IREE_ASSERT_LT(counter_slot, LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT);
  return frontier->storage_leases.release_membership.words +
         counter_slot * frontier->storage_leases.word_count;
}

static void loom_amdgpu_wait_storage_lease_state_update_word(
    uint64_t* words, iree_host_size_t word_index, uint64_t word,
    loom_low_allocation_storage_lease_selection_t* selection) {
  if (selection != NULL) {
    uint64_t changed_bits = words[word_index] ^ word;
    while (changed_bits != 0) {
      const uint32_t bit_index =
          (uint32_t)iree_math_count_trailing_zeros_u64(changed_bits);
      const uint32_t lease_index =
          (uint32_t)(word_index * LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD +
                     bit_index);
      loom_low_allocation_storage_lease_selection_set_active(
          selection, lease_index, (word & (UINT64_C(1) << bit_index)) != 0);
      changed_bits &= changed_bits - 1;
    }
  }
  words[word_index] = word;
}

static bool loom_amdgpu_wait_storage_lease_state_union_changed(
    uint64_t* target, const uint64_t* source, iree_host_size_t word_count,
    loom_low_allocation_storage_lease_selection_t* selection) {
  bool changed = false;
  for (iree_host_size_t i = 0; i < word_count; ++i) {
    const uint64_t result = target[i] | source[i];
    changed |= result != target[i];
    loom_amdgpu_wait_storage_lease_state_update_word(target, i, result,
                                                     selection);
  }
  return changed;
}

static bool loom_amdgpu_wait_storage_lease_state_is_empty(
    const uint64_t* words, iree_host_size_t word_count) {
  for (iree_host_size_t i = 0; i < word_count; ++i) {
    if (words[i] != 0) {
      return false;
    }
  }
  return true;
}

static bool loom_amdgpu_wait_storage_lease_state_test(
    const uint64_t* words, iree_host_size_t lease_index) {
  const iree_host_size_t word_index =
      lease_index / LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD;
  const uint32_t bit_index =
      (uint32_t)(lease_index % LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD);
  return (words[word_index] & (UINT64_C(1) << bit_index)) != 0;
}

static void loom_amdgpu_wait_storage_lease_state_set(
    uint64_t* words, iree_host_size_t lease_index) {
  const iree_host_size_t word_index =
      lease_index / LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD;
  const uint32_t bit_index =
      (uint32_t)(lease_index % LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD);
  words[word_index] |= UINT64_C(1) << bit_index;
}

static void loom_amdgpu_wait_storage_lease_state_clear(
    uint64_t* words, iree_host_size_t lease_index,
    loom_low_allocation_storage_lease_selection_t* selection) {
  const iree_host_size_t word_index =
      lease_index / LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD;
  const uint32_t bit_index =
      (uint32_t)(lease_index % LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD);
  loom_amdgpu_wait_storage_lease_state_update_word(
      words, word_index, words[word_index] & ~(UINT64_C(1) << bit_index),
      selection);
}

static loom_amdgpu_wait_xcnt_group_flags_t
loom_amdgpu_wait_frontier_storage_lease_xcnt_group(
    const loom_amdgpu_wait_frontier_t* frontier, iree_host_size_t lease_index) {
  IREE_ASSERT_LT(lease_index, frontier->storage_leases.lease_count);
  const loom_low_allocation_storage_lease_t* lease =
      &frontier->allocation->storage_lease_instances[lease_index];
  IREE_ASSERT_LT(lease->lease_record_index,
                 frontier->allocation->storage_leases.record_count);
  const loom_low_storage_lease_record_t* record =
      &frontier->allocation->storage_leases.records[lease->lease_record_index];
  if (record->release_scope !=
          LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS ||
      record->release_class_id != LOOM_AMDGPU_WAIT_COUNTER_X) {
    return 0;
  }
  IREE_ASSERT_LT(record->node_index, frontier->schedule->node_count);
  return frontier->nodes[record->node_index].xcnt_group_flags;
}

static void loom_amdgpu_wait_storage_lease_state_drain(
    const loom_amdgpu_wait_frontier_t* frontier, uint64_t* words,
    uint32_t counter_mask,
    loom_low_allocation_storage_lease_selection_t* selection) {
  counter_mask &= LOOM_AMDGPU_WAIT_COUNTER_MASK_ALL;
  while (counter_mask != 0) {
    const uint32_t counter_slot =
        (uint32_t)iree_math_count_trailing_zeros_u32(counter_mask);
    const uint64_t* release_counter_words =
        loom_amdgpu_wait_frontier_const_storage_lease_counter_words(
            frontier, counter_slot);
    for (iree_host_size_t word_index = 0;
         word_index < frontier->storage_leases.word_count; ++word_index) {
      loom_amdgpu_wait_storage_lease_state_update_word(
          words, word_index,
          words[word_index] & ~release_counter_words[word_index], selection);
    }
    counter_mask &= counter_mask - 1;
  }
}

static bool loom_amdgpu_wait_storage_lease_state_union_after_drain_changed(
    const loom_amdgpu_wait_frontier_t* frontier, uint64_t* target,
    const uint64_t* source, const uint64_t* completed_words,
    uint32_t counter_mask) {
  if (counter_mask == 0 && completed_words == NULL) {
    return loom_amdgpu_wait_storage_lease_state_union_changed(
        target, source, frontier->storage_leases.word_count,
        /*selection=*/NULL);
  }
  bool changed = false;
  // The inner mask traversal is bounded by the eight architectural wait
  // counters, keeping this linear in the storage-lease word count.
  for (iree_host_size_t word_index = 0;
       word_index < frontier->storage_leases.word_count; ++word_index) {
    uint64_t retained_source = source[word_index];
    if (completed_words != NULL) {
      retained_source &= ~completed_words[word_index];
    }
    uint32_t remaining_counter_mask =
        counter_mask & LOOM_AMDGPU_WAIT_COUNTER_MASK_ALL;
    while (remaining_counter_mask != 0) {
      const uint32_t counter_slot =
          (uint32_t)iree_math_count_trailing_zeros_u32(remaining_counter_mask);
      const uint64_t* release_counter_words =
          loom_amdgpu_wait_frontier_const_storage_lease_counter_words(
              frontier, counter_slot);
      retained_source &= ~release_counter_words[word_index];
      remaining_counter_mask &= remaining_counter_mask - 1;
    }
    const uint64_t result = target[word_index] | retained_source;
    changed |= result != target[word_index];
    target[word_index] = result;
  }
  return changed;
}

static void loom_amdgpu_wait_storage_lease_state_drain_xcnt_groups(
    const loom_amdgpu_wait_frontier_t* frontier, uint64_t* words,
    loom_amdgpu_wait_xcnt_group_flags_t group_flags,
    loom_low_allocation_storage_lease_selection_t* selection) {
  for (iree_host_size_t lease_index = 0;
       lease_index < frontier->storage_leases.lease_count; ++lease_index) {
    if (!iree_any_bit_set(group_flags,
                          loom_amdgpu_wait_frontier_storage_lease_xcnt_group(
                              frontier, lease_index))) {
      continue;
    }
    loom_amdgpu_wait_storage_lease_state_clear(words, lease_index, selection);
  }
}

static void loom_amdgpu_wait_memory_state_drain(
    loom_amdgpu_wait_memory_state_t* state, uint32_t counter_mask) {
  if (counter_mask == 0) {
    return;
  }
  const uint16_t retained_counter_mask = (uint16_t)~counter_mask;
  const uint32_t retained_access_counter_masks =
      (uint32_t)retained_counter_mask |
      ((uint32_t)retained_counter_mask
       << LOOM_AMDGPU_WAIT_MEMORY_WRITE_COUNTER_SHIFT);
  for (uint32_t space = 0; space < LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT;
       ++space) {
    state->access_counter_masks[space] &= retained_access_counter_masks;
  }
}

static void loom_amdgpu_wait_memory_completion_add_node(
    loom_amdgpu_wait_memory_completion_t* completion,
    loom_amdgpu_wait_memory_completion_t* refined_completion,
    const loom_amdgpu_wait_frontier_node_t* node) {
  const bool orders_memory = iree_any_bit_set(
      node->flags, LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_ORDERS_MEMORY);
  const loom_amdgpu_wait_memory_space_flags_t generic_space_flag =
      loom_amdgpu_wait_memory_space_flag(LOOM_LOW_MEMORY_SPACE_GENERIC);
  const loom_amdgpu_wait_memory_space_flags_t read_space_flags =
      orders_memory ||
              iree_any_bit_set(node->write_space_flags, generic_space_flag)
          ? LOOM_AMDGPU_WAIT_MEMORY_SPACE_FLAG_MASK
          : node->write_space_flags;
  const loom_amdgpu_wait_memory_space_flags_t write_space_flags =
      orders_memory ||
              iree_any_bit_set(node->read_space_flags, generic_space_flag)
          ? LOOM_AMDGPU_WAIT_MEMORY_SPACE_FLAG_MASK
          : node->read_space_flags;
  completion->read_space_flags |= read_space_flags;
  completion->write_space_flags |= write_space_flags;
  if (refined_completion != NULL) {
    // Refined accesses carry exact dependency edges. Only unrefined accesses
    // or ordering operations require all aliasing incoming effects to finish.
    if (orders_memory ||
        !iree_any_bit_set(node->flags,
                          LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE)) {
      refined_completion->read_space_flags |= read_space_flags;
    }
    if (orders_memory ||
        !iree_any_bit_set(node->flags,
                          LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ)) {
      refined_completion->write_space_flags |= write_space_flags;
    }
  }
}

static void loom_amdgpu_wait_memory_state_complete_incoming(
    loom_amdgpu_wait_memory_state_t* state,
    const loom_amdgpu_wait_memory_completion_t* completion) {
  for (uint32_t space = 0; space < LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT;
       ++space) {
    const uint32_t space_flag = 1u << (space + LOOM_LOW_MEMORY_SPACE_GENERIC);
    const uint32_t completed_access_mask =
        (iree_any_bit_set(completion->read_space_flags, space_flag)
             ? (uint32_t)UINT16_MAX
             : 0u) |
        (iree_any_bit_set(completion->write_space_flags, space_flag)
             ? (uint32_t)UINT16_MAX
                   << LOOM_AMDGPU_WAIT_MEMORY_WRITE_COUNTER_SHIFT
             : 0u);
    state->access_counter_masks[space] &= ~completed_access_mask;
  }
}

static void loom_amdgpu_wait_memory_state_add_access(
    loom_amdgpu_wait_memory_state_t* state,
    loom_amdgpu_wait_memory_space_flags_t producer_space_flags,
    uint32_t access_counter_masks) {
  if (producer_space_flags == 0 || access_counter_masks == 0) {
    return;
  }
  IREE_ASSERT_EQ(
      (uint32_t)producer_space_flags & ~LOOM_AMDGPU_WAIT_MEMORY_SPACE_FLAG_MASK,
      0u);
  producer_space_flags >>= LOOM_LOW_MEMORY_SPACE_GENERIC;
  state->access_counter_masks[0] |= access_counter_masks;
  if (iree_any_bit_set(producer_space_flags, 1u)) {
    for (uint32_t space_index = 1;
         space_index < LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT; ++space_index) {
      state->access_counter_masks[space_index] |= access_counter_masks;
    }
    return;
  }
  while (producer_space_flags != 0) {
    const uint32_t space_index =
        (uint32_t)iree_math_count_trailing_zeros_u32(producer_space_flags);
    IREE_ASSERT_LT(space_index, LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT);
    state->access_counter_masks[space_index] |= access_counter_masks;
    producer_space_flags &= producer_space_flags - 1;
  }
}

static void loom_amdgpu_wait_memory_state_add_node(
    loom_amdgpu_wait_memory_state_t* state,
    const loom_amdgpu_wait_frontier_node_t* node, uint32_t read_counter_mask,
    uint32_t write_counter_mask) {
  if ((read_counter_mask | write_counter_mask) == 0) {
    return;
  }
  IREE_ASSERT_EQ((read_counter_mask | write_counter_mask) &
                     ~LOOM_AMDGPU_WAIT_COUNTER_MASK_ALL,
                 0u);
  loom_amdgpu_wait_memory_state_add_access(state, node->read_space_flags,
                                           (uint16_t)read_counter_mask);
  loom_amdgpu_wait_memory_state_add_access(
      state, node->write_space_flags,
      (uint32_t)(uint16_t)write_counter_mask
          << LOOM_AMDGPU_WAIT_MEMORY_WRITE_COUNTER_SHIFT);
}

static void loom_amdgpu_wait_memory_states_add_node(
    loom_amdgpu_wait_memory_state_t* conservative_state,
    loom_amdgpu_wait_memory_state_t* refined_state,
    const loom_amdgpu_wait_frontier_node_t* node, uint32_t read_counter_mask,
    uint32_t write_counter_mask) {
  const bool refines_reads = iree_any_bit_set(
      node->flags, LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ);
  const bool refines_writes = iree_any_bit_set(
      node->flags, LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE);
  loom_amdgpu_wait_memory_state_add_node(
      conservative_state, node, refines_reads ? 0 : read_counter_mask,
      refines_writes ? 0 : write_counter_mask);
  if (refined_state != NULL) {
    loom_amdgpu_wait_memory_state_add_node(
        refined_state, node, refines_reads ? read_counter_mask : 0,
        refines_writes ? write_counter_mask : 0);
  }
}

static uint32_t loom_amdgpu_wait_memory_state_query(
    const loom_amdgpu_wait_memory_state_t* state,
    loom_amdgpu_wait_memory_space_flags_t space_flags,
    loom_amdgpu_wait_memory_access_flags_t access_flags) {
  if (state == NULL || space_flags == 0 || access_flags == 0) {
    return 0;
  }
  IREE_ASSERT_EQ(
      (uint32_t)space_flags & ~LOOM_AMDGPU_WAIT_MEMORY_SPACE_FLAG_MASK, 0u);
  space_flags >>= LOOM_LOW_MEMORY_SPACE_GENERIC;
  uint32_t counter_mask = 0;
  while (space_flags != 0) {
    const uint32_t space_index =
        (uint32_t)iree_math_count_trailing_zeros_u32(space_flags);
    IREE_ASSERT_LT(space_index, LOOM_AMDGPU_WAIT_MEMORY_SPACE_COUNT);
    const uint32_t access_counter_masks =
        state->access_counter_masks[space_index];
    if (iree_any_bit_set(access_flags,
                         LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_READ)) {
      counter_mask |= (uint32_t)(uint16_t)access_counter_masks;
    }
    if (iree_any_bit_set(access_flags,
                         LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_WRITE)) {
      counter_mask |= (uint32_t)(access_counter_masks >>
                                 LOOM_AMDGPU_WAIT_MEMORY_WRITE_COUNTER_SHIFT);
    }
    space_flags &= space_flags - 1;
  }
  return counter_mask;
}

static void loom_amdgpu_wait_frontier_publish_packet_storage_leases(
    const loom_amdgpu_wait_frontier_t* frontier, uint64_t* words,
    iree_host_size_t packet_index, uint32_t excluded_counter_mask,
    iree_host_size_t* inout_next_storage_lease_index) {
  while (*inout_next_storage_lease_index <
         frontier->storage_leases.lease_count) {
    const iree_host_size_t lease_index = *inout_next_storage_lease_index;
    const loom_low_storage_lease_record_t* record =
        &frontier->allocation->storage_leases.records[lease_index];
    if (record->packet_index != packet_index) {
      break;
    }
    ++*inout_next_storage_lease_index;
    if (record->release_scope !=
            LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS ||
        !loom_amdgpu_wait_counter_id_is_valid(record->release_class_id) ||
        iree_any_bit_set(
            excluded_counter_mask,
            loom_amdgpu_wait_counter_mask(record->release_class_id))) {
      continue;
    }
    loom_amdgpu_wait_storage_lease_state_set(words, lease_index);
  }
}

static iree_host_size_t loom_amdgpu_wait_frontier_storage_lease_lower_bound(
    const loom_amdgpu_wait_frontier_t* frontier,
    iree_host_size_t packet_index) {
  iree_host_size_t first_lease_index = 0;
  iree_host_size_t lease_index_limit = frontier->storage_leases.lease_count;
  while (first_lease_index < lease_index_limit) {
    const iree_host_size_t middle_lease_index =
        first_lease_index + (lease_index_limit - first_lease_index) / 2;
    const loom_low_storage_lease_record_t* record =
        &frontier->allocation->storage_leases.records[middle_lease_index];
    if (record->packet_index < packet_index) {
      first_lease_index = middle_lease_index + 1;
    } else {
      lease_index_limit = middle_lease_index;
    }
  }
  return first_lease_index;
}

static void loom_amdgpu_wait_frontier_apply_static_xcnt_producer(
    const loom_amdgpu_wait_frontier_t* frontier, uint64_t* storage_lease_words,
    loom_amdgpu_wait_xcnt_group_flags_t* xcnt_group_flags,
    loom_amdgpu_wait_xcnt_group_flags_t producer_group_flags) {
  if (producer_group_flags == 0) {
    return;
  }
  const loom_amdgpu_wait_xcnt_group_flags_t other_group_flags =
      *xcnt_group_flags &
      (loom_amdgpu_wait_xcnt_group_flags_t)~producer_group_flags;
  if (other_group_flags != 0 && storage_lease_words != NULL) {
    loom_amdgpu_wait_storage_lease_state_drain_xcnt_groups(
        frontier, storage_lease_words, other_group_flags, /*selection=*/NULL);
  }
  *xcnt_group_flags = producer_group_flags;
}

static void loom_amdgpu_wait_frontier_build_local_states(
    loom_amdgpu_wait_frontier_t* frontier,
    const loom_amdgpu_wait_completion_node_t* completion_nodes,
    const uint32_t* planned_block_drain_counter_masks) {
  const loom_low_schedule_table_t* schedule = frontier->schedule;
  iree_host_size_t next_storage_lease_index = 0;
  for (iree_host_size_t block_index = 0; block_index < schedule->block_count;
       ++block_index) {
    const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
    loom_amdgpu_wait_memory_state_t* memory_state =
        frontier->memory.static_outgoing_states == NULL
            ? NULL
            : &frontier->memory.static_outgoing_states[block_index];
    loom_amdgpu_wait_memory_state_t* refined_memory_state =
        frontier->memory.refined_static_outgoing_states == NULL
            ? NULL
            : &frontier->memory.refined_static_outgoing_states[block_index];
    uint64_t* storage_lease_words =
        frontier->storage_leases.static_outgoing_words == NULL
            ? NULL
            : loom_amdgpu_wait_frontier_storage_lease_block_words(
                  frontier, frontier->storage_leases.static_outgoing_words,
                  block_index);
    loom_amdgpu_wait_xcnt_group_flags_t* xcnt_group_flags =
        frontier->xcnt.static_outgoing_flags == NULL
            ? NULL
            : &frontier->xcnt.static_outgoing_flags[block_index];
    uint32_t incoming_completion_counter_mask = 0;
    for (uint32_t i = 0; i < block->scheduled_node_count; ++i) {
      const iree_host_size_t packet_index =
          (iree_host_size_t)block->scheduled_node_start + i;
      const uint32_t node_index =
          schedule->scheduled_node_indices[packet_index];
      const loom_amdgpu_wait_frontier_node_t* node =
          &frontier->nodes[node_index];
      const uint32_t completed_counter_mask =
          completion_nodes[node_index].completed_before_block_exit_counter_mask;
      uint32_t drain_counter_mask =
          completion_nodes[node_index].reset_counter_mask;
      if (planned_block_drain_counter_masks != NULL &&
          schedule->nodes[node_index].op == block->block->last_op) {
        drain_counter_mask |= planned_block_drain_counter_masks[block_index];
      }
      // Completing any local producer also completes incoming work in its
      // counter class, while later local producers may remain pending.
      incoming_completion_counter_mask |=
          drain_counter_mask | completed_counter_mask;
      if (memory_state != NULL) {
        loom_amdgpu_wait_memory_completion_add_node(
            &frontier->memory.incoming_completions[block_index],
            refined_memory_state == NULL
                ? NULL
                : &frontier->memory.refined_incoming_completions[block_index],
            node);
        loom_amdgpu_wait_memory_state_drain(memory_state, drain_counter_mask);
        if (refined_memory_state != NULL) {
          loom_amdgpu_wait_memory_state_drain(refined_memory_state,
                                              drain_counter_mask);
        }
        loom_amdgpu_wait_memory_states_add_node(
            memory_state, refined_memory_state, node,
            node->read_counter_mask & ~completed_counter_mask,
            node->write_counter_mask & ~completed_counter_mask);
      }
      if (storage_lease_words != NULL) {
        loom_amdgpu_wait_storage_lease_state_drain(
            frontier, storage_lease_words, drain_counter_mask,
            /*selection=*/NULL);
      }
      if (xcnt_group_flags != NULL) {
        if (iree_any_bit_set(drain_counter_mask,
                             LOOM_AMDGPU_WAIT_COUNTER_MASK_X)) {
          *xcnt_group_flags = 0;
        }
        loom_amdgpu_wait_frontier_apply_static_xcnt_producer(
            frontier, storage_lease_words, xcnt_group_flags,
            node->xcnt_group_flags);
      }
      if (storage_lease_words != NULL) {
        loom_amdgpu_wait_frontier_publish_packet_storage_leases(
            frontier, storage_lease_words, packet_index, completed_counter_mask,
            &next_storage_lease_index);
      }
    }
    frontier->incoming_completion_counter_masks[block_index] =
        incoming_completion_counter_mask;
  }
}

// Local completion and full incoming drains already filter these counters.
// Only dependencies carrying otherwise-pending results need exact lease bits.
static uint32_t loom_amdgpu_wait_frontier_incoming_dependency_counter_mask(
    const loom_amdgpu_wait_frontier_t* frontier,
    const loom_amdgpu_wait_completion_node_t* completion_nodes,
    const loom_amdgpu_wait_dependency_t* dependency) {
  const loom_low_schedule_table_t* schedule = frontier->schedule;
  const uint16_t consumer_block =
      schedule->nodes[dependency->consumer_node].block_index;
  if (schedule->nodes[dependency->producer_node].block_index ==
      consumer_block) {
    return 0;
  }
  return dependency->counter_mask &
         ~completion_nodes[dependency->producer_node]
              .completed_before_block_exit_counter_mask &
         ~frontier->incoming_completion_counter_masks[consumer_block];
}

// A cross-block use completes its producer's incoming result instance. Keep
// that fact in the static transfer so a backedge cannot resurrect its lease.
// Dependency construction follows pending values only through coalesced edges;
// materialized copies complete their source at the copy. A use of an older,
// copied value therefore cannot retire a newly issued instance of its producer.
//
// This transfer filters incoming bits, never locally generated instances or
// unrelated work in the same counter. Reusing an already-completed SSA value
// need not emit a wait and therefore proves no counter-wide reset.
static iree_status_t loom_amdgpu_wait_frontier_build_result_completions(
    loom_amdgpu_wait_frontier_t* frontier,
    const loom_amdgpu_wait_completion_node_t* completion_nodes,
    const loom_amdgpu_wait_dependency_t* dependencies,
    iree_host_size_t dependency_count, iree_arena_allocator_t* arena) {
  if (frontier->storage_leases.word_count == 0) {
    return iree_ok_status();
  }
  const loom_low_schedule_table_t* schedule = frontier->schedule;
  iree_host_size_t first_dependency = 0;
  while (first_dependency < dependency_count &&
         loom_amdgpu_wait_frontier_incoming_dependency_counter_mask(
             frontier, completion_nodes, &dependencies[first_dependency]) ==
             0) {
    ++first_dependency;
  }
  if (first_dependency == dependency_count) {
    return iree_ok_status();
  }
  const iree_host_size_t word_count =
      schedule->block_count * frontier->storage_leases.word_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, word_count, sizeof(uint64_t),
      (void**)&frontier->storage_leases.completed_incoming_words));
  memset(frontier->storage_leases.completed_incoming_words, 0,
         word_count * sizeof(uint64_t));
  // Lease records are contiguous by producer in scheduled packet order. Index
  // each range once instead of searching the record table for every use.
  uint32_t* first_leases = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, schedule->node_count,
                                                 sizeof(*first_leases),
                                                 (void**)&first_leases));
  memset(first_leases, 0xFF, schedule->node_count * sizeof(*first_leases));
  const loom_low_storage_lease_record_t* records =
      frontier->allocation->storage_leases.records;
  for (iree_host_size_t i = frontier->storage_leases.lease_count; i > 0; --i) {
    first_leases[records[i - 1].node_index] = (uint32_t)(i - 1);
  }
  frontier->storage_leases.first_indices_by_node = first_leases;
  for (iree_host_size_t i = first_dependency; i < dependency_count; ++i) {
    const loom_amdgpu_wait_dependency_t* dependency = &dependencies[i];
    const uint32_t counter_mask =
        loom_amdgpu_wait_frontier_incoming_dependency_counter_mask(
            frontier, completion_nodes, dependency);
    if (counter_mask == 0) {
      continue;
    }
    const uint16_t consumer_block =
        schedule->nodes[dependency->consumer_node].block_index;
    uint64_t* completed_words =
        loom_amdgpu_wait_frontier_storage_lease_block_words(
            frontier, frontier->storage_leases.completed_incoming_words,
            consumer_block);
    for (iree_host_size_t lease_index = first_leases[dependency->producer_node];
         lease_index < frontier->storage_leases.lease_count &&
         records[lease_index].node_index == dependency->producer_node;
         ++lease_index) {
      const loom_low_storage_lease_record_t* record = &records[lease_index];
      if (record->kind == LOOM_LOW_STORAGE_LEASE_RESULT_WRITE &&
          record->release_scope ==
              LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS &&
          loom_amdgpu_wait_counter_id_is_valid(record->release_class_id) &&
          iree_any_bit_set(counter_mask, loom_amdgpu_wait_counter_mask(
                                             record->release_class_id))) {
        loom_amdgpu_wait_storage_lease_state_set(completed_words, lease_index);
      }
    }
  }
  return iree_ok_status();
}

static bool loom_amdgpu_wait_frontier_block_state_union_changed(
    loom_amdgpu_wait_frontier_t* frontier, uint16_t target_block,
    uint16_t source_block) {
  bool changed = false;
  const uint32_t drain_counter_mask =
      frontier->incoming_completion_counter_masks[target_block];
  if (frontier->memory.static_outgoing_states != NULL) {
    loom_amdgpu_wait_memory_state_t incoming_state =
        frontier->memory.static_outgoing_states[source_block];
    loom_amdgpu_wait_memory_state_drain(&incoming_state, drain_counter_mask);
    loom_amdgpu_wait_memory_state_complete_incoming(
        &incoming_state, &frontier->memory.incoming_completions[target_block]);
    changed |= loom_amdgpu_wait_memory_state_union_changed(
        &frontier->memory.static_outgoing_states[target_block],
        &incoming_state);
  }
  if (frontier->memory.refined_static_outgoing_states != NULL) {
    loom_amdgpu_wait_memory_state_t incoming_state =
        frontier->memory.refined_static_outgoing_states[source_block];
    loom_amdgpu_wait_memory_state_drain(&incoming_state, drain_counter_mask);
    // Backedges lose source refinement before entering the target block.
    const bool retains_refinement = source_block < target_block;
    loom_amdgpu_wait_memory_state_complete_incoming(
        &incoming_state,
        retains_refinement
            ? &frontier->memory.refined_incoming_completions[target_block]
            : &frontier->memory.incoming_completions[target_block]);
    loom_amdgpu_wait_memory_state_t* target_state =
        retains_refinement
            ? &frontier->memory.refined_static_outgoing_states[target_block]
            : &frontier->memory.static_outgoing_states[target_block];
    changed |= loom_amdgpu_wait_memory_state_union_changed(target_state,
                                                           &incoming_state);
  }
  if (frontier->storage_leases.static_outgoing_words != NULL) {
    const uint64_t* completed_words =
        frontier->storage_leases.completed_incoming_words == NULL
            ? NULL
            : loom_amdgpu_wait_frontier_const_storage_lease_block_words(
                  frontier, frontier->storage_leases.completed_incoming_words,
                  target_block);
    changed |= loom_amdgpu_wait_storage_lease_state_union_after_drain_changed(
        frontier,
        loom_amdgpu_wait_frontier_storage_lease_block_words(
            frontier, frontier->storage_leases.static_outgoing_words,
            target_block),
        loom_amdgpu_wait_frontier_const_storage_lease_block_words(
            frontier, frontier->storage_leases.static_outgoing_words,
            source_block),
        completed_words, drain_counter_mask);
  }
  if (frontier->xcnt.static_outgoing_flags != NULL &&
      !iree_any_bit_set(drain_counter_mask, LOOM_AMDGPU_WAIT_COUNTER_MASK_X)) {
    const loom_amdgpu_wait_xcnt_group_flags_t flags =
        frontier->xcnt.static_outgoing_flags[target_block] |
        frontier->xcnt.static_outgoing_flags[source_block];
    changed |= flags != frontier->xcnt.static_outgoing_flags[target_block];
    frontier->xcnt.static_outgoing_flags[target_block] = flags;
  }
  return changed;
}

static bool loom_amdgpu_wait_frontier_block_state_is_empty(
    const loom_amdgpu_wait_frontier_t* frontier, uint16_t block_index) {
  if (frontier->memory.static_outgoing_states != NULL &&
      !loom_amdgpu_wait_memory_state_is_empty(
          &frontier->memory.static_outgoing_states[block_index])) {
    return false;
  }
  if (frontier->memory.refined_static_outgoing_states != NULL &&
      !loom_amdgpu_wait_memory_state_is_empty(
          &frontier->memory.refined_static_outgoing_states[block_index])) {
    return false;
  }
  if (frontier->storage_leases.static_outgoing_words != NULL &&
      !loom_amdgpu_wait_storage_lease_state_is_empty(
          loom_amdgpu_wait_frontier_const_storage_lease_block_words(
              frontier, frontier->storage_leases.static_outgoing_words,
              block_index),
          frontier->storage_leases.word_count)) {
    return false;
  }
  return frontier->xcnt.static_outgoing_flags == NULL ||
         frontier->xcnt.static_outgoing_flags[block_index] == 0;
}

static void loom_amdgpu_wait_frontier_worklist_push(
    uint16_t block_index, uint16_t* worklist, uint32_t block_count,
    uint32_t* tail, uint32_t* count, uint8_t* block_flags) {
  if (iree_any_bit_set(block_flags[block_index],
                       LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_QUEUED)) {
    return;
  }
  worklist[*tail] = block_index;
  if (++*tail == block_count) {
    *tail = 0;
  }
  ++*count;
  block_flags[block_index] |= LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_QUEUED;
}

static void loom_amdgpu_wait_frontier_propagate_static_states(
    loom_amdgpu_wait_frontier_t* frontier, uint16_t* worklist) {
  const loom_cfg_graph_t* graph = &frontier->schedule->cfg_graph;
  const uint32_t block_count = (uint32_t)frontier->schedule->block_count;
  if (block_count <= 1 || graph->blocks == NULL) {
    return;
  }

  uint32_t head = 0;
  uint32_t tail = 0;
  uint32_t count = 0;
  for (uint16_t block_index = 0; block_index < block_count; ++block_index) {
    if (!loom_cfg_graph_block_is_reachable(graph, block_index) ||
        loom_amdgpu_wait_frontier_block_state_is_empty(frontier, block_index)) {
      continue;
    }
    loom_amdgpu_wait_frontier_worklist_push(block_index, worklist, block_count,
                                            &tail, &count,
                                            frontier->block_flags);
  }

  while (count != 0) {
    const uint16_t block_index = worklist[head];
    if (++head == block_count) {
      head = 0;
    }
    --count;
    frontier->block_flags[block_index] &=
        (uint8_t)~LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_QUEUED;
    const loom_cfg_block_index_span_t successors =
        loom_cfg_graph_successors(graph, block_index);
    for (iree_host_size_t i = 0; i < successors.count; ++i) {
      const uint16_t successor_index = successors.values[i];
      if (!loom_cfg_graph_block_is_reachable(graph, successor_index) ||
          !loom_amdgpu_wait_frontier_block_state_union_changed(
              frontier, successor_index, block_index)) {
        continue;
      }
      loom_amdgpu_wait_frontier_worklist_push(successor_index, worklist,
                                              block_count, &tail, &count,
                                              frontier->block_flags);
    }
  }
}

iree_status_t loom_amdgpu_wait_frontier_initialize(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_wait_frontier_node_t* nodes,
    const loom_amdgpu_wait_completion_node_t* completion_nodes,
    const loom_amdgpu_wait_dependency_t* dependencies,
    iree_host_size_t dependency_count,
    const uint32_t* planned_block_drain_counter_masks,
    iree_arena_allocator_t* arena, loom_amdgpu_wait_frontier_t* out_frontier) {
  IREE_ASSERT_ARGUMENT(schedule);
  IREE_ASSERT_ARGUMENT(arena);
  IREE_ASSERT_ARGUMENT(out_frontier);
  IREE_ASSERT(schedule->node_count == 0 || nodes != NULL);
  *out_frontier = (loom_amdgpu_wait_frontier_t){
      .schedule = schedule,
      .allocation = allocation,
      .nodes = nodes,
      .storage_leases =
          {
              .lease_count = allocation == NULL
                                 ? 0
                                 : allocation->storage_lease_instance_count,
          },
      .active_block_index = UINT16_MAX,
  };

  bool has_memory_producer = false;
  bool has_refined_memory_producer = false;
  bool has_xcnt_producer = false;
  for (iree_host_size_t i = 0; i < schedule->node_count; ++i) {
    has_memory_producer |=
        nodes[i].read_counter_mask != 0 || nodes[i].write_counter_mask != 0;
    has_refined_memory_producer |=
        (nodes[i].read_counter_mask != 0 &&
         iree_any_bit_set(nodes[i].flags,
                          LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ)) ||
        (nodes[i].write_counter_mask != 0 &&
         iree_any_bit_set(nodes[i].flags,
                          LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE));
    has_xcnt_producer |= nodes[i].xcnt_group_flags != 0;
  }

  const bool has_cross_block_state =
      schedule->block_count > 1 && schedule->cfg_graph.blocks != NULL;
  if (has_cross_block_state && out_frontier->storage_leases.lease_count != 0) {
    IREE_RETURN_IF_ERROR(loom_low_allocation_storage_lease_selection_initialize(
        allocation->storage_lease_unit_index, arena,
        &out_frontier->storage_leases.active_selection));
    out_frontier->storage_leases.word_count =
        (out_frontier->storage_leases.lease_count +
         LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD - 1) /
        LOOM_AMDGPU_WAIT_STORAGE_LEASES_PER_WORD;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, out_frontier->storage_leases.word_count,
        sizeof(*out_frontier->storage_leases.active_words),
        (void**)&out_frontier->storage_leases.active_words));
    memset(out_frontier->storage_leases.active_words, 0,
           out_frontier->storage_leases.word_count *
               sizeof(*out_frontier->storage_leases.active_words));
    const iree_host_size_t release_counter_word_count =
        LOOM_AMDGPU_WAIT_COUNTER_SLOT_COUNT *
        out_frontier->storage_leases.word_count;
    if (out_frontier->storage_leases.word_count == 1) {
      out_frontier->storage_leases.release_membership.words =
          out_frontier->storage_leases.release_membership.inline_words;
    } else {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, release_counter_word_count,
          sizeof(*out_frontier->storage_leases.release_membership.words),
          (void**)&out_frontier->storage_leases.release_membership.words));
      memset(
          out_frontier->storage_leases.release_membership.words, 0,
          release_counter_word_count *
              sizeof(*out_frontier->storage_leases.release_membership.words));
    }
    for (iree_host_size_t lease_index = 0;
         lease_index < out_frontier->storage_leases.lease_count;
         ++lease_index) {
      const loom_low_allocation_storage_lease_t* lease =
          &allocation->storage_lease_instances[lease_index];
      IREE_ASSERT_LT(lease->lease_record_index,
                     allocation->storage_leases.record_count);
      const loom_low_storage_lease_record_t* record =
          &allocation->storage_leases.records[lease->lease_record_index];
      if (record->release_scope !=
              LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS ||
          !loom_amdgpu_wait_counter_id_is_valid(record->release_class_id)) {
        continue;
      }
      const uint32_t counter_slot =
          loom_amdgpu_wait_counter_slot_from_id(record->release_class_id);
      uint64_t* release_counter_words =
          out_frontier->storage_leases.release_membership.words +
          counter_slot * out_frontier->storage_leases.word_count;
      loom_amdgpu_wait_storage_lease_state_set(release_counter_words,
                                               lease_index);
    }
  }

  if (!has_cross_block_state ||
      (!has_memory_producer &&
       out_frontier->storage_leases.active_words == NULL &&
       !has_xcnt_producer)) {
    return iree_ok_status();
  }

  if (has_memory_producer) {
    const iree_host_size_t memory_state_count =
        schedule->block_count * (has_refined_memory_producer ? 2u : 1u);
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, memory_state_count,
        sizeof(*out_frontier->memory.incoming_completions),
        (void**)&out_frontier->memory.incoming_completions));
    memset(out_frontier->memory.incoming_completions, 0,
           memory_state_count *
               sizeof(*out_frontier->memory.incoming_completions));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, memory_state_count,
        sizeof(*out_frontier->memory.static_outgoing_states),
        (void**)&out_frontier->memory.static_outgoing_states));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, memory_state_count,
        sizeof(*out_frontier->memory.resolved_outgoing_states),
        (void**)&out_frontier->memory.resolved_outgoing_states));
    memset(out_frontier->memory.static_outgoing_states, 0,
           memory_state_count *
               sizeof(*out_frontier->memory.static_outgoing_states));
    memset(out_frontier->memory.resolved_outgoing_states, 0,
           memory_state_count *
               sizeof(*out_frontier->memory.resolved_outgoing_states));
    if (has_refined_memory_producer) {
      out_frontier->memory.refined_incoming_completions =
          out_frontier->memory.incoming_completions + schedule->block_count;
      out_frontier->memory.refined_static_outgoing_states =
          out_frontier->memory.static_outgoing_states + schedule->block_count;
      out_frontier->memory.refined_resolved_outgoing_states =
          out_frontier->memory.resolved_outgoing_states + schedule->block_count;
    }
  }
  if (out_frontier->storage_leases.active_words != NULL) {
    const iree_host_size_t state_word_count =
        schedule->block_count * out_frontier->storage_leases.word_count;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, state_word_count,
        sizeof(*out_frontier->storage_leases.static_outgoing_words),
        (void**)&out_frontier->storage_leases.static_outgoing_words));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, state_word_count,
        sizeof(*out_frontier->storage_leases.resolved_outgoing_words),
        (void**)&out_frontier->storage_leases.resolved_outgoing_words));
    memset(out_frontier->storage_leases.static_outgoing_words, 0,
           state_word_count *
               sizeof(*out_frontier->storage_leases.static_outgoing_words));
    memset(out_frontier->storage_leases.resolved_outgoing_words, 0,
           state_word_count *
               sizeof(*out_frontier->storage_leases.resolved_outgoing_words));
  }
  if (has_xcnt_producer) {
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, schedule->block_count,
        sizeof(*out_frontier->xcnt.static_outgoing_flags),
        (void**)&out_frontier->xcnt.static_outgoing_flags));
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        arena, schedule->block_count,
        sizeof(*out_frontier->xcnt.resolved_outgoing_flags),
        (void**)&out_frontier->xcnt.resolved_outgoing_flags));
    memset(out_frontier->xcnt.static_outgoing_flags, 0,
           schedule->block_count *
               sizeof(*out_frontier->xcnt.static_outgoing_flags));
    memset(out_frontier->xcnt.resolved_outgoing_flags, 0,
           schedule->block_count *
               sizeof(*out_frontier->xcnt.resolved_outgoing_flags));
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, schedule->block_count,
      sizeof(*out_frontier->incoming_completion_counter_masks),
      (void**)&out_frontier->incoming_completion_counter_masks));
  memset(out_frontier->incoming_completion_counter_masks, 0,
         schedule->block_count *
             sizeof(*out_frontier->incoming_completion_counter_masks));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, schedule->block_count, sizeof(*out_frontier->block_flags),
      (void**)&out_frontier->block_flags));
  uint16_t* worklist = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, schedule->block_count, sizeof(*worklist), (void**)&worklist));
  memset(out_frontier->block_flags, 0,
         schedule->block_count * sizeof(*out_frontier->block_flags));

  loom_amdgpu_wait_frontier_build_local_states(
      out_frontier, completion_nodes, planned_block_drain_counter_masks);
  IREE_RETURN_IF_ERROR(loom_amdgpu_wait_frontier_build_result_completions(
      out_frontier, completion_nodes, dependencies, dependency_count, arena));
  loom_amdgpu_wait_frontier_propagate_static_states(out_frontier, worklist);
  return iree_ok_status();
}

void loom_amdgpu_wait_frontier_begin_block(
    loom_amdgpu_wait_frontier_t* frontier, uint16_t block_index) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(block_index < frontier->schedule->block_count);
  IREE_ASSERT(frontier->active_block_index == UINT16_MAX);
  frontier->memory.active_state = (loom_amdgpu_wait_memory_state_t){0};
  frontier->memory.refined_active_state = (loom_amdgpu_wait_memory_state_t){0};
  if (frontier->storage_leases.active_words != NULL) {
    memset(frontier->storage_leases.active_words, 0,
           frontier->storage_leases.word_count *
               sizeof(*frontier->storage_leases.active_words));
  }
  frontier->xcnt.active_flags = 0;
  frontier->xcnt.drained_group_flags = 0;
  frontier->incoming_drain_counter_mask = 0;
  frontier->active_block_index = block_index;

  const loom_cfg_graph_t* graph = &frontier->schedule->cfg_graph;
  if (frontier->block_flags == NULL || graph->blocks == NULL) {
    return;
  }
  const loom_cfg_block_index_span_t predecessors =
      loom_cfg_graph_predecessors(graph, block_index);
  for (iree_host_size_t i = 0; i < predecessors.count; ++i) {
    const uint16_t predecessor_index = predecessors.values[i];
    if (!loom_cfg_graph_block_is_reachable(graph, predecessor_index)) {
      continue;
    }
    const bool predecessor_resolved =
        iree_any_bit_set(frontier->block_flags[predecessor_index],
                         LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_RESOLVED);
    if (frontier->memory.static_outgoing_states != NULL) {
      const loom_amdgpu_wait_memory_state_t* predecessor_state =
          predecessor_resolved
              ? &frontier->memory.resolved_outgoing_states[predecessor_index]
              : &frontier->memory.static_outgoing_states[predecessor_index];
      loom_amdgpu_wait_memory_state_union_changed(
          &frontier->memory.active_state, predecessor_state);
    }
    if (frontier->memory.refined_static_outgoing_states != NULL) {
      const loom_amdgpu_wait_memory_state_t* predecessor_state =
          predecessor_resolved
              ? &frontier->memory
                     .refined_resolved_outgoing_states[predecessor_index]
              : &frontier->memory
                     .refined_static_outgoing_states[predecessor_index];
      loom_amdgpu_wait_memory_state_t* active_state =
          predecessor_index < block_index
              ? &frontier->memory.refined_active_state
              : &frontier->memory.active_state;
      loom_amdgpu_wait_memory_state_union_changed(active_state,
                                                  predecessor_state);
    }
    if (frontier->storage_leases.static_outgoing_words != NULL) {
      const uint64_t* predecessor_words =
          predecessor_resolved
              ? loom_amdgpu_wait_frontier_const_storage_lease_block_words(
                    frontier, frontier->storage_leases.resolved_outgoing_words,
                    predecessor_index)
              : loom_amdgpu_wait_frontier_const_storage_lease_block_words(
                    frontier, frontier->storage_leases.static_outgoing_words,
                    predecessor_index);
      loom_amdgpu_wait_storage_lease_state_union_changed(
          frontier->storage_leases.active_words, predecessor_words,
          frontier->storage_leases.word_count,
          &frontier->storage_leases.active_selection);
    }
    if (frontier->xcnt.static_outgoing_flags != NULL) {
      frontier->xcnt.active_flags |=
          predecessor_resolved
              ? frontier->xcnt.resolved_outgoing_flags[predecessor_index]
              : frontier->xcnt.static_outgoing_flags[predecessor_index];
    }
  }
}

uint32_t loom_amdgpu_wait_frontier_memory_query(
    const loom_amdgpu_wait_frontier_t* frontier,
    loom_amdgpu_wait_memory_space_flags_t space_flags,
    loom_amdgpu_wait_memory_access_flags_t access_flags) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  uint32_t counter_mask = loom_amdgpu_wait_memory_state_query(
      &frontier->memory.active_state, space_flags, access_flags);
  if (frontier->memory.refined_static_outgoing_states != NULL) {
    counter_mask |= loom_amdgpu_wait_memory_state_query(
        &frontier->memory.refined_active_state, space_flags, access_flags);
  }
  return counter_mask;
}

uint32_t loom_amdgpu_wait_frontier_memory_dependency_mask(
    const loom_amdgpu_wait_frontier_t* frontier,
    const loom_amdgpu_wait_frontier_node_t* node) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT_ARGUMENT(node);
  if (frontier->memory.static_outgoing_states == NULL) {
    return 0;
  }
  if (iree_any_bit_set(node->flags,
                       LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_ORDERS_MEMORY)) {
    return loom_amdgpu_wait_frontier_memory_query(
        frontier,
        loom_amdgpu_wait_memory_space_flag(LOOM_LOW_MEMORY_SPACE_GENERIC),
        LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_READ |
            LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_WRITE);
  }
  uint32_t prior_writes = loom_amdgpu_wait_memory_state_query(
      &frontier->memory.active_state, node->read_space_flags,
      LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_WRITE);
  if (frontier->memory.refined_static_outgoing_states != NULL &&
      !iree_any_bit_set(node->flags,
                        LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ)) {
    prior_writes |= loom_amdgpu_wait_memory_state_query(
        &frontier->memory.refined_active_state, node->read_space_flags,
        LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_WRITE);
  }
  uint32_t prior_reads = loom_amdgpu_wait_memory_state_query(
      &frontier->memory.active_state, node->write_space_flags,
      LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_READ);
  if (frontier->memory.refined_static_outgoing_states != NULL &&
      !iree_any_bit_set(node->flags,
                        LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE)) {
    prior_reads |= loom_amdgpu_wait_memory_state_query(
        &frontier->memory.refined_active_state, node->write_space_flags,
        LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_READ);
  }
  return prior_writes | prior_reads;
}

bool loom_amdgpu_wait_frontier_producer_is_complete(
    const loom_amdgpu_wait_frontier_t* frontier, uint32_t producer_node,
    uint32_t counter_mask) {
  const loom_amdgpu_wait_frontier_node_t* node =
      &frontier->nodes[producer_node];
  const uint32_t tracked_counter_mask =
      node->read_counter_mask | node->write_counter_mask;
  if (frontier->memory.static_outgoing_states == NULL ||
      !iree_all_bits_set(tracked_counter_mask, counter_mask)) {
    return false;
  }
  const uint32_t pending_reads = loom_amdgpu_wait_frontier_memory_query(
      frontier, node->read_space_flags,
      LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_READ);
  const uint32_t pending_writes = loom_amdgpu_wait_frontier_memory_query(
      frontier, node->write_space_flags,
      LOOM_AMDGPU_WAIT_MEMORY_ACCESS_FLAG_WRITE);
  // An external-resource result has no memory alias set. Empty alias state
  // cannot prove it complete; the result's storage lease carries that fact.
  const uint32_t pending_counter_mask =
      node->read_space_flags == 0 && node->write_space_flags == 0
          ? counter_mask
          : (pending_reads | pending_writes) & counter_mask;
  if (pending_counter_mask == 0) {
    return true;
  }
  if (frontier->storage_leases.first_indices_by_node == NULL) {
    return false;
  }
  // Incoming result bits retain exact producer completion across copies and
  // joins. A newer load in the same memory space must not obscure that fact.
  // Missing result records provide no proof, and every matching result lease
  // must be complete before its counter class can be considered complete.
  const loom_low_storage_lease_record_t* records =
      frontier->allocation->storage_leases.records;
  uint32_t completed_result_mask = 0;
  uint32_t pending_result_mask = 0;
  for (iree_host_size_t lease_index =
           frontier->storage_leases.first_indices_by_node[producer_node];
       lease_index < frontier->storage_leases.lease_count &&
       records[lease_index].node_index == producer_node;
       ++lease_index) {
    const loom_low_storage_lease_record_t* record = &records[lease_index];
    if (record->kind != LOOM_LOW_STORAGE_LEASE_RESULT_WRITE ||
        record->release_scope !=
            LOOM_LOW_STORAGE_LEASE_RELEASE_SCOPE_PROGRESS_CLASS ||
        !loom_amdgpu_wait_counter_id_is_valid(record->release_class_id)) {
      continue;
    }
    const uint32_t result_counter_mask =
        loom_amdgpu_wait_counter_mask(record->release_class_id);
    if (loom_amdgpu_wait_storage_lease_state_test(
            frontier->storage_leases.active_words, lease_index)) {
      pending_result_mask |= result_counter_mask;
    } else {
      completed_result_mask |= result_counter_mask;
    }
  }
  return iree_all_bits_set(completed_result_mask & ~pending_result_mask,
                           pending_counter_mask);
}

bool loom_amdgpu_wait_frontier_storage_lease_is_active(
    const loom_amdgpu_wait_frontier_t* frontier, iree_host_size_t lease_index) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT_LT(lease_index, frontier->storage_leases.lease_count);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  return frontier->storage_leases.active_words != NULL &&
         loom_amdgpu_wait_storage_lease_state_test(
             frontier->storage_leases.active_words, lease_index);
}

void loom_amdgpu_wait_frontier_retire_storage_lease(
    loom_amdgpu_wait_frontier_t* frontier, iree_host_size_t lease_index) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT_LT(lease_index, frontier->storage_leases.lease_count);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  IREE_ASSERT(frontier->storage_leases.active_words != NULL);
  loom_amdgpu_wait_storage_lease_state_clear(
      frontier->storage_leases.active_words, lease_index,
      &frontier->storage_leases.active_selection);
}

loom_amdgpu_wait_xcnt_group_flags_t
loom_amdgpu_wait_frontier_active_xcnt_groups(
    const loom_amdgpu_wait_frontier_t* frontier) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  return frontier->xcnt.active_flags;
}

void loom_amdgpu_wait_frontier_prepare_xcnt_producer(
    loom_amdgpu_wait_frontier_t* frontier,
    loom_amdgpu_wait_xcnt_group_flags_t group_flags) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  IREE_ASSERT(group_flags == LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_VMEM ||
              group_flags == LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_SMEM);
  const loom_amdgpu_wait_xcnt_group_flags_t other_group_flags =
      frontier->xcnt.active_flags &
      (loom_amdgpu_wait_xcnt_group_flags_t) ~(
          group_flags | frontier->xcnt.drained_group_flags);
  if (other_group_flags != 0 && frontier->storage_leases.active_words != NULL) {
    loom_amdgpu_wait_storage_lease_state_drain_xcnt_groups(
        frontier, frontier->storage_leases.active_words, other_group_flags,
        &frontier->storage_leases.active_selection);
  }
  frontier->xcnt.drained_group_flags |= other_group_flags;
  frontier->xcnt.active_flags &= group_flags;
}

void loom_amdgpu_wait_frontier_note_xcnt_producer(
    loom_amdgpu_wait_frontier_t* frontier,
    loom_amdgpu_wait_xcnt_group_flags_t group_flags) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  IREE_ASSERT(group_flags == LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_VMEM ||
              group_flags == LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_SMEM);
  IREE_ASSERT(frontier->xcnt.active_flags == 0 ||
              frontier->xcnt.active_flags == group_flags);
  frontier->xcnt.active_flags = group_flags;
}

void loom_amdgpu_wait_frontier_drain(loom_amdgpu_wait_frontier_t* frontier,
                                     uint32_t counter_mask) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  if (iree_any_bit_set(counter_mask, LOOM_AMDGPU_WAIT_COUNTER_MASK_X)) {
    frontier->xcnt.active_flags = 0;
    frontier->xcnt.drained_group_flags = LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_VMEM |
                                         LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_SMEM;
  }
  // Incoming state only loses members while processing a block. Each counter
  // therefore clears its incoming bitmaps at most once, regardless of how many
  // waits complete subsequently issued local producers.
  counter_mask &= ~frontier->incoming_drain_counter_mask;
  frontier->incoming_drain_counter_mask |= counter_mask;
  loom_amdgpu_wait_memory_state_drain(&frontier->memory.active_state,
                                      counter_mask);
  loom_amdgpu_wait_memory_state_drain(&frontier->memory.refined_active_state,
                                      counter_mask);
  if (frontier->storage_leases.active_words != NULL) {
    loom_amdgpu_wait_storage_lease_state_drain(
        frontier, frontier->storage_leases.active_words, counter_mask,
        &frontier->storage_leases.active_selection);
  }
}

void loom_amdgpu_wait_frontier_end_block(
    loom_amdgpu_wait_frontier_t* frontier) {
  IREE_ASSERT_ARGUMENT(frontier);
  IREE_ASSERT(frontier->active_block_index < frontier->schedule->block_count);
  const uint16_t block_index = frontier->active_block_index;
  loom_amdgpu_wait_memory_state_t* outgoing_memory_state =
      frontier->memory.resolved_outgoing_states == NULL
          ? NULL
          : &frontier->memory.resolved_outgoing_states[block_index];
  if (outgoing_memory_state != NULL) {
    *outgoing_memory_state = frontier->memory.active_state;
  }
  loom_amdgpu_wait_memory_state_t* outgoing_refined_memory_state =
      frontier->memory.refined_resolved_outgoing_states == NULL
          ? NULL
          : &frontier->memory.refined_resolved_outgoing_states[block_index];
  if (outgoing_refined_memory_state != NULL) {
    *outgoing_refined_memory_state = frontier->memory.refined_active_state;
  }
  uint64_t* outgoing_storage_lease_words =
      frontier->storage_leases.resolved_outgoing_words == NULL
          ? NULL
          : loom_amdgpu_wait_frontier_storage_lease_block_words(
                frontier, frontier->storage_leases.resolved_outgoing_words,
                block_index);
  if (outgoing_storage_lease_words != NULL) {
    const uint64_t* completed_words =
        frontier->storage_leases.completed_incoming_words == NULL
            ? NULL
            : loom_amdgpu_wait_frontier_const_storage_lease_block_words(
                  frontier, frontier->storage_leases.completed_incoming_words,
                  block_index);
    // Apply the same retained result-completion transfer as static propagation.
    // Partial waits complete individual incoming producers without draining
    // their counter. Locally issued instances are published separately below.
    for (iree_host_size_t i = 0; i < frontier->storage_leases.word_count; ++i) {
      outgoing_storage_lease_words[i] =
          frontier->storage_leases.active_words[i] &
          ~(completed_words == NULL ? 0 : completed_words[i]);
    }
  }
  loom_amdgpu_wait_xcnt_group_flags_t* outgoing_xcnt_group_flags =
      frontier->xcnt.resolved_outgoing_flags == NULL
          ? NULL
          : &frontier->xcnt.resolved_outgoing_flags[block_index];
  if (outgoing_xcnt_group_flags != NULL) {
    *outgoing_xcnt_group_flags = frontier->xcnt.active_flags;
  }
  if (outgoing_memory_state != NULL || outgoing_refined_memory_state != NULL ||
      outgoing_storage_lease_words != NULL) {
    const loom_low_schedule_block_t* block =
        &frontier->schedule->blocks[block_index];
    iree_host_size_t next_storage_lease_index =
        outgoing_storage_lease_words == NULL
            ? 0
            : loom_amdgpu_wait_frontier_storage_lease_lower_bound(
                  frontier, block->scheduled_node_start);
    for (uint32_t i = 0; i < block->scheduled_node_count; ++i) {
      const iree_host_size_t packet_index =
          (iree_host_size_t)block->scheduled_node_start + i;
      const uint32_t node_index =
          frontier->schedule->scheduled_node_indices[packet_index];
      const loom_amdgpu_wait_frontier_node_t* node =
          &frontier->nodes[node_index];
      if (outgoing_memory_state != NULL) {
        const uint32_t read_counter_mask =
            node->read_counter_mask &
            ~node->drained_after_production_counter_mask;
        const uint32_t write_counter_mask =
            node->write_counter_mask &
            ~node->drained_after_production_counter_mask;
        loom_amdgpu_wait_memory_states_add_node(
            outgoing_memory_state, outgoing_refined_memory_state, node,
            read_counter_mask, write_counter_mask);
      }
      if (outgoing_storage_lease_words != NULL) {
        loom_amdgpu_wait_frontier_publish_packet_storage_leases(
            frontier, outgoing_storage_lease_words, packet_index,
            node->drained_after_production_counter_mask,
            &next_storage_lease_index);
      }
    }
  }
  if (frontier->block_flags != NULL) {
    frontier->block_flags[block_index] |=
        LOOM_AMDGPU_WAIT_FRONTIER_BLOCK_FLAG_RESOLVED;
  }
  frontier->memory.active_state = (loom_amdgpu_wait_memory_state_t){0};
  frontier->memory.refined_active_state = (loom_amdgpu_wait_memory_state_t){0};
  if (frontier->storage_leases.active_words != NULL) {
    for (iree_host_size_t word_index = 0;
         word_index < frontier->storage_leases.word_count; ++word_index) {
      loom_amdgpu_wait_storage_lease_state_update_word(
          frontier->storage_leases.active_words, word_index, 0,
          &frontier->storage_leases.active_selection);
    }
  }
  frontier->xcnt.active_flags = 0;
  frontier->active_block_index = UINT16_MAX;
}
