// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amdgpu/planning/wait_classification.h"

#include <string.h>

#include "iree/base/bitfield.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/codegen/low/packet.h"
#include "loom/ops/cache.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amdgpu/planning/descriptor_semantics.h"
#include "loom/target/arch/amdgpu/planning/storage_lease.h"
#include "loom/target/arch/amdgpu/planning/structural_packet.h"
#include "loom/target/arch/amdgpu/refs/target_refs.h"
#include "loom/target/arch/amdgpu/target_info.h"

// Keep fallible table allocation out of the inlined classifier so its three
// array sizes do not extend overflow and failure state across classification.
IREE_ATTRIBUTE_NOINLINE static iree_status_t
loom_amdgpu_wait_classification_allocate(
    const loom_low_schedule_table_t* schedule, iree_arena_allocator_t* arena,
    loom_amdgpu_wait_classification_t* classification) {
  const iree_host_size_t node_count = schedule->node_count;
  if (node_count == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, node_count, sizeof(*classification->node_states),
      (void**)&classification->node_states));
  memset(classification->node_states, 0,
         node_count * sizeof(*classification->node_states));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, node_count, sizeof(*classification->frontier_nodes),
      (void**)&classification->frontier_nodes));
  memset(classification->frontier_nodes, 0,
         node_count * sizeof(*classification->frontier_nodes));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, node_count, sizeof(*classification->completion_nodes),
      (void**)&classification->completion_nodes));
  memset(classification->completion_nodes, 0,
         node_count * sizeof(*classification->completion_nodes));
  return iree_ok_status();
}

static loom_amdgpu_call_fixed_state_mask_t
loom_amdgpu_wait_classification_allocation_fixed_states(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation) {
  if (allocation == NULL) {
    return 0;
  }
  const loom_low_descriptor_set_t* descriptor_set =
      schedule->target.descriptor_set;
  IREE_ASSERT_EQ(allocation->physical_extents.count,
                 descriptor_set->reg_class_count);
  loom_amdgpu_call_fixed_state_mask_t states = 0;
  for (uint16_t class_id = 0; class_id < descriptor_set->reg_class_count;
       ++class_id) {
    if (allocation->physical_extents.ends_by_reg_class[class_id] == 0 &&
        allocation->physical_extents.fixed_ends_by_reg_class[class_id] == 0) {
      continue;
    }
    states |= loom_amdgpu_call_fixed_states_for_register_class(
        class_id, loom_amdgpu_reg_class_traits(descriptor_set, class_id));
  }
  return states;
}

static loom_amdgpu_call_fixed_state_mask_t
loom_amdgpu_wait_classification_implicit_fixed_states(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_descriptor_t* descriptor) {
  if (descriptor == NULL) {
    return 0;
  }
  loom_amdgpu_call_fixed_state_mask_t states = 0;
  for (uint16_t i = 0; i < descriptor->operand_count; ++i) {
    const loom_low_operand_t* operand =
        loom_low_descriptor_operand(descriptor_set, descriptor, i);
    if (operand->source_value_index != LOOM_LOW_ID_NONE ||
        !iree_any_bit_set(operand->flags,
                          LOOM_LOW_OPERAND_FLAG_STATE_READ |
                              LOOM_LOW_OPERAND_FLAG_STATE_WRITE)) {
      continue;
    }
    IREE_ASSERT_NE(operand->reg_class_alt_count, 0u);
    const uint16_t register_class =
        descriptor_set->reg_class_alts[operand->reg_class_alt_start]
            .reg_class_id;
    states |= loom_amdgpu_call_fixed_states_for_register_class(
        register_class,
        loom_amdgpu_reg_class_traits(descriptor_set, register_class));
  }
  return states;
}

static loom_amdgpu_call_fixed_state_mask_t
loom_amdgpu_wait_classification_fixed_states(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation) {
  loom_amdgpu_call_fixed_state_mask_t states =
      loom_amdgpu_wait_classification_allocation_fixed_states(schedule,
                                                              allocation);
  const loom_low_descriptor_set_t* descriptor_set =
      schedule->target.descriptor_set;
  for (iree_host_size_t i = 0; i < schedule->node_count; ++i) {
    states |= loom_amdgpu_wait_classification_implicit_fixed_states(
        descriptor_set, schedule->nodes[i].descriptor);
  }
  return states;
}

static bool loom_amdgpu_wait_effect_is_dependency_memory(
    const loom_low_schedule_effect_use_t* effect_use) {
  if ((effect_use->effect_flags & LOOM_LOW_EFFECT_FLAG_DEPENDENCY) == 0) {
    return false;
  }
  switch (effect_use->memory_space) {
    case LOOM_LOW_MEMORY_SPACE_GENERIC:
    case LOOM_LOW_MEMORY_SPACE_GLOBAL:
    case LOOM_LOW_MEMORY_SPACE_STACK:
    case LOOM_LOW_MEMORY_SPACE_WORKGROUP:
      return true;
    default:
      return false;
  }
}

static uint32_t loom_amdgpu_wait_effect_counter_mask(
    const loom_low_schedule_effect_use_t* effect) {
  if (effect->counter_id == LOOM_AMDGPU_WAIT_COUNTER_NONE) {
    return 0;
  }
  return loom_amdgpu_wait_counter_mask(effect->counter_id);
}

static bool loom_amdgpu_wait_effect_requires_system_scope_store_drain(
    const loom_low_schedule_table_t* schedule,
    const loom_low_schedule_effect_use_t* effect) {
  if (effect->memory_space != LOOM_LOW_MEMORY_SPACE_GLOBAL &&
      effect->memory_space != LOOM_LOW_MEMORY_SPACE_GENERIC) {
    return false;
  }
  const loom_low_schedule_node_t* node = &schedule->nodes[effect->node_index];
  const loom_low_descriptor_t* descriptor = node->descriptor;
  if (descriptor == NULL) {
    return false;
  }
  const loom_low_descriptor_set_t* descriptor_set =
      schedule->target.descriptor_set;
  const loom_low_descriptor_view_t* descriptor_view =
      loom_low_descriptor_set_descriptor_view(descriptor_set, descriptor);
  if (iree_any_bit_set(descriptor_view->instruction_class_flags,
                       LOOM_LOW_INSTRUCTION_CLASS_FLAG_ATOMIC)) {
    return false;
  }
  const loom_low_memory_access_summary_t* access =
      loom_low_memory_access_map_lookup(schedule->memory_accesses, node->op,
                                        effect->effect_ordinal);
  if (access != NULL &&
      iree_any_bit_set(access->source_flags,
                       LOOM_LOW_MEMORY_ACCESS_SOURCE_FLAG_ATOMIC_OBSERVATION)) {
    return false;
  }
  const loom_amdgpu_descriptor_immediate_slots_t immediate_slots =
      loom_amdgpu_descriptor_immediate_slots(descriptor_set, descriptor);
  if (immediate_slots.cache_coherence ==
      LOOM_AMDGPU_DESCRIPTOR_IMMEDIATE_SLOT_NONE) {
    return false;
  }
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, descriptor);
  IREE_ASSERT_LT(immediate_slots.cache_coherence,
                 descriptor_layout->immediate_count);
  const loom_low_immediate_t* immediate =
      &descriptor_set->immediates[descriptor_layout->immediate_start +
                                  immediate_slots.cache_coherence];
  const loom_low_packet_view_t packet =
      loom_low_packet_at_node(schedule, effect->node_index);
  const loom_attribute_t scope_attr =
      loom_low_packet_immediate_attr(&packet, immediate);
  const int64_t scope = loom_attr_is_absent(scope_attr)
                            ? immediate->default_value
                            : scope_attr.i64;
  return scope == LOOM_CACHE_SCOPE_SYSTEM;
}

// On GFX11 and CDNA2, GLC non-atomic reads miss the first-level cache and
// reread the next cache level. Retain that final packet fact once so dependency
// planning never has to rediscover descriptor immediates.
static bool loom_amdgpu_wait_packet_has_bypassing_vmem_read(
    const loom_low_schedule_table_t* schedule, uint32_t node_index,
    loom_amdgpu_vector_memory_cache_policy_encoding_t encoding) {
  if (encoding !=
          LOOM_AMDGPU_VECTOR_MEMORY_CACHE_POLICY_ENCODING_GFX11_GLC_SLC_DLC &&
      encoding !=
          LOOM_AMDGPU_VECTOR_MEMORY_CACHE_POLICY_ENCODING_CDNA2_GLC_SLC) {
    return false;
  }
  const loom_low_schedule_node_t* node = &schedule->nodes[node_index];
  if (node->descriptor == NULL) {
    return false;
  }
  const loom_low_descriptor_set_t* descriptor_set =
      schedule->target.descriptor_set;
  const loom_low_descriptor_view_t* descriptor_view =
      loom_low_descriptor_set_descriptor_view(descriptor_set, node->descriptor);
  if (iree_any_bit_set(descriptor_view->instruction_class_flags,
                       LOOM_LOW_INSTRUCTION_CLASS_FLAG_ATOMIC)) {
    // GLC controls whether atomic packets return their prior value; it is not
    // a cache-bypass contract.
    return false;
  }
  const loom_amdgpu_descriptor_immediate_slots_t immediate_slots =
      loom_amdgpu_descriptor_immediate_slots(descriptor_set, node->descriptor);
  if (immediate_slots.cache_coherence ==
      LOOM_AMDGPU_DESCRIPTOR_IMMEDIATE_SLOT_NONE) {
    return false;
  }
  const loom_low_descriptor_layout_t* descriptor_layout =
      loom_low_descriptor_layout(descriptor_set, node->descriptor);
  IREE_ASSERT_LT(immediate_slots.cache_coherence,
                 descriptor_layout->immediate_count);
  const loom_low_immediate_t* immediate =
      &descriptor_set->immediates[descriptor_layout->immediate_start +
                                  immediate_slots.cache_coherence];
  const loom_low_packet_view_t packet =
      loom_low_packet_at_node(schedule, node_index);
  const loom_attribute_t attr =
      loom_low_packet_immediate_attr(&packet, immediate);
  return (loom_attr_is_absent(attr) ? immediate->default_value : attr.i64) != 0;
}

static loom_amdgpu_structural_packet_info_t
loom_amdgpu_wait_classification_classify_structural_node(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation, uint32_t node_index) {
  const loom_low_schedule_node_t* node = &schedule->nodes[node_index];
  if (node->kind != LOOM_LOW_SCHEDULE_NODE_STRUCTURAL) {
    return (loom_amdgpu_structural_packet_info_t){
        .instruction_count = loom_amdgpu_descriptor_instruction_count(
            schedule->target.descriptor_set, node->descriptor)};
  }
  return loom_amdgpu_structural_packet_analyze(
      schedule, allocation, node_index,
      LOOM_AMDGPU_STRUCTURAL_PACKET_ANALYSIS_FLAG_REQUIRE_ALLOCATION);
}

// Keep the compact hazard walk out of the inlined classifier so its schedule
// range remains resident instead of being reloaded under caller register
// pressure.
IREE_ATTRIBUTE_NOINLINE static void
loom_amdgpu_wait_classification_classify_hazards(
    const loom_low_schedule_table_t* schedule,
    loom_amdgpu_wait_classification_t* classification) {
  const loom_low_schedule_hazard_use_t* hazard_uses = schedule->hazard_uses;
  const iree_host_size_t hazard_use_count = schedule->hazard_use_count;
  const loom_low_hazard_t* hazards = schedule->target.schedule_model->hazards;
  for (iree_host_size_t i = 0; i < hazard_use_count; ++i) {
    const loom_low_schedule_hazard_use_t* hazard_use = &hazard_uses[i];
    const loom_low_hazard_t* hazard = &hazards[hazard_use->hazard_index];
    if (hazard->kind != LOOM_LOW_HAZARD_KIND_WAIT_COUNTER) {
      continue;
    }
    IREE_ASSERT_EQ(hazard->reference_kind,
                   LOOM_LOW_HAZARD_REFERENCE_KIND_COUNTER);
    const uint32_t counter_mask =
        loom_amdgpu_wait_counter_mask(hazard->reference_id);
    classification->completion_nodes[hazard_use->node_index]
        .hazard_counter_mask |= counter_mask;
  }
}

static void loom_amdgpu_wait_classification_classify_effects(
    const loom_low_schedule_table_t* schedule,
    loom_amdgpu_wait_classification_t* classification) {
  const loom_amdgpu_descriptor_set_info_t* descriptor_set_info =
      loom_amdgpu_target_info_descriptor_set_at(
          schedule->target.descriptor_set->descriptor_set_ordinal);
  const bool waits_before_system_scope_stores =
      loom_amdgpu_descriptor_set_info_has_flags(
          descriptor_set_info,
          LOOM_AMDGPU_DESCRIPTOR_SET_INFO_FLAG_WAITS_BEFORE_SYSTEM_SCOPE_STORES);
  const loom_low_schedule_effect_use_t* effect_uses = schedule->effect_uses;
  const iree_host_size_t effect_use_count = schedule->effect_use_count;
  for (iree_host_size_t i = 0; i < effect_use_count; ++i) {
    const loom_low_schedule_effect_use_t* effect = &effect_uses[i];
    IREE_ASSERT_LT(effect->node_index, schedule->node_count);
    loom_amdgpu_wait_node_state_t* node_state =
        &classification->node_states[effect->node_index];
    loom_amdgpu_wait_frontier_node_t* frontier_node =
        &classification->frontier_nodes[effect->node_index];
    loom_amdgpu_wait_completion_node_t* completion_node =
        &classification->completion_nodes[effect->node_index];
    switch (effect->kind) {
      case LOOM_LOW_EFFECT_KIND_READ: {
        if (!loom_amdgpu_wait_effect_is_dependency_memory(effect)) {
          // Counter-backed external reads produce asynchronous results without
          // participating in memory alias dependencies.
          frontier_node->read_counter_mask |=
              loom_amdgpu_wait_effect_counter_mask(effect);
          break;
        }
        node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_READ;
        if (!iree_any_bit_set(
                effect->flags,
                LOOM_LOW_SCHEDULE_EFFECT_USE_FLAG_REFINED_MEMORY)) {
          node_state->flags |=
              LOOM_AMDGPU_WAIT_NODE_STATE_UNREFINED_MEMORY_READ;
        }
        frontier_node->read_space_flags |=
            loom_amdgpu_wait_memory_space_flag(effect->memory_space);
        const uint32_t counter_mask =
            loom_amdgpu_wait_effect_counter_mask(effect);
        if (counter_mask == 0) {
          node_state->flags |=
              LOOM_AMDGPU_WAIT_NODE_STATE_DEFAULT_DEPENDENCY_READ;
        } else {
          frontier_node->read_counter_mask |= counter_mask;
          if (effect->memory_space == LOOM_LOW_MEMORY_SPACE_WORKGROUP ||
              effect->memory_space == LOOM_LOW_MEMORY_SPACE_GENERIC) {
            completion_node->workgroup_access_counter_mask |= counter_mask;
          }
        }
        break;
      }
      case LOOM_LOW_EFFECT_KIND_WRITE: {
        if (waits_before_system_scope_stores &&
            loom_amdgpu_wait_effect_requires_system_scope_store_drain(schedule,
                                                                      effect)) {
          node_state->flags |=
              LOOM_AMDGPU_WAIT_NODE_STATE_SYSTEM_SCOPE_STORE_DRAIN;
          node_state->barrier_counter_mask |=
              LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM_LOAD |
              LOOM_AMDGPU_WAIT_COUNTER_MASK_SMEM |
              LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM_STORE;
        }
        if (!loom_amdgpu_wait_effect_is_dependency_memory(effect)) {
          frontier_node->write_counter_mask |=
              loom_amdgpu_wait_effect_counter_mask(effect);
          break;
        }
        node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_WRITE;
        if (!iree_any_bit_set(
                effect->flags,
                LOOM_LOW_SCHEDULE_EFFECT_USE_FLAG_REFINED_MEMORY)) {
          node_state->flags |=
              LOOM_AMDGPU_WAIT_NODE_STATE_UNREFINED_MEMORY_WRITE;
        }
        frontier_node->write_space_flags |=
            loom_amdgpu_wait_memory_space_flag(effect->memory_space);
        const uint32_t counter_mask =
            loom_amdgpu_wait_effect_counter_mask(effect);
        if (counter_mask == 0) {
          node_state->flags |=
              LOOM_AMDGPU_WAIT_NODE_STATE_DEFAULT_DEPENDENCY_WRITE;
        } else {
          frontier_node->write_counter_mask |= counter_mask;
          if (effect->memory_space == LOOM_LOW_MEMORY_SPACE_WORKGROUP ||
              effect->memory_space == LOOM_LOW_MEMORY_SPACE_GENERIC) {
            completion_node->workgroup_access_counter_mask |= counter_mask;
          }
        }
        break;
      }
      case LOOM_LOW_EFFECT_KIND_BARRIER:
        if (loom_amdgpu_wait_effect_is_dependency_memory(effect)) {
          const uint32_t counter_mask =
              loom_amdgpu_wait_effect_counter_mask(effect);
          if (effect->memory_space == LOOM_LOW_MEMORY_SPACE_WORKGROUP) {
            completion_node->workgroup_barrier_counter_mask |=
                counter_mask == 0 ? LOOM_AMDGPU_WAIT_COUNTER_MASK_MEMORY
                                  : counter_mask;
          } else {
            node_state->barrier_counter_mask |=
                counter_mask == 0 ? LOOM_AMDGPU_WAIT_COUNTER_MASK_MEMORY
                                  : counter_mask;
          }
        }
        break;
      case LOOM_LOW_EFFECT_KIND_COUNTER: {
        if (effect->counter_id == LOOM_AMDGPU_WAIT_COUNTER_NONE) {
          node_state->flags |=
              LOOM_AMDGPU_WAIT_NODE_STATE_GENERIC_COUNTER_EFFECT;
          break;
        }
        const uint32_t counter_mask =
            loom_amdgpu_wait_counter_mask(effect->counter_id);
        if (node_state->explicit_wait_counter_mask == 0) {
          node_state->state.wait_bounds_index =
              (uint32_t)classification->wait_bounds_count++;
        }
        node_state->explicit_wait_counter_mask |= counter_mask;
        break;
      }
      default:
        break;
    }
  }
}

static void loom_amdgpu_wait_classification_classify_storage_progress(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    loom_amdgpu_wait_classification_t* classification) {
  const loom_low_storage_lease_table_t* storage_leases =
      &allocation->storage_leases;
  for (iree_host_size_t i = 0; i < storage_leases->record_count; ++i) {
    const loom_low_storage_lease_record_t* lease = &storage_leases->records[i];
    if (lease->kind != LOOM_LOW_STORAGE_LEASE_SOURCE_READ ||
        lease->release_class_id != LOOM_AMDGPU_WAIT_COUNTER_X) {
      continue;
    }
    IREE_ASSERT_LT(lease->node_index, schedule->node_count);
    loom_amdgpu_wait_node_state_t* node_state =
        &classification->node_states[lease->node_index];
    loom_amdgpu_wait_frontier_node_t* frontier_node =
        &classification->frontier_nodes[lease->node_index];
    loom_amdgpu_wait_completion_node_t* completion_node =
        &classification->completion_nodes[lease->node_index];
    completion_node->producer_counter_mask |= LOOM_AMDGPU_WAIT_COUNTER_MASK_X;
    if (lease->release_group_id == LOOM_AMDGPU_XCNT_RELEASE_GROUP_VMEM) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_XCNT_VMEM_PRODUCER;
      frontier_node->xcnt_group_flags |= LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_VMEM;
    } else {
      IREE_ASSERT_EQ(lease->release_group_id,
                     LOOM_AMDGPU_XCNT_RELEASE_GROUP_SMEM);
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_XCNT_SMEM_PRODUCER;
      frontier_node->xcnt_group_flags |= LOOM_AMDGPU_WAIT_XCNT_GROUP_FLAG_SMEM;
    }
  }

  for (iree_host_size_t i = 0; i < storage_leases->progress_bound_count; ++i) {
    const loom_low_storage_progress_bound_record_t* bound =
        &storage_leases->progress_bounds[i];
    if (bound->release_class_id != LOOM_AMDGPU_WAIT_COUNTER_X ||
        bound->remaining_count != 0) {
      continue;
    }
    IREE_ASSERT_LT(bound->packet_index, schedule->scheduled_node_count);
    const uint32_t node_index =
        schedule->scheduled_node_indices[bound->packet_index];
    loom_amdgpu_wait_node_state_t* node_state =
        &classification->node_states[node_index];
    if (bound->kind == LOOM_LOW_STORAGE_PROGRESS_BOUND_PACKET) {
      IREE_ASSERT_EQ(bound->release_group_id,
                     LOOM_LOW_STORAGE_LEASE_RELEASE_GROUP_ALL);
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_XCNT_IMPLICIT_DRAIN;
      node_state->implicit_wait_counter_mask |= LOOM_AMDGPU_WAIT_COUNTER_MASK_X;
    } else {
      IREE_ASSERT_EQ(bound->kind, LOOM_LOW_STORAGE_PROGRESS_BOUND_REQUIRED);
      IREE_ASSERT_EQ(bound->release_group_id,
                     LOOM_AMDGPU_XCNT_RELEASE_GROUP_VMEM);
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_XCNT_VMEM_DRAIN_REQUIRED;
    }
  }
}

// Returns the number of blocks with ordered VMEM issues.
static uint32_t loom_amdgpu_wait_classification_finish_nodes(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_processor_properties_t* processor_properties,
    const loom_amdgpu_wait_packet_target_t* wait_packet_target,
    loom_amdgpu_wait_classification_t* classification) {
  const loom_low_descriptor_set_t* descriptor_set =
      schedule->target.descriptor_set;
  const loom_amdgpu_descriptor_set_info_t* descriptor_set_info =
      loom_amdgpu_target_info_descriptor_set_at(
          descriptor_set->descriptor_set_ordinal);
  IREE_ASSERT(descriptor_set_info != NULL);
  const bool has_valu_trans_use_depctr =
      loom_amdgpu_processor_properties_have_scheduling(
          processor_properties,
          LOOM_AMDGPU_PROCESSOR_SCHEDULING_VALU_TRANS_USE_DEPCTR);
  IREE_ASSERT_LT(LOOM_AMDGPU_WAIT_COUNTER_MASK_X,
                 wait_packet_target->selection_count);
  const bool supports_xcnt =
      wait_packet_target->selections[LOOM_AMDGPU_WAIT_COUNTER_MASK_X]
          .covered_counter_mask == LOOM_AMDGPU_WAIT_COUNTER_MASK_X;
  uint32_t ordered_vmem_block_count = 0;
  uint32_t last_ordered_vmem_block = UINT32_MAX;
  for (iree_host_size_t i = 0; i < schedule->node_count; ++i) {
    loom_amdgpu_wait_node_state_t* node_state = &classification->node_states[i];
    loom_amdgpu_wait_frontier_node_t* frontier_node =
        &classification->frontier_nodes[i];
    loom_amdgpu_wait_completion_node_t* completion_node =
        &classification->completion_nodes[i];
    const loom_low_schedule_node_t* node = &schedule->nodes[i];
    const loom_amdgpu_wait_memory_space_flags_t generic_space =
        loom_amdgpu_wait_memory_space_flag(LOOM_LOW_MEMORY_SPACE_GENERIC);
    const loom_amdgpu_wait_memory_space_flags_t workgroup_spaces =
        generic_space |
        loom_amdgpu_wait_memory_space_flag(LOOM_LOW_MEMORY_SPACE_WORKGROUP);
    if (node->descriptor == NULL &&
        !iree_any_bit_set(node->flags,
                          LOOM_LOW_SCHEDULE_NODE_FLAG_PROGRAM_EXIT_MEMORY)) {
      if (iree_any_bit_set(node->traits, LOOM_TRAIT_READS_MEMORY)) {
        node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_READ;
        frontier_node->read_space_flags |= generic_space;
      }
      if (iree_any_bit_set(node->traits, LOOM_TRAIT_WRITES_MEMORY)) {
        node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_WRITE;
        frontier_node->write_space_flags |= generic_space;
      }
      if (iree_any_bit_set(node->traits, LOOM_TRAIT_NON_DETERMINISTIC |
                                             LOOM_TRAIT_UNKNOWN_EFFECTS |
                                             LOOM_TRAIT_CONVERGENT |
                                             LOOM_TRAIT_OBSERVABLE_EFFECT)) {
        node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_READ |
                             LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_WRITE;
        frontier_node->read_space_flags |= generic_space;
        frontier_node->write_space_flags |= generic_space;
      }
    }
    // Volatile ordering consumes preceding reads and writes even when this
    // instruction only reads. Keep that obligation separate from its produced
    // completion footprint: ordering global memory does not access LDS.
    if (node->descriptor != NULL &&
        iree_any_bit_set(node->op->instance_flags,
                         LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_READ |
                           LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_WRITE;
      frontier_node->flags |= LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_ORDERS_MEMORY;
    }
    const loom_amdgpu_descriptor_traits_t descriptor_traits =
        loom_amdgpu_descriptor_traits(descriptor_set, node->descriptor);
    classification->descriptor_traits |= descriptor_traits;
    classification->dot_identity_mask |=
        loom_amdgpu_descriptor_dot_identity_mask(descriptor_traits);
    if (supports_xcnt &&
        iree_any_bit_set(descriptor_traits,
                         LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_MEMORY)) {
      const loom_low_descriptor_view_t* descriptor_view =
          loom_low_descriptor_set_descriptor_view(descriptor_set,
                                                  node->descriptor);
      if (iree_any_bit_set(descriptor_view->instruction_class_flags,
                           LOOM_LOW_INSTRUCTION_CLASS_FLAG_ATOMIC) ||
          iree_any_bit_set(node->op->instance_flags,
                           LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
        // These accesses cannot be repeated after a Gfx125x page-fault replay.
        // Ordinary dependency waits may already drain translations; the barrier
        // consumes their progress before deciding whether XCNT needs a wait.
        node_state->barrier_counter_mask |= LOOM_AMDGPU_WAIT_COUNTER_MASK_X;
      }
    }
    frontier_node->vmem_result_order_class =
        loom_amdgpu_descriptor_vmem_result_order_class(descriptor_set,
                                                       node->descriptor);
    if (node->descriptor != NULL && node->result_count != 0) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_MATERIALIZES_RESULTS;
    }
    if (iree_any_bit_set(descriptor_traits,
                         LOOM_AMDGPU_DESCRIPTOR_TRAIT_VECTOR_ALU)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_USES_VECTOR_ALU;
    }
    if (iree_any_bit_set(descriptor_traits,
                         LOOM_AMDGPU_DESCRIPTOR_TRAIT_TRANSCENDENTAL)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_TRANSCENDENTAL;
    }
    if (loom_amdgpu_descriptor_matrix_pass_count(descriptor_traits) != 0) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_MATRIX_RESULT;
      ++classification->matrix_result_node_count;
    }
    const loom_amdgpu_wait_node_state_flags_t flags = node_state->flags;
    if (node->descriptor != NULL &&
        !iree_any_bit_set(node->op->instance_flags,
                          LOOM_MEMORY_ACCESS_FLAG_VOLATILE)) {
      if (iree_any_bit_set(flags,
                           LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_READ) &&
          !iree_any_bit_set(
              flags, LOOM_AMDGPU_WAIT_NODE_STATE_UNREFINED_MEMORY_READ)) {
        frontier_node->flags |=
            LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_READ;
      }
      if (iree_any_bit_set(flags,
                           LOOM_AMDGPU_WAIT_NODE_STATE_DEPENDENCY_WRITE) &&
          !iree_any_bit_set(
              flags, LOOM_AMDGPU_WAIT_NODE_STATE_UNREFINED_MEMORY_WRITE)) {
        frontier_node->flags |=
            LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_REFINED_WRITE;
      }
    }
    const bool has_generic_counter_effect = iree_any_bit_set(
        flags, LOOM_AMDGPU_WAIT_NODE_STATE_GENERIC_COUNTER_EFFECT);
    if (has_generic_counter_effect) {
      node_state->explicit_wait_counter_mask |=
          completion_node->hazard_counter_mask;
    }
    if (node_state->explicit_wait_counter_mask != 0 &&
        !has_generic_counter_effect) {
      const loom_low_packet_view_t packet =
          loom_low_packet_at_node(schedule, i);
      node_state
          ->explicit_wait_counter_mask = loom_amdgpu_wait_packet_decode_bounds(
          descriptor_set, &packet, wait_packet_target,
          &classification->wait_bounds[node_state->state.wait_bounds_index]);
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_EXPLICIT_WAIT;
    }
    IREE_ASSERT(node_state->explicit_wait_counter_mask == 0 ||
                completion_node->hazard_counter_mask != 0);
    if (iree_any_bit_set(flags,
                         LOOM_AMDGPU_WAIT_NODE_STATE_DEFAULT_DEPENDENCY_READ)) {
      const uint32_t default_read_counter_mask =
          completion_node->hazard_counter_mask &
          LOOM_AMDGPU_WAIT_COUNTER_MASK_MEMORY;
      IREE_ASSERT_NE(default_read_counter_mask, 0u);
      frontier_node->read_counter_mask |= default_read_counter_mask;
      if (iree_any_bit_set(frontier_node->read_space_flags, workgroup_spaces)) {
        completion_node->workgroup_access_counter_mask |=
            default_read_counter_mask;
      }
    }
    IREE_ASSERT_EQ(frontier_node->read_counter_mask &
                       ~completion_node->hazard_counter_mask,
                   0u);
    if (iree_any_bit_set(frontier_node->read_counter_mask,
                         LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM) &&
        loom_amdgpu_wait_packet_has_bypassing_vmem_read(
            schedule, (uint32_t)i,
            descriptor_set_info->vector_memory.cache_policy_encoding)) {
      frontier_node->flags |=
          LOOM_AMDGPU_WAIT_FRONTIER_NODE_FLAG_BYPASSING_VMEM_READ;
    }
    if (iree_any_bit_set(
            flags, LOOM_AMDGPU_WAIT_NODE_STATE_DEFAULT_DEPENDENCY_WRITE)) {
      const uint32_t default_write_counter_mask =
          completion_node->hazard_counter_mask &
          LOOM_AMDGPU_WAIT_COUNTER_MASK_MEMORY;
      IREE_ASSERT_NE(default_write_counter_mask, 0u);
      frontier_node->write_counter_mask |= default_write_counter_mask;
      if (iree_any_bit_set(frontier_node->write_space_flags,
                           workgroup_spaces)) {
        completion_node->workgroup_access_counter_mask |=
            default_write_counter_mask;
      }
    }
    IREE_ASSERT_EQ(frontier_node->write_counter_mask &
                       ~completion_node->hazard_counter_mask,
                   0u);
    const uint32_t memory_counter_mask =
        frontier_node->read_counter_mask | frontier_node->write_counter_mask;
    if (iree_any_bit_set(memory_counter_mask,
                         LOOM_AMDGPU_WAIT_COUNTER_MASK_LDS) &&
        iree_any_bit_set(memory_counter_mask,
                         LOOM_AMDGPU_WAIT_COUNTER_MASK_VMEM) &&
        iree_any_bit_set(
            frontier_node->read_space_flags | frontier_node->write_space_flags,
            generic_space) &&
        !loom_amdgpu_processor_properties_have_scheduling(
            processor_properties,
            LOOM_AMDGPU_PROCESSOR_SCHEDULING_FLAT_COUNTERS_IN_ORDER)) {
      node_state->flags |=
          LOOM_AMDGPU_WAIT_NODE_STATE_UNORDERED_FLAT_COMPLETION;
    }
    const loom_amdgpu_structural_packet_info_t structural =
        loom_amdgpu_wait_classification_classify_structural_node(
            schedule, allocation, (uint32_t)i);
    node_state->minimum_instruction_count = (uint8_t)iree_min(
        loom_amdgpu_structural_packet_minimum_instruction_count(&structural),
        UINT8_MAX);
    if (node->kind == LOOM_LOW_SCHEDULE_NODE_STRUCTURAL &&
        !iree_any_bit_set(structural.flags,
                          LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_ZERO_NATIVE_WORK;
    }
    if (iree_any_bit_set(
            structural.flags,
            LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_FORWARDS_DEPENDENCIES)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_FORWARDS_DEPENDENCIES;
      ++classification->forwarding_node_count;
    }
    if (node->result_count != 0 &&
        iree_any_bit_set(structural.flags,
                         LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_MATERIALIZES)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_MATERIALIZES_RESULTS;
    }
    if (iree_any_bit_set(structural.flags,
                         LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_USES_VECTOR_ALU)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_USES_VECTOR_ALU;
    }
    if (iree_any_bit_set(structural.flags,
                         LOOM_AMDGPU_STRUCTURAL_PACKET_FLAG_CALL)) {
      node_state->flags |= LOOM_AMDGPU_WAIT_NODE_STATE_CALL;
    }
    if (has_valu_trans_use_depctr &&
        iree_any_bit_set(flags, LOOM_AMDGPU_WAIT_NODE_STATE_TRANSCENDENTAL)) {
      completion_node->producer_counter_mask |=
          LOOM_AMDGPU_WAIT_COUNTER_MASK_ALU;
      ++classification->trans_result_node_count;
    }
    completion_node->producer_counter_mask |=
        frontier_node->read_counter_mask | frontier_node->write_counter_mask;
    classification->produced_counter_mask |=
        (loom_amdgpu_wait_counter_mask_t)completion_node->producer_counter_mask;
    completion_node->write_counter_mask = frontier_node->write_counter_mask;
    completion_node->reset_counter_mask =
        node_state->explicit_wait_counter_mask |
        node_state->implicit_wait_counter_mask |
        node_state->barrier_counter_mask;
    // The payload indexes either immutable wait bounds or mutable issue state.
    IREE_ASSERT(!iree_any_bit_set(node_state->flags,
                                  LOOM_AMDGPU_WAIT_NODE_STATE_EXPLICIT_WAIT) ||
                classification->completion_nodes[i].producer_counter_mask == 0);
    if (completion_node->producer_counter_mask != 0) {
      IREE_ASSERT_LT(classification->producer_state_count, UINT32_MAX);
      node_state->state.producer_state_ordinal =
          (uint32_t)++classification->producer_state_count;
      if (last_ordered_vmem_block != node->block_index &&
          loom_amdgpu_wait_frontier_node_vmem_completion_order(frontier_node) !=
              LOOM_AMDGPU_VMEM_RESULT_ORDER_UNKNOWN) {
        last_ordered_vmem_block = node->block_index;
        ++ordered_vmem_block_count;
      }
    }
  }
  return ordered_vmem_block_count;
}

static void loom_amdgpu_wait_classification_classify_vmem_suffixes(
    const loom_low_schedule_table_t* schedule,
    loom_amdgpu_wait_frontier_node_t* nodes,
    loom_amdgpu_wait_vmem_block_t* vmem_blocks) {
  for (iree_host_size_t block_index = 0; block_index < schedule->block_count;
       ++block_index) {
    const loom_low_schedule_block_t* block = &schedule->blocks[block_index];
    uint16_t younger_counts[LOOM_AMDGPU_VMEM_RESULT_ORDER_CLASS_COUNT] = {0};
    for (uint32_t i = block->scheduled_node_count; i > 0; --i) {
      const uint32_t node_index =
          schedule->scheduled_node_indices[block->scheduled_node_start + i - 1];
      loom_amdgpu_wait_frontier_node_t* node = &nodes[node_index];
      const loom_amdgpu_vmem_result_order_class_t order_class =
          loom_amdgpu_wait_frontier_node_vmem_completion_order(node);
      if (order_class == LOOM_AMDGPU_VMEM_RESULT_ORDER_UNKNOWN) {
        continue;
      }
      node->younger_vmem_result_count = younger_counts[order_class];
      if (younger_counts[order_class] != UINT16_MAX) {
        ++younger_counts[order_class];
      }
    }
    if (vmem_blocks != NULL) {
      memcpy(vmem_blocks[block_index].issue_counts,
             &younger_counts[LOOM_AMDGPU_VMEM_RESULT_ORDER_NOSAMPLER],
             sizeof(vmem_blocks[block_index].issue_counts));
    }
  }
}

// Classification has one hot caller. Preserve its caller specialization while
// retaining an external definition for ordinary non-LTO builds.
extern IREE_ATTRIBUTE_ALWAYS_INLINE iree_status_t
loom_amdgpu_wait_classification_build(
    const loom_low_schedule_table_t* schedule,
    const loom_low_allocation_table_t* allocation,
    const loom_amdgpu_processor_properties_t* processor_properties,
    const loom_amdgpu_wait_packet_target_t* wait_packet_target,
    bool summarize_fixed_states, iree_arena_allocator_t* arena,
    loom_amdgpu_wait_classification_t* IREE_RESTRICT out_classification) {
  *out_classification = (loom_amdgpu_wait_classification_t){0};
  IREE_RETURN_IF_ERROR(loom_amdgpu_wait_classification_allocate(
      schedule, arena, out_classification));
  if (summarize_fixed_states) {
    out_classification->fixed_state_mask =
        loom_amdgpu_wait_classification_fixed_states(schedule, allocation);
  }
  loom_amdgpu_wait_classification_classify_hazards(schedule,
                                                   out_classification);
  loom_amdgpu_wait_classification_classify_effects(schedule,
                                                   out_classification);
  loom_amdgpu_wait_classification_classify_storage_progress(
      schedule, allocation, out_classification);
  if (out_classification->wait_bounds_count != 0) {
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate_array(arena, out_classification->wait_bounds_count,
                                  sizeof(*out_classification->wait_bounds),
                                  (void**)&out_classification->wait_bounds));
  }
  const uint32_t ordered_vmem_block_count =
      loom_amdgpu_wait_classification_finish_nodes(
          schedule, allocation, processor_properties, wait_packet_target,
          out_classification);
  if (schedule->block_count > 1 && ordered_vmem_block_count != 0) {
    loom_amdgpu_wait_vmem_block_t* vmem_blocks = NULL;
    if (ordered_vmem_block_count > 1 &&
        schedule->cfg_graph.reverse_postorder.count > 2) {
      IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
          arena, schedule->block_count, sizeof(*vmem_blocks),
          (void**)&vmem_blocks));
      memset(vmem_blocks, 0, schedule->block_count * sizeof(*vmem_blocks));
    }
    loom_amdgpu_wait_classification_classify_vmem_suffixes(
        schedule, out_classification->frontier_nodes, vmem_blocks);
    if (vmem_blocks != NULL) {
      loom_amdgpu_wait_vmem_propagate_counts(&schedule->cfg_graph, vmem_blocks);
      out_classification->vmem_blocks = vmem_blocks;
    }
  }
  return iree_ok_status();
}
