// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/schedule/target_pressure.h"

#include <string.h>

#include "iree/base/internal/math.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/schedule/call_pressure.h"
#include "loom/codegen/low/schedule/completion_pressure.h"
#include "loom/codegen/low/schedule/pressure_lifetime.h"
#include "loom/target/residency.h"

static uint64_t loom_low_schedule_project_live_units(
    uint64_t current_live_units, int64_t delta_units) {
  if (delta_units < 0) {
    const uint64_t removed_units = (uint64_t)(-delta_units);
    IREE_ASSERT_LE(removed_units, current_live_units);
    return current_live_units - removed_units;
  }
  const uint64_t added_units = (uint64_t)delta_units;
  IREE_ASSERT_LE(added_units, UINT64_MAX - current_live_units);
  return current_live_units + added_units;
}

static uint32_t loom_low_schedule_constrained_completion_capacity(
    const loom_low_schedule_build_state_t* state, uint16_t reg_class_id) {
  const uint16_t pressure_set_id =
      loom_low_schedule_reg_class_pressure_set_id(state, reg_class_id);
  if (pressure_set_id == 0) {
    return state->pressure_limits.by_reg_class[reg_class_id];
  }
  return state->pressure_limits.pressure_sets[pressure_set_id].live_unit_limit;
}

iree_status_t loom_low_schedule_target_pressure_initialize_completion_domains(
    loom_low_schedule_build_state_t* state) {
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;

  // The domain-ID table doubles as a constrained-class marker until the class
  // scan replaces each marker with its final dense ID.
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->scratch_arena, descriptor_set->reg_class_count,
      sizeof(*state->pressure_limits
                  .constrained_completion_domain_ids_by_reg_class),
      (void**)&state->pressure_limits
          .constrained_completion_domain_ids_by_reg_class));
  memset(state->pressure_limits.constrained_completion_domain_ids_by_reg_class,
         0xFF,
         descriptor_set->reg_class_count *
             sizeof(*state->pressure_limits
                         .constrained_completion_domain_ids_by_reg_class));
  for (loom_value_ordinal_t value_ordinal = 0;
       value_ordinal < state->value_domain->value_count; ++value_ordinal) {
    const uint16_t reg_class_id =
        state->values[value_ordinal].register_class_id;
    if (reg_class_id != LOOM_LOW_REG_CLASS_NONE &&
        loom_low_schedule_value_has_constrained_register(
            &state->values[value_ordinal])) {
      state->pressure_limits
          .constrained_completion_domain_ids_by_reg_class[reg_class_id] = 0;
    }
  }

  uint32_t completion_domain_count = 0;
  for (uint32_t reg_class_id = 0;
       reg_class_id < descriptor_set->reg_class_count; ++reg_class_id) {
    uint16_t* completion_domain_id =
        &state->pressure_limits
             .constrained_completion_domain_ids_by_reg_class[reg_class_id];
    if (*completion_domain_id == UINT16_MAX) {
      continue;
    }
    const uint32_t capacity = loom_low_schedule_constrained_completion_capacity(
        state, (uint16_t)reg_class_id);
    if (capacity == UINT32_MAX) {
      *completion_domain_id = UINT16_MAX;
      continue;
    }
    const uint16_t pressure_set_id =
        loom_low_schedule_reg_class_pressure_set_id(state,
                                                    (uint16_t)reg_class_id);
    if (pressure_set_id == 0) {
      *completion_domain_id = (uint16_t)completion_domain_count++;
      continue;
    }
    loom_low_schedule_pressure_set_limit_t* pressure_set_limit =
        &state->pressure_limits.pressure_sets[pressure_set_id];
    if (pressure_set_limit->constrained_completion_domain_id == UINT16_MAX) {
      pressure_set_limit->constrained_completion_domain_id =
          (uint16_t)completion_domain_count++;
    }
    *completion_domain_id =
        pressure_set_limit->constrained_completion_domain_id;
  }
  if (completion_domain_count >= UINT16_MAX) {
    return iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "low schedule bounded constrained storage domain count exceeds "
        "uint16_t capacity");
  }
  if (completion_domain_count == 0) {
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      state->scratch_arena, completion_domain_count,
      sizeof(*state->pressure_limits.constrained_completion_domains),
      (void**)&state->pressure_limits.constrained_completion_domains));
  for (uint32_t reg_class_id = 0;
       reg_class_id < descriptor_set->reg_class_count; ++reg_class_id) {
    const uint16_t completion_domain_id =
        state->pressure_limits
            .constrained_completion_domain_ids_by_reg_class[reg_class_id];
    if (completion_domain_id == UINT16_MAX) {
      continue;
    }
    state->pressure_limits
        .constrained_completion_domains[completion_domain_id] =
        (loom_low_schedule_completion_domain_t){
            .capacity = loom_low_schedule_constrained_completion_capacity(
                state, (uint16_t)reg_class_id),
            .reg_class_id = (uint16_t)reg_class_id,
        };
  }
  state->pressure_limits.constrained_completion_domain_count =
      (uint16_t)completion_domain_count;
  const iree_host_size_t value_count = state->value_domain->value_count;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(state->scratch_arena, value_count,
                                sizeof(*state->value_constrained_completions),
                                (void**)&state->value_constrained_completions));
  for (loom_value_ordinal_t ordinal = 0; ordinal < value_count; ++ordinal) {
    state->value_constrained_completions[ordinal] =
        (loom_low_schedule_constrained_completion_path_t){
            .activation_units = UINT32_MAX,
            .sink = LOOM_LOW_SCHEDULE_NODE_NONE,
        };
  }
  return iree_ok_status();
}

static void loom_low_schedule_record_crossed_pressure_cliff(
    loom_low_schedule_candidate_score_t* score,
    loom_low_schedule_pressure_source_kind_t source_kind, uint16_t source_id,
    uint32_t cliff_units) {
  if (score->pressure_cliff_units != LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE) {
    return;
  }
  score->pressure_cliff_source_kind = source_kind;
  score->pressure_cliff_source_id = source_id;
  score->pressure_cliff_units = cliff_units;
  score->units_until_pressure_cliff = LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE;
}

static void loom_low_schedule_record_upcoming_pressure_cliff(
    loom_low_schedule_candidate_score_t* score,
    loom_low_schedule_pressure_source_kind_t source_kind, uint16_t source_id,
    uint32_t units_until_cliff) {
  if (score->pressure_cliff_units != LOOM_LOW_SCHEDULE_PRESSURE_CLIFF_NONE ||
      units_until_cliff >= score->units_until_pressure_cliff) {
    return;
  }
  score->pressure_cliff_source_kind = source_kind;
  score->pressure_cliff_source_id = source_id;
  score->units_until_pressure_cliff = units_until_cliff;
}

static void loom_low_schedule_project_candidate_resource_pressure(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state) {
  for (iree_host_size_t i = 0;
       i < pressure_state->candidate_delta_touched_count; ++i) {
    const uint16_t reg_class_id =
        pressure_state->candidate_delta_touched_reg_class_ids[i];
    const uint64_t projected_live_units = loom_low_schedule_project_live_units(
        pressure_state->current_live_units_by_reg_class[reg_class_id],
        pressure_state->candidate_delta_units_by_reg_class[reg_class_id]);
    const uint64_t peak_live_units =
        pressure_state->resources.peak_live_units_by_reg_class[reg_class_id];
    if (projected_live_units <= peak_live_units) {
      continue;
    }
    const loom_target_residency_derived_member_range_t range =
        loom_target_residency_derived_resource_member_range(
            state->pressure_resources, reg_class_id);
    for (uint16_t j = 0; j < range.count; ++j) {
      const uint16_t member_index =
          state->pressure_resources
              ->member_indices_by_direct_resource[range.start + j];
      const loom_target_residency_derived_member_t* member =
          &state->pressure_resources->members[member_index];
      IREE_ASSERT_EQ(member->direct_resource_id, reg_class_id);
      const uint64_t peak_contribution =
          loom_target_residency_round_resource_units(
              peak_live_units, member->contribution_granularity);
      const uint64_t projected_contribution =
          loom_target_residency_round_resource_units(
              projected_live_units, member->contribution_granularity);
      loom_low_schedule_resource_pressure_record_t* record =
          &pressure_state->resources.records[member->resource_id];
      if (!iree_any_bit_set(
              record->flags,
              LOOM_LOW_SCHEDULE_RESOURCE_PRESSURE_FLAG_CANDIDATE_TOUCHED)) {
        record->flags |=
            LOOM_LOW_SCHEDULE_RESOURCE_PRESSURE_FLAG_CANDIDATE_TOUCHED;
        pressure_state->resources.candidate_touched_ids
            [pressure_state->resources.candidate_touched_count++] =
            member->resource_id;
      }
      record->candidate_added_units = iree_math_saturating_add_u64(
          record->candidate_added_units,
          projected_contribution - peak_contribution);
    }
  }
}

static void loom_low_schedule_score_candidate_resource_pressure(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_candidate_score_t* score) {
  uint32_t resource_penalty = pressure_state->resources.pressure_cliff_penalty;
  for (uint16_t i = 0; i < pressure_state->resources.candidate_touched_count;
       ++i) {
    const uint16_t resource_id =
        pressure_state->resources.candidate_touched_ids[i];
    const loom_low_schedule_resource_pressure_record_t* record =
        &pressure_state->resources.records[resource_id];
    const uint64_t projected_peak_units = iree_math_saturating_add_u64(
        record->current_peak_units, record->candidate_added_units);
    const loom_target_residency_derived_resource_t* resource =
        &state->pressure_resources->resources[resource_id];
    const uint16_t cliff_end = resource->cliff_start + resource->cliff_count;
    if (record->next_cliff_index == cliff_end) {
      continue;
    }
    const loom_target_residency_cliff_t* cliffs =
        &state->pressure_resources->cliffs[record->next_cliff_index];
    const iree_host_size_t cliff_count = cliff_end - record->next_cliff_index;
    const uint32_t initial_tier =
        iree_min(cliffs[0].tier_before, state->options->residency.tier_limit);
    loom_target_residency_cliff_evaluation_t evaluation;
    loom_target_residency_evaluate_cliffs(cliffs, cliff_count, initial_tier,
                                          projected_peak_units, &evaluation);
    const uint32_t penalty = initial_tier - evaluation.tier;
    resource_penalty = iree_math_saturating_add_u32(resource_penalty, penalty);
    if (penalty != 0) {
      loom_low_schedule_record_crossed_pressure_cliff(
          score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_RESOURCE, resource_id,
          cliffs[0].cliff_units);
    }
    if (record->candidate_added_units != 0 &&
        iree_any_bit_set(
            evaluation.flags,
            LOOM_TARGET_RESIDENCY_CLIFF_EVALUATION_FLAG_HAS_WORSE_TIER)) {
      loom_low_schedule_record_upcoming_pressure_cliff(
          score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_RESOURCE, resource_id,
          (uint32_t)evaluation.additional_units_to_worse_tier);
    }
  }
  score->pressure_cliff_penalty = iree_math_saturating_add_u32(
      score->pressure_cliff_penalty, resource_penalty);
}

static void loom_low_schedule_score_candidate_pressure_cliffs_for_class(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_candidate_score_t* score, uint16_t reg_class_id) {
  const uint64_t current_live_units =
      pressure_state->current_live_units_by_reg_class[reg_class_id];
  const int64_t delta_units =
      pressure_state->candidate_delta_touched_flags[reg_class_id]
          ? pressure_state->candidate_delta_units_by_reg_class[reg_class_id]
          : 0;
  if (current_live_units == 0 && delta_units == 0) {
    return;
  }
  const uint64_t projected_live_units =
      loom_low_schedule_project_live_units(current_live_units, delta_units);
  const loom_target_residency_cliff_range_t range =
      loom_target_residency_direct_resource_cliff_range(state->pressure_cliffs,
                                                        reg_class_id);
  IREE_ASSERT(pressure_state->first_actionable_pressure_cliff_indices != NULL);
  const uint32_t first_actionable_cliff =
      pressure_state->first_actionable_pressure_cliff_indices[reg_class_id];
  const uint32_t cliff_end = range.start + range.count;
  if (first_actionable_cliff == cliff_end) {
    return;
  }
  const loom_target_residency_cliff_t* cliffs =
      &state->pressure_cliffs->cliffs[first_actionable_cliff];
  const uint32_t initial_tier =
      iree_min(cliffs[0].tier_before, state->options->residency.tier_limit);
  loom_target_residency_cliff_evaluation_t evaluation;
  loom_target_residency_evaluate_cliffs(
      cliffs, cliff_end - first_actionable_cliff, initial_tier,
      projected_live_units, &evaluation);
  // Protect target tiers that the source order preserves. Cliffs already
  // crossed by the authored function are excluded so greedy local decisions
  // do not attempt a global residency recovery.
  const uint32_t penalty = initial_tier - evaluation.tier;
  score->pressure_cliff_penalty =
      iree_math_saturating_add_u32(score->pressure_cliff_penalty, penalty);
  if (penalty != 0) {
    loom_low_schedule_record_crossed_pressure_cliff(
        score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_CLASS, reg_class_id,
        cliffs[0].cliff_units);
  }
  if (delta_units > 0 &&
      iree_any_bit_set(
          evaluation.flags,
          LOOM_TARGET_RESIDENCY_CLIFF_EVALUATION_FLAG_HAS_WORSE_TIER)) {
    loom_low_schedule_record_upcoming_pressure_cliff(
        score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_CLASS, reg_class_id,
        (uint32_t)evaluation.additional_units_to_worse_tier);
  }
}

static void loom_low_schedule_score_candidate_pressure_cliffs(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_candidate_score_t* score) {
  if (state->pressure_cliffs == NULL ||
      state->pressure_cliffs->cliff_count == 0 ||
      pressure_state->current_live_units_by_reg_class == NULL) {
    return;
  }
  for (iree_host_size_t i = 0; i < pressure_state->block_reg_class_count; ++i) {
    loom_low_schedule_score_candidate_pressure_cliffs_for_class(
        state, pressure_state, score, pressure_state->block_reg_class_ids[i]);
  }
  for (iree_host_size_t i = 0;
       i < pressure_state->candidate_delta_touched_count; ++i) {
    const uint16_t reg_class_id =
        pressure_state->candidate_delta_touched_reg_class_ids[i];
    if (pressure_state->block_reg_class_touched_flags[reg_class_id]) {
      continue;
    }
    loom_low_schedule_score_candidate_pressure_cliffs_for_class(
        state, pressure_state, score, reg_class_id);
  }
}

static void loom_low_schedule_score_candidate_pressure_limit(
    loom_low_schedule_candidate_score_t* score, uint16_t reg_class_id,
    uint32_t limit_units, uint64_t current_live_units, int64_t delta_units,
    uint64_t transient_added_units, uint32_t packing_reserve_units,
    uint32_t constrained_activation_units, bool requires_hard_register_capacity,
    bool opens_constrained_lifetime) {
  if (limit_units == UINT32_MAX) {
    return;
  }
  if (current_live_units == 0 && delta_units == 0 &&
      transient_added_units == 0) {
    return;
  }
  const uint64_t projected_live_units =
      loom_low_schedule_project_live_units(current_live_units, delta_units);
  uint64_t candidate_live_units = projected_live_units;
  if (transient_added_units != 0) {
    candidate_live_units = iree_max(
        candidate_live_units, iree_math_saturating_add_u64(
                                  current_live_units, transient_added_units));
  }
  if (candidate_live_units > limit_units &&
      candidate_live_units > current_live_units) {
    if (requires_hard_register_capacity) {
      score->flags |=
          LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_EXCEEDS_CONSTRAINED_CAPACITY;
    } else {
      score->flags |= LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_OPENS_REGISTER_DEBT;
      loom_low_schedule_register_debt_word_t* debt =
          &score->register_debt[reg_class_id / 64];
      const uint64_t bank = UINT64_C(1) << (reg_class_id % 64);
      debt->banks |= bank;
      if (opens_constrained_lifetime) {
        score->flags |=
            LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_OPENS_CONSTRAINED_REGISTER_DEBT;
        debt->constrained_banks |= bank;
      }
    }
  }
  const uint64_t activation_reserve_units =
      delta_units > 0 ? score->activation_reserve_units : 0;
  const uint64_t constrained_activated_live_units =
      iree_math_saturating_add_u64(projected_live_units,
                                   constrained_activation_units);
  uint64_t required_live_units = iree_math_saturating_add_u64(
      projected_live_units, activation_reserve_units);
  required_live_units = iree_max(required_live_units, candidate_live_units);
  required_live_units =
      iree_math_saturating_add_u64(required_live_units, packing_reserve_units);
  uint64_t constrained_required_live_units =
      iree_max(constrained_activated_live_units, candidate_live_units);
  constrained_required_live_units = iree_math_saturating_add_u64(
      constrained_required_live_units, packing_reserve_units);
  // Retained per-domain activation is an exact warning about a hard capacity,
  // while the generic activation reserve still defines ordinary distance to
  // that capacity. Let domain activation add debt when it reaches the limit,
  // but do not let a fitting downstream transaction switch the whole ready
  // frontier into pressure recovery early.
  if (constrained_required_live_units >= limit_units) {
    required_live_units =
        iree_max(required_live_units, constrained_required_live_units);
  }
  if (projected_live_units >= limit_units) {
    const uint64_t persistent_limit_debt =
        projected_live_units - limit_units + 1;
    const uint32_t persistent_penalty = persistent_limit_debt > UINT32_MAX
                                            ? UINT32_MAX
                                            : (uint32_t)persistent_limit_debt;
    score->persistent_pressure_cliff_penalty = iree_math_saturating_add_u32(
        score->persistent_pressure_cliff_penalty, persistent_penalty);
  }
  if (required_live_units >= limit_units) {
    // Only growth in an occupied bank risks fragmentation. Speculative
    // downstream demand can cross a cliff before this placement reaches it.
    score->reaches_packing_reserve |=
        requires_hard_register_capacity && current_live_units != 0 &&
        delta_units > 1 && packing_reserve_units != 0 &&
        iree_math_saturating_add_u64(projected_live_units,
                                     packing_reserve_units) >= limit_units;
    const uint64_t required_limit_debt = required_live_units - limit_units + 1;
    const uint32_t penalty = required_limit_debt > UINT32_MAX
                                 ? UINT32_MAX
                                 : (uint32_t)required_limit_debt;
    score->pressure_cliff_penalty =
        iree_math_saturating_add_u32(score->pressure_cliff_penalty, penalty);
    loom_low_schedule_record_crossed_pressure_cliff(
        score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_CLASS, reg_class_id,
        limit_units);
    return;
  }
  // An unchanged bank's headroom cannot constrain demand in another bank.
  // Static alignment reserve does not establish candidate growth; retained
  // downstream activation that reaches capacity was handled above.
  if (candidate_live_units > current_live_units) {
    const uint64_t units_until_limit = limit_units - required_live_units;
    loom_low_schedule_record_upcoming_pressure_cliff(
        score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_CLASS, reg_class_id,
        (uint32_t)units_until_limit);
  }
}

static void loom_low_schedule_score_candidate_pressure_limit_for_class(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_candidate_score_t* score, uint16_t reg_class_id) {
  if (loom_low_schedule_reg_class_pressure_set_id(state, reg_class_id) != 0) {
    return;
  }
  const int64_t delta_units =
      pressure_state->candidate_delta_touched_flags[reg_class_id]
          ? pressure_state->candidate_delta_units_by_reg_class[reg_class_id]
          : 0;
  const uint64_t transient_added_units =
      pressure_state->candidate_delta_touched_flags[reg_class_id]
          ? loom_low_schedule_pressure_lifetime_transient_growth(
                delta_units,
                pressure_state->candidate_lifetime
                    .early_added_units[reg_class_id],
                pressure_state->candidate_lifetime
                    .late_released_units[reg_class_id])
          : 0;
  const uint16_t completion_domain_id =
      loom_low_schedule_constrained_completion_domain_id(state, reg_class_id);
  const uint32_t constrained_activation_units =
      completion_domain_id != UINT16_MAX &&
              pressure_state->candidate_constrained_activation_units != NULL
          ? pressure_state
                ->candidate_constrained_activation_units[completion_domain_id]
          : 0;
  loom_low_schedule_score_candidate_pressure_limit(
      score, reg_class_id, state->pressure_limits.by_reg_class[reg_class_id],
      pressure_state->current_live_units_by_reg_class[reg_class_id],
      delta_units, transient_added_units,
      pressure_state->packing_reserve_units_by_reg_class[reg_class_id],
      constrained_activation_units,
      iree_any_bit_set(
          state->target.descriptor_set->reg_classes[reg_class_id].flags,
          LOOM_LOW_REG_CLASS_FLAGS_REGISTER_FIRST),
      completion_domain_id != UINT16_MAX &&
          pressure_state->completion_pressure[completion_domain_id]
              .candidate_opens_lifetime);
}

static void loom_low_schedule_score_candidate_pressure_limit_for_pressure_set(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_candidate_score_t* score, uint16_t pressure_set_id) {
  const loom_low_schedule_pressure_set_record_t* record =
      &pressure_state->pressure_sets.records[pressure_set_id];
  const uint16_t reg_class_id =
      state->pressure_limits.pressure_sets[pressure_set_id]
          .representative_reg_class_id;
  const uint16_t completion_domain_id =
      loom_low_schedule_constrained_completion_domain_id(state, reg_class_id);
  const uint32_t constrained_activation_units =
      completion_domain_id != UINT16_MAX &&
              pressure_state->candidate_constrained_activation_units != NULL
          ? pressure_state
                ->candidate_constrained_activation_units[completion_domain_id]
          : 0;
  loom_low_schedule_score_candidate_pressure_limit(
      score, reg_class_id,
      state->pressure_limits.pressure_sets[pressure_set_id].live_unit_limit,
      record->current_live_units, record->candidate_delta_units,
      loom_low_schedule_pressure_lifetime_transient_growth(
          record->candidate_delta_units,
          record->candidate_lifetime.early_added_units,
          record->candidate_lifetime.late_released_units),
      record->packing_reserve_units, constrained_activation_units,
      state->pressure_limits.pressure_sets[pressure_set_id]
          .all_classes_unspillable,
      completion_domain_id != UINT16_MAX &&
          pressure_state->completion_pressure[completion_domain_id]
              .candidate_opens_lifetime);
}

static void loom_low_schedule_score_candidate_pressure_limits(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_low_schedule_candidate_score_t* score) {
  if (state->pressure_limits.by_reg_class == NULL ||
      pressure_state->current_live_units_by_reg_class == NULL) {
    return;
  }
  for (iree_host_size_t i = 0; i < pressure_state->block_reg_class_count; ++i) {
    loom_low_schedule_score_candidate_pressure_limit_for_class(
        state, pressure_state, score, pressure_state->block_reg_class_ids[i]);
  }
  for (iree_host_size_t i = 0;
       i < pressure_state->candidate_delta_touched_count; ++i) {
    const uint16_t reg_class_id =
        pressure_state->candidate_delta_touched_reg_class_ids[i];
    if (pressure_state->block_reg_class_touched_flags[reg_class_id]) {
      continue;
    }
    loom_low_schedule_score_candidate_pressure_limit_for_class(
        state, pressure_state, score, reg_class_id);
  }
  for (iree_host_size_t i = 0; i < pressure_state->pressure_sets.block_count;
       ++i) {
    loom_low_schedule_score_candidate_pressure_limit_for_pressure_set(
        state, pressure_state, score,
        pressure_state->pressure_sets.block_ids[i]);
  }
  for (iree_host_size_t i = 0;
       i < pressure_state->pressure_sets.candidate_delta_touched_count; ++i) {
    const uint16_t pressure_set_id =
        pressure_state->pressure_sets.candidate_delta_touched_ids[i];
    if (iree_any_bit_set(
            pressure_state->pressure_sets.records[pressure_set_id].flags,
            LOOM_LOW_SCHEDULE_PRESSURE_SET_FLAG_BLOCK_TOUCHED)) {
      continue;
    }
    loom_low_schedule_score_candidate_pressure_limit_for_pressure_set(
        state, pressure_state, score, pressure_set_id);
  }
}

uint64_t loom_low_schedule_register_packing_contribution(
    uint64_t register_units,
    const loom_low_register_packing_resource_member_t* member) {
  const uint64_t group_count =
      register_units / member->register_unit_count +
      (register_units % member->register_unit_count != 0);
  return iree_math_saturating_mul_u64(group_count, member->resource_unit_count);
}

uint32_t loom_low_schedule_register_packing_member_capacity(
    uint32_t register_unit_capacity,
    const loom_low_register_packing_resource_t* resource,
    const loom_low_register_packing_resource_member_t* member) {
  if (register_unit_capacity == UINT32_MAX) {
    return resource->capacity;
  }
  const uint64_t capacity =
      ((uint64_t)register_unit_capacity / member->register_unit_count) *
      member->resource_unit_count;
  return (uint32_t)iree_min(capacity, resource->capacity);
}

uint32_t loom_low_schedule_register_packing_resource_capacity(
    const loom_low_schedule_build_state_t* state, uint16_t resource_id) {
  IREE_ASSERT_LT(resource_id,
                 state->target.descriptor_set->register_packing_resource_count);
  IREE_ASSERT(state->pressure_limits.register_packing_resource_capacities !=
              NULL);
  return state->pressure_limits
      .register_packing_resource_capacities[resource_id];
}

void loom_low_schedule_target_pressure_reset_current_packing_units(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state) {
  if (pressure_state->current_register_packing_units == NULL) {
    return;
  }
  memset(pressure_state->current_register_packing_units, 0,
         state->target.descriptor_set->register_packing_resource_count *
             sizeof(*pressure_state->current_register_packing_units));
}

void loom_low_schedule_target_pressure_adjust_current_packing_units(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint16_t reg_class_id,
    int64_t delta_units) {
  if (delta_units == 0 ||
      pressure_state->current_register_packing_units == NULL) {
    return;
  }
  const uint64_t current_live_units =
      pressure_state->current_live_units_by_reg_class[reg_class_id];
  const uint64_t projected_live_units =
      loom_low_schedule_project_live_units(current_live_units, delta_units);
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;
  for (uint16_t resource_id = 0;
       resource_id < descriptor_set->register_packing_resource_count;
       ++resource_id) {
    if (loom_low_schedule_register_packing_resource_capacity(
            state, resource_id) == UINT32_MAX) {
      continue;
    }
    const loom_low_register_packing_resource_t* resource =
        &descriptor_set->register_packing_resources[resource_id];
    const uint16_t member_end = resource->member_start + resource->member_count;
    for (uint16_t member_index = resource->member_start;
         member_index < member_end; ++member_index) {
      const loom_low_register_packing_resource_member_t* member =
          &descriptor_set->register_packing_resource_members[member_index];
      if (member->reg_class_id != reg_class_id) {
        continue;
      }
      const uint64_t current_contribution =
          loom_low_schedule_register_packing_contribution(current_live_units,
                                                          member);
      const uint64_t projected_contribution =
          loom_low_schedule_register_packing_contribution(projected_live_units,
                                                          member);
      uint64_t* resource_units =
          &pressure_state->current_register_packing_units[resource_id];
      IREE_ASSERT_LE(current_contribution, *resource_units);
      *resource_units = iree_math_saturating_add_u64(
          *resource_units - current_contribution, projected_contribution);
      break;
    }
  }
}

// Returns true when |resource| contributes no pressure signal beyond one
// direct register-pressure domain. Aggregate members retain distinct
// completion semantics even when their instantaneous units happen to match.
static bool loom_low_schedule_register_packing_resource_is_redundant(
    const loom_low_schedule_build_state_t* state,
    const loom_low_register_packing_resource_t* resource,
    const uint8_t* active_reg_classes, uint32_t resource_capacity) {
  uint16_t direct_pressure_set_id = 0;
  uint16_t direct_reg_class_id = LOOM_LOW_REG_CLASS_NONE;
  const uint16_t member_end = resource->member_start + resource->member_count;
  for (uint16_t member_index = resource->member_start;
       member_index < member_end; ++member_index) {
    const loom_low_register_packing_resource_member_t* member =
        &state->target.descriptor_set
             ->register_packing_resource_members[member_index];
    if (!active_reg_classes[member->reg_class_id]) {
      continue;
    }
    if (iree_any_bit_set(
            resource->flags,
            LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_HAS_AGGREGATE_MEMBER) ||
        member->register_unit_count != 1 || member->resource_unit_count != 1) {
      return false;
    }

    const uint16_t pressure_set_id =
        loom_low_schedule_reg_class_pressure_set_id(state,
                                                    member->reg_class_id);
    const uint32_t direct_capacity =
        pressure_set_id != 0
            ? state->pressure_limits.pressure_sets[pressure_set_id]
                  .live_unit_limit
            : state->pressure_limits.by_reg_class[member->reg_class_id];
    if (direct_capacity != resource_capacity) {
      return false;
    }
    if (direct_reg_class_id == LOOM_LOW_REG_CLASS_NONE) {
      direct_pressure_set_id = pressure_set_id;
      direct_reg_class_id = member->reg_class_id;
    } else if (pressure_set_id != direct_pressure_set_id ||
               (pressure_set_id == 0 &&
                member->reg_class_id != direct_reg_class_id)) {
      return false;
    }
  }
  return true;
}

iree_status_t loom_low_schedule_target_pressure_initialize_packing_resources(
    loom_low_schedule_build_state_t* state, const uint8_t* active_reg_classes) {
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;
  const uint16_t resource_count =
      descriptor_set->register_packing_resource_count;
  if (resource_count == 0) {
    return iree_ok_status();
  }

  uint32_t* capacities = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(state->scratch_arena, resource_count,
                                sizeof(*capacities), (void**)&capacities));
  memset(capacities, 0xFF, resource_count * sizeof(*capacities));
  state->pressure_limits.register_packing_resource_capacities = capacities;

  for (uint16_t resource_id = 0; resource_id < resource_count; ++resource_id) {
    const loom_low_register_packing_resource_t* resource =
        &descriptor_set->register_packing_resources[resource_id];
    const loom_low_register_packing_resource_member_t* capacity_member =
        &descriptor_set->register_packing_resource_members
             [resource->capacity_member_index];
    const uint32_t source_capacity =
        loom_low_allocation_target_constraints_reg_class_schedulable_unit_capacity(
            state->allocation_constraints, capacity_member->reg_class_id);
    const uint32_t effective_capacity =
        loom_low_schedule_register_packing_member_capacity(
            source_capacity, resource, capacity_member);
    if (loom_low_schedule_register_packing_resource_is_redundant(
            state, resource, active_reg_classes, effective_capacity)) {
      continue;
    }
    capacities[resource_id] = effective_capacity;
    ++state->pressure_limits.active_register_packing_resource_count;
  }
  return iree_ok_status();
}

static bool loom_low_schedule_register_packing_resource_contains_class(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_register_packing_resource_t* resource,
    uint16_t reg_class_id) {
  const uint16_t member_end = resource->member_start + resource->member_count;
  for (uint16_t member_index = resource->member_start;
       member_index < member_end; ++member_index) {
    if (descriptor_set->register_packing_resource_members[member_index]
            .reg_class_id == reg_class_id) {
      return true;
    }
  }
  return false;
}

static uint32_t loom_low_schedule_value_register_packing_completion_sink(
    const loom_low_schedule_build_state_t* state,
    loom_value_ordinal_t value_ordinal, uint16_t resource_id) {
  const loom_low_schedule_value_record_t* value = &state->values[value_ordinal];
  const uint32_t producer_node = state->value_producer_nodes[value_ordinal];
  if (producer_node == LOOM_LOW_SCHEDULE_NODE_NONE ||
      iree_any_bit_set(value->flags, LOOM_LOW_SCHEDULE_VALUE_FLAG_FORWARDED)) {
    return LOOM_LOW_SCHEDULE_NODE_NONE;
  }
  return loom_low_schedule_const_register_packing_row(
      state, state->node_register_packing.completion_sinks,
      producer_node)[resource_id];
}

void loom_low_schedule_target_pressure_reset_packing_completions(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state) {
  const uint16_t resource_count =
      state->target.descriptor_set->register_packing_resource_count;
  if (resource_count == 0 ||
      pressure_state->active_register_packing_completion_sinks == NULL) {
    return;
  }
  memset(pressure_state->active_register_packing_completion_sinks, 0xFF,
         resource_count *
             sizeof(*pressure_state->active_register_packing_completion_sinks));
  memset(pressure_state->active_register_packing_completion_value_counts, 0,
         resource_count *
             sizeof(*pressure_state
                         ->active_register_packing_completion_value_counts));
}

void loom_low_schedule_target_pressure_add_packing_completion_value(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_value_ordinal_t value_ordinal) {
  if (pressure_state->active_register_packing_completion_sinks == NULL) {
    return;
  }
  const loom_low_schedule_value_record_t* value = &state->values[value_ordinal];
  const uint16_t reg_class_id = value->register_class_id;
  if (reg_class_id == LOOM_LOW_REG_CLASS_NONE || value->unit_count == 0) {
    return;
  }
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;
  for (uint16_t resource_id = 0;
       resource_id < descriptor_set->register_packing_resource_count;
       ++resource_id) {
    if (loom_low_schedule_register_packing_resource_capacity(
            state, resource_id) == UINT32_MAX) {
      continue;
    }
    const loom_low_register_packing_resource_t* resource =
        &descriptor_set->register_packing_resources[resource_id];
    if (!loom_low_schedule_register_packing_resource_contains_class(
            descriptor_set, resource, reg_class_id)) {
      continue;
    }
    const uint32_t completion_sink =
        loom_low_schedule_value_register_packing_completion_sink(
            state, value_ordinal, resource_id);
    if (completion_sink == LOOM_LOW_SCHEDULE_NODE_NONE ||
        state->nodes[completion_sink].scheduled_ordinal !=
            LOOM_LOW_SCHEDULE_NODE_NONE) {
      continue;
    }
    uint32_t* active_sink =
        &pressure_state->active_register_packing_completion_sinks[resource_id];
    if (*active_sink == LOOM_LOW_SCHEDULE_NODE_NONE ||
        completion_sink < *active_sink) {
      *active_sink = completion_sink;
      pressure_state
          ->active_register_packing_completion_value_counts[resource_id] = 1;
    } else if (completion_sink == *active_sink) {
      uint32_t* active_value_count =
          &pressure_state
               ->active_register_packing_completion_value_counts[resource_id];
      IREE_ASSERT_NE(*active_value_count, UINT32_MAX);
      ++*active_value_count;
    }
  }
}

void loom_low_schedule_target_pressure_remove_packing_completion_value(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    loom_value_ordinal_t value_ordinal) {
  if (pressure_state->active_register_packing_completion_sinks == NULL) {
    return;
  }
  const loom_low_schedule_value_record_t* value = &state->values[value_ordinal];
  const uint16_t reg_class_id = value->register_class_id;
  if (reg_class_id == LOOM_LOW_REG_CLASS_NONE || value->unit_count == 0) {
    return;
  }
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;
  for (uint16_t resource_id = 0;
       resource_id < descriptor_set->register_packing_resource_count;
       ++resource_id) {
    if (loom_low_schedule_register_packing_resource_capacity(
            state, resource_id) == UINT32_MAX) {
      continue;
    }
    const loom_low_register_packing_resource_t* resource =
        &descriptor_set->register_packing_resources[resource_id];
    if (!loom_low_schedule_register_packing_resource_contains_class(
            descriptor_set, resource, reg_class_id)) {
      continue;
    }
    const uint32_t completion_sink =
        loom_low_schedule_value_register_packing_completion_sink(
            state, value_ordinal, resource_id);
    if (completion_sink == LOOM_LOW_SCHEDULE_NODE_NONE) {
      continue;
    }
    if (pressure_state->active_register_packing_completion_sinks[resource_id] !=
        completion_sink) {
      continue;
    }
    uint32_t* active_value_count =
        &pressure_state
             ->active_register_packing_completion_value_counts[resource_id];
    IREE_ASSERT_NE(*active_value_count, 0u);
    --*active_value_count;
  }
}

void loom_low_schedule_target_pressure_repair_packing_completions(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint32_t node_index) {
  if (pressure_state->active_register_packing_completion_sinks == NULL) {
    return;
  }
  const uint16_t resource_count =
      state->target.descriptor_set->register_packing_resource_count;
  for (uint16_t resource_id = 0; resource_id < resource_count; ++resource_id) {
    if (loom_low_schedule_register_packing_resource_capacity(
            state, resource_id) == UINT32_MAX) {
      continue;
    }
    const loom_low_register_packing_resource_t* resource =
        &state->target.descriptor_set->register_packing_resources[resource_id];
    uint32_t* active_sink =
        &pressure_state->active_register_packing_completion_sinks[resource_id];
    uint32_t* active_value_count =
        &pressure_state
             ->active_register_packing_completion_value_counts[resource_id];
    // New live values nominate their completion when they are added. An empty
    // resource stays empty until then; only a retired anchor needs rediscovery.
    if (*active_sink == LOOM_LOW_SCHEDULE_NODE_NONE ||
        (state->nodes[*active_sink].scheduled_ordinal ==
             LOOM_LOW_SCHEDULE_NODE_NONE &&
         *active_value_count != 0)) {
      continue;
    }
    *active_sink = LOOM_LOW_SCHEDULE_NODE_NONE;
    *active_value_count = 0;
    for (iree_host_size_t i = 0; i < pressure_state->block_value_count; ++i) {
      const loom_value_ordinal_t value_ordinal =
          pressure_state->block_value_ordinals[i];
      const loom_low_schedule_value_record_t* value =
          &state->values[value_ordinal];
      if (!iree_any_bit_set(value->flags, LOOM_LOW_SCHEDULE_VALUE_FLAG_LIVE) ||
          !loom_low_schedule_register_packing_resource_contains_class(
              state->target.descriptor_set, resource,
              value->register_class_id)) {
        continue;
      }
      const uint32_t completion_sink =
          loom_low_schedule_value_register_packing_completion_sink(
              state, value_ordinal, resource_id);
      if (completion_sink == LOOM_LOW_SCHEDULE_NODE_NONE ||
          state->nodes[completion_sink].scheduled_ordinal !=
              LOOM_LOW_SCHEDULE_NODE_NONE) {
        continue;
      }
      if (*active_sink == LOOM_LOW_SCHEDULE_NODE_NONE ||
          completion_sink < *active_sink) {
        *active_sink = completion_sink;
        *active_value_count = 1;
      } else if (completion_sink == *active_sink) {
        IREE_ASSERT_NE(*active_value_count, UINT32_MAX);
        ++*active_value_count;
      }
    }
  }
}

uint64_t loom_low_schedule_node_register_packing_result_units(
    const loom_low_schedule_build_state_t* state, uint32_t node_index,
    uint16_t resource_id) {
  return state->node_register_packing.result_units
      [(iree_host_size_t)node_index *
           state->target.descriptor_set->register_packing_resource_count +
       resource_id];
}

bool loom_low_schedule_node_retains_aggregate_packing_from_class(
    const loom_low_schedule_build_state_t* state, uint32_t node_index,
    uint16_t reg_class_id) {
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;
  for (uint16_t resource_id = 0;
       resource_id < descriptor_set->register_packing_resource_count;
       ++resource_id) {
    if (loom_low_schedule_register_packing_resource_capacity(
            state, resource_id) == UINT32_MAX) {
      continue;
    }
    const loom_low_register_packing_resource_t* resource =
        &descriptor_set->register_packing_resources[resource_id];
    if (!iree_any_bit_set(
            resource->flags,
            LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_HAS_AGGREGATE_MEMBER) ||
        !loom_low_schedule_register_packing_resource_contains_class(
            descriptor_set, resource, reg_class_id)) {
      continue;
    }
    if (loom_low_schedule_node_register_packing_result_units(
            state, node_index, resource_id) != 0) {
      return true;
    }
  }
  return false;
}

static uint64_t loom_low_schedule_node_register_packing_working_set(
    const loom_low_schedule_build_state_t* state, uint32_t node_index,
    const loom_low_register_packing_resource_t* resource,
    uint64_t* out_activation_units) {
  const uint16_t resource_id =
      (uint16_t)(resource -
                 state->target.descriptor_set->register_packing_resources);
  const uint64_t result_units =
      loom_low_schedule_node_register_packing_result_units(state, node_index,
                                                           resource_id);
  const uint64_t activation_units =
      state->node_register_packing.activation_units
          [(iree_host_size_t)node_index *
               state->target.descriptor_set->register_packing_resource_count +
           resource_id];
  *out_activation_units = activation_units;
  return iree_math_saturating_add_u64(result_units, activation_units);
}

static bool loom_low_schedule_candidate_advances_register_packing_completion(
    const loom_low_schedule_build_state_t* state,
    const loom_low_schedule_pressure_state_t* pressure_state,
    uint32_t candidate_node_index,
    const loom_low_register_packing_resource_t* resource) {
  uint64_t candidate_activation_units = 0;
  const uint64_t candidate_working_set =
      loom_low_schedule_node_register_packing_working_set(
          state, candidate_node_index, resource, &candidate_activation_units);
  const loom_low_schedule_node_t* candidate =
      &state->nodes[candidate_node_index];
  const loom_value_ordinal_t* operand_ordinals =
      loom_low_schedule_node_const_operand_ordinals(candidate);
  for (uint16_t operand_index = 0; operand_index < candidate->operand_count;
       ++operand_index) {
    const loom_value_ordinal_t value_ordinal = operand_ordinals[operand_index];
    const loom_low_schedule_value_record_t* value =
        &state->values[value_ordinal];
    const uint32_t producer_node = state->value_producer_nodes[value_ordinal];
    // The working-set comparison assumes the candidate replaces its producer.
    // A non-final use retains that storage and can expand an arbitrarily large
    // fanout before the operands needed to retire any result are ready.
    if (!iree_any_bit_set(value->flags, LOOM_LOW_SCHEDULE_VALUE_FLAG_LIVE) ||
        value->remaining_use_count !=
            pressure_state->candidate_operand_use_counts
                [operand_ordinals[operand_index]] ||
        producer_node == LOOM_LOW_SCHEDULE_NODE_NONE ||
        state->nodes[producer_node].block_index != candidate->block_index) {
      continue;
    }
    bool is_resource_member = false;
    const uint16_t member_end = resource->member_start + resource->member_count;
    for (uint16_t member_index = resource->member_start;
         member_index < member_end; ++member_index) {
      if (state->target.descriptor_set
              ->register_packing_resource_members[member_index]
              .reg_class_id == value->register_class_id) {
        is_resource_member = true;
        break;
      }
    }
    if (!is_resource_member) {
      continue;
    }
    uint64_t producer_activation_units = 0;
    const uint64_t producer_working_set =
        loom_low_schedule_node_register_packing_working_set(
            state, producer_node, resource, &producer_activation_units);
    if (producer_activation_units != 0 &&
        candidate_working_set <= producer_working_set) {
      return true;
    }
  }
  return false;
}

static bool loom_low_schedule_candidate_reaches_active_packing_completion(
    const loom_low_schedule_build_state_t* state,
    const loom_low_schedule_pressure_state_t* pressure_state,
    uint32_t candidate_node, uint16_t resource_id) {
  const uint32_t active_completion_sink =
      pressure_state->active_register_packing_completion_sinks[resource_id];
  if (active_completion_sink == LOOM_LOW_SCHEDULE_NODE_NONE) {
    return false;
  }
  const uint32_t candidate_completion_sink =
      loom_low_schedule_const_register_packing_row(
          state, state->node_register_packing.completion_sinks,
          candidate_node)[resource_id];
  return candidate_node == active_completion_sink ||
         candidate_completion_sink == active_completion_sink;
}

uint32_t loom_low_schedule_target_pressure_full_constrained_completion_capacity(
    const loom_low_schedule_build_state_t* state,
    const loom_low_schedule_pressure_state_t* pressure_state,
    uint16_t completion_domain_id) {
  const loom_low_schedule_completion_domain_t* domain =
      &state->pressure_limits
           .constrained_completion_domains[completion_domain_id];
  const uint16_t reg_class_id = domain->reg_class_id;
  const uint16_t pressure_set_id =
      loom_low_schedule_reg_class_pressure_set_id(state, reg_class_id);
  const uint64_t current_live_units =
      pressure_set_id != 0
          ? pressure_state->pressure_sets.records[pressure_set_id]
                .current_live_units
          : pressure_state->current_live_units_by_reg_class[reg_class_id];
  return current_live_units >= domain->capacity ? domain->capacity : UINT32_MAX;
}

static uint64_t loom_low_schedule_target_pressure_constrained_transaction_units(
    const loom_low_schedule_build_state_t* state,
    const loom_low_schedule_pressure_state_t* pressure_state,
    uint16_t completion_domain_id) {
  const loom_low_schedule_completion_domain_t* domain =
      &state->pressure_limits
           .constrained_completion_domains[completion_domain_id];
  const uint16_t reg_class_id = domain->reg_class_id;
  const uint16_t pressure_set_id =
      loom_low_schedule_reg_class_pressure_set_id(state, reg_class_id);
  uint64_t current_live_units = 0;
  int64_t candidate_delta_units = 0;
  uint64_t candidate_transient_added_units = 0;
  uint32_t packing_reserve_units = 0;
  if (pressure_set_id != 0) {
    const loom_low_schedule_pressure_set_record_t* record =
        &pressure_state->pressure_sets.records[pressure_set_id];
    current_live_units = record->current_live_units;
    candidate_delta_units = record->candidate_delta_units;
    candidate_transient_added_units =
        loom_low_schedule_pressure_lifetime_transient_growth(
            candidate_delta_units, record->candidate_lifetime.early_added_units,
            record->candidate_lifetime.late_released_units);
    packing_reserve_units = record->packing_reserve_units;
  } else {
    current_live_units =
        pressure_state->current_live_units_by_reg_class[reg_class_id];
    if (pressure_state->candidate_delta_touched_flags[reg_class_id]) {
      candidate_delta_units =
          pressure_state->candidate_delta_units_by_reg_class[reg_class_id];
      candidate_transient_added_units =
          loom_low_schedule_pressure_lifetime_transient_growth(
              candidate_delta_units,
              pressure_state->candidate_lifetime
                  .early_added_units[reg_class_id],
              pressure_state->candidate_lifetime
                  .late_released_units[reg_class_id]);
    }
    packing_reserve_units =
        pressure_state->packing_reserve_units_by_reg_class[reg_class_id];
  }
  const uint64_t projected_live_units = loom_low_schedule_project_live_units(
      current_live_units, candidate_delta_units);
  const uint64_t candidate_live_units =
      iree_max(projected_live_units,
               iree_math_saturating_add_u64(current_live_units,
                                            candidate_transient_added_units));
  const uint32_t activation_units =
      pressure_state
          ->candidate_constrained_activation_units[completion_domain_id];
  const uint64_t activated_live_units =
      iree_math_saturating_add_u64(projected_live_units, activation_units);
  return iree_math_saturating_add_u64(
      iree_max(candidate_live_units, activated_live_units),
      packing_reserve_units);
}

static void loom_low_schedule_score_active_constrained_completions(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state, uint32_t candidate_node,
    loom_low_schedule_candidate_score_t* score) {
  const uint16_t completion_domain_count =
      state->pressure_limits.constrained_completion_domain_count;
  for (uint16_t completion_domain_id = 0;
       completion_domain_id < completion_domain_count; ++completion_domain_id) {
    const loom_low_schedule_completion_domain_t* domain =
        &state->pressure_limits
             .constrained_completion_domains[completion_domain_id];
    const uint32_t capacity = domain->capacity;
    const loom_low_schedule_completion_pressure_t* required =
        &pressure_state->completion_pressure[completion_domain_id];
    if (required->candidate_delta_units > 0 &&
        required->live_units + (uint64_t)required->candidate_delta_units >=
            capacity) {
      const uint32_t sink = loom_low_schedule_completion_demand_select(
          &pressure_state->constrained_completion_demand, state->nodes,
          LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_TRANSACTION,
          completion_domain_id);
      if (sink != LOOM_LOW_SCHEDULE_NODE_NONE &&
          !loom_low_schedule_completion_demand_contains(
              &pressure_state->constrained_completion_demand,
              LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_TRANSACTION,
              completion_domain_id, candidate_node)) {
        score->flags |=
            LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_CONSUMES_COMPLETION_HEADROOM;
        score->consumes_non_replayable_headroom |=
            required->non_replayable_candidate_delta_units > 0 &&
            required->non_replayable_live_units +
                    (uint64_t)required->non_replayable_candidate_delta_units >=
                capacity;
      }
    }
    const bool can_improve_active =
        capacity < score->active_constrained_completion_capacity;
    const bool can_improve_transaction_final =
        capacity < score->active_constrained_transaction_final_capacity;
    if (!can_improve_active && !can_improve_transaction_final) {
      continue;
    }
    if (can_improve_active &&
        loom_low_schedule_target_pressure_full_constrained_completion_capacity(
            state, pressure_state, completion_domain_id) != UINT32_MAX) {
      const uint32_t final_sink = loom_low_schedule_completion_demand_select(
          &pressure_state->constrained_completion_demand, state->nodes,
          LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_FINAL, completion_domain_id);
      if (final_sink != LOOM_LOW_SCHEDULE_NODE_NONE &&
          loom_low_schedule_completion_demand_contains(
              &pressure_state->constrained_completion_demand,
              LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_FINAL,
              completion_domain_id, candidate_node)) {
        score->active_constrained_completion_capacity = capacity;
        score->active_constrained_completion_domain_id = completion_domain_id;
      }
    }
    if (loom_low_schedule_target_pressure_constrained_transaction_units(
            state, pressure_state, completion_domain_id) < capacity) {
      continue;
    }
    const uint32_t transaction_sink =
        loom_low_schedule_completion_demand_select(
            &pressure_state->constrained_completion_demand, state->nodes,
            LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_TRANSACTION,
            completion_domain_id);
    if (transaction_sink == LOOM_LOW_SCHEDULE_NODE_NONE ||
        !loom_low_schedule_completion_demand_contains(
            &pressure_state->constrained_completion_demand,
            LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_TRANSACTION,
            completion_domain_id, candidate_node)) {
      continue;
    }
    if (can_improve_active) {
      score->active_constrained_completion_capacity = capacity;
      score->active_constrained_completion_domain_id = completion_domain_id;
    }
    if (can_improve_transaction_final) {
      const uint32_t final_sink =
          loom_low_schedule_completion_demand_select_transaction_final(
              &pressure_state->constrained_completion_demand, state->nodes,
              completion_domain_id);
      if (final_sink != LOOM_LOW_SCHEDULE_NODE_NONE &&
          loom_low_schedule_completion_demand_contains(
              &pressure_state->constrained_completion_demand,
              LOOM_LOW_SCHEDULE_COMPLETION_SELECTION_TRANSACTION_FINAL,
              completion_domain_id, candidate_node)) {
        score->active_constrained_transaction_final_capacity = capacity;
      }
    }
  }
}

void loom_low_schedule_score_candidate_register_packing_resources(
    const loom_low_schedule_build_state_t* state,
    const loom_low_schedule_pressure_state_t* pressure_state,
    uint32_t candidate_node_index, loom_low_schedule_candidate_score_t* score) {
  const loom_low_descriptor_set_t* descriptor_set =
      state->target.descriptor_set;
  if (descriptor_set->register_packing_resource_count == 0 ||
      pressure_state->current_live_units_by_reg_class == NULL ||
      pressure_state->current_register_packing_units == NULL ||
      pressure_state->candidate_register_packing_activation_units == NULL) {
    return;
  }
  for (uint16_t resource_id = 0;
       resource_id < descriptor_set->register_packing_resource_count;
       ++resource_id) {
    const uint32_t capacity =
        loom_low_schedule_register_packing_resource_capacity(state,
                                                             resource_id);
    if (capacity == UINT32_MAX) {
      continue;
    }
    const loom_low_register_packing_resource_t* resource =
        &descriptor_set->register_packing_resources[resource_id];
    const bool has_aggregate_member = iree_any_bit_set(
        resource->flags,
        LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_HAS_AGGREGATE_MEMBER);
    const uint64_t current_units =
        pressure_state->current_register_packing_units[resource_id];
    uint64_t persistent_units = current_units;
    uint64_t early_required_units = current_units;
    uint64_t write_required_units = current_units;
    const uint16_t member_end = resource->member_start + resource->member_count;
    for (uint16_t member_index = resource->member_start;
         member_index < member_end; ++member_index) {
      const loom_low_register_packing_resource_member_t* member =
          &descriptor_set->register_packing_resource_members[member_index];
      const uint16_t reg_class_id = member->reg_class_id;
      if (!pressure_state->candidate_delta_touched_flags[reg_class_id]) {
        continue;
      }
      const uint64_t current_live_units =
          pressure_state->current_live_units_by_reg_class[reg_class_id];
      const uint64_t current_contribution =
          loom_low_schedule_register_packing_contribution(current_live_units,
                                                          member);
      const uint64_t projected_live_units =
          loom_low_schedule_project_live_units(
              current_live_units,
              pressure_state->candidate_delta_units_by_reg_class[reg_class_id]);
      const uint64_t early_live_units = iree_math_saturating_add_u64(
          current_live_units,
          pressure_state->candidate_lifetime.early_added_units[reg_class_id]);
      const uint64_t write_live_units = iree_math_saturating_add_u64(
          projected_live_units,
          pressure_state->candidate_lifetime.late_released_units[reg_class_id]);
      IREE_ASSERT_LE(current_contribution, persistent_units);
      persistent_units = iree_math_saturating_add_u64(
          persistent_units - current_contribution,
          loom_low_schedule_register_packing_contribution(projected_live_units,
                                                          member));
      IREE_ASSERT_LE(current_contribution, early_required_units);
      early_required_units = iree_math_saturating_add_u64(
          early_required_units - current_contribution,
          loom_low_schedule_register_packing_contribution(early_live_units,
                                                          member));
      IREE_ASSERT_LE(current_contribution, write_required_units);
      write_required_units = iree_math_saturating_add_u64(
          write_required_units - current_contribution,
          loom_low_schedule_register_packing_contribution(write_live_units,
                                                          member));
    }
    const uint64_t activation_units =
        pressure_state
            ->candidate_register_packing_activation_units[resource_id];
    const uint64_t activated_units =
        iree_math_saturating_add_u64(persistent_units, activation_units);
    // Compare complete phases: summing per-member peaks would count killed
    // inputs together with ordinary results that can reuse their storage.
    const uint64_t candidate_units =
        iree_max(early_required_units, write_required_units);
    // Only the candidate's own phases can make it immediately infeasible.
    // Downstream activation remains a pressure warning, not a hard overflow.
    if (iree_any_bit_set(resource->flags,
                         LOOM_LOW_REGISTER_PACKING_RESOURCE_FLAG_UNSPILLABLE) &&
        candidate_units > capacity && candidate_units > current_units) {
      score->flags |=
          LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_EXCEEDS_CONSTRAINED_CAPACITY;
    }
    const uint64_t required_units = iree_max(candidate_units, activated_units);
    const uint64_t units_until_capacity =
        required_units < capacity ? capacity - required_units : 0;
    const bool needs_completion_recovery =
        has_aggregate_member && activation_units != 0 &&
        units_until_capacity < activation_units;
    // A resource with headroom cannot borrow another bank's recovery priority.
    // Its own phase and activation projection establishes this constraint.
    if ((required_units >= capacity || needs_completion_recovery) &&
        candidate_node_index != LOOM_LOW_SCHEDULE_NODE_NONE) {
      // Retained identity proves progress toward this exact storage exit even
      // when a source has several remaining uses. Liveness still owns release.
      if (has_aggregate_member &&
          loom_low_schedule_candidate_reaches_active_packing_completion(
              state, pressure_state, candidate_node_index, resource_id)) {
        score->active_register_packing_completion_capacity = iree_min(
            score->active_register_packing_completion_capacity, capacity);
        score->flags |=
            LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_ADVANCES_CONSTRAINED_COMPLETION |
            LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_EXACT_PACKING_COMPLETION;
      } else if (
          loom_low_schedule_candidate_advances_register_packing_completion(
              state, pressure_state, candidate_node_index, resource) ||
          loom_low_schedule_pressure_candidate_unlocks_packing_continuation(
              state, pressure_state, candidate_node_index, resource)) {
        score->flags |=
            LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_ADVANCES_CONSTRAINED_COMPLETION;
      }
    }
    if (persistent_units > current_units) {
      score->flags |= LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_GROWS_PACKING_RESOURCE;
    }

    if (persistent_units == 0 && required_units == 0 && activation_units == 0) {
      continue;
    }

    if (persistent_units > capacity) {
      const uint64_t debt = persistent_units - capacity;
      score->persistent_pressure_cliff_penalty = iree_math_saturating_add_u32(
          score->persistent_pressure_cliff_penalty,
          debt > UINT32_MAX ? UINT32_MAX : (uint32_t)debt);
    }
    if (required_units > capacity) {
      const uint64_t debt = required_units - capacity;
      score->pressure_cliff_penalty = iree_math_saturating_add_u32(
          score->pressure_cliff_penalty,
          debt > UINT32_MAX ? UINT32_MAX : (uint32_t)debt);
      loom_low_schedule_record_crossed_pressure_cliff(
          score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_PACKING_RESOURCE,
          resource_id, capacity + 1u);
      continue;
    }

    if (needs_completion_recovery) {
      score->flags |=
          LOOM_LOW_SCHEDULE_CANDIDATE_FLAG_NEEDS_COMPLETION_RECOVERY;
    }
    if (required_units > current_units) {
      loom_low_schedule_record_upcoming_pressure_cliff(
          score, LOOM_LOW_SCHEDULE_PRESSURE_SOURCE_REGISTER_PACKING_RESOURCE,
          resource_id,
          units_until_capacity > UINT32_MAX ? UINT32_MAX
                                            : (uint32_t)units_until_capacity);
    }
  }
}

void loom_low_schedule_target_pressure_score_candidate(
    const loom_low_schedule_build_state_t* state,
    loom_low_schedule_pressure_state_t* pressure_state,
    uint32_t candidate_node_index, loom_low_schedule_candidate_score_t* score) {
  loom_low_schedule_score_candidate_pressure_cliffs(state, pressure_state,
                                                    score);
  if (state->pressure_resources != NULL) {
    loom_low_schedule_project_candidate_resource_pressure(state,
                                                          pressure_state);
    loom_low_schedule_score_candidate_resource_pressure(state, pressure_state,
                                                        score);
  }
  score->persistent_pressure_cliff_penalty = score->pressure_cliff_penalty;
  loom_low_schedule_score_candidate_register_packing_resources(
      state, pressure_state, candidate_node_index, score);
  loom_low_schedule_score_candidate_pressure_limits(state, pressure_state,
                                                    score);
  loom_low_schedule_completion_pressure_score_candidate(state, pressure_state,
                                                        score);
  loom_low_schedule_score_active_constrained_completions(
      state, pressure_state, candidate_node_index, score);
  loom_low_schedule_call_pressure_score_candidate(state, pressure_state,
                                                  candidate_node_index, score);
}
