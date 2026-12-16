// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/codegen/low/allocation/search.h"

#include "iree/base/internal/math.h"
#include "loom/codegen/low/allocation/live_range.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/allocation/write_interference.h"
#include "loom/ir/module.h"
#include "loom/target/residency.h"

static bool loom_low_allocation_search_align_up_u32(uint32_t value,
                                                    uint32_t alignment,
                                                    uint32_t* out_value) {
  if (alignment <= 1) {
    *out_value = value;
    return true;
  }
  const uint32_t remainder = value % alignment;
  if (remainder == 0) {
    *out_value = value;
    return true;
  }
  const uint32_t increment = alignment - remainder;
  if (value > UINT32_MAX - increment) {
    return false;
  }
  *out_value = value + increment;
  return true;
}

static bool loom_low_allocation_search_has_storage_release_records(
    const loom_low_allocation_search_context_t* context) {
  return context->storage_leases && context->storage_leases->lease_table &&
         context->storage_leases->lease_table->record_count != 0;
}

static bool loom_low_allocation_search_has_pressure_release_records(
    const loom_low_allocation_search_context_t* context) {
  return context->storage_leases != NULL &&
         context->storage_leases->pressure_release_record_count != 0;
}

static bool loom_low_allocation_search_pressure_release_may_affect_candidate(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate) {
  return loom_low_allocation_storage_lease_state_pressure_release_may_overlap(
      context->storage_leases, context->descriptor_set,
      context->active_set->live_range_sweep.point, candidate->end_point);
}

loom_low_allocation_assignment_t
loom_low_allocation_search_candidate_assignment(
    const loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval, uint16_t reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count) {
  const loom_value_ordinal_t value_ordinal =
      loom_module_value_ordinal_scratch_lookup(context->module,
                                               interval->value_id);
  const loom_liveness_segment_range_t segment_range =
      loom_low_allocation_unit_liveness_storage_segment_range_for_value_ordinal(
          context->unit_liveness, context->liveness, value_ordinal);
  loom_low_allocation_assignment_t candidate = {
      .value_id = interval->value_id,
      .descriptor_reg_class_id = reg_class_id,
      .flags = loom_low_allocation_unit_liveness_assignment_flags(
          context->unit_liveness, interval, value_ordinal,
          context->expanded_execution_values),
      .start_point =
          context->unit_liveness->values[value_ordinal].acquisition_start_point,
      .end_point =
          loom_low_allocation_live_range_interval_storage_end_point(interval),
      .liveness_segments = segment_range,
      .unit_count = interval->unit_count,
      .location_kind = location_kind,
      .location_base = location_base,
      .location_count = location_count,
      .unit_point_start =
          loom_low_allocation_unit_liveness_point_start_for_value_ordinal(
              context->unit_liveness, context->liveness, value_ordinal),
  };
  candidate.end_point =
      loom_low_allocation_live_range_assignment_max_unit_end_point(
          context->unit_liveness->end_points,
          context->unit_liveness->point_count, &candidate);
  return candidate;
}

typedef struct loom_low_allocation_search_identity_t {
  // Original SSA ordinal used by semantic placement policy, or INVALID for an
  // anonymous compiler-planned value.
  loom_value_ordinal_t value_ordinal;
  // Canonical identity used by retained-write interference.
  loom_low_allocation_storage_origin_t storage_origin;
  // Assignment lookup for the retained-write storage-origin domain.
  loom_low_allocation_write_assignment_map_t write_assignments;
} loom_low_allocation_search_identity_t;

static loom_low_allocation_search_identity_t
loom_low_allocation_search_identity_for_value(
    const loom_low_allocation_search_context_t* context,
    loom_value_id_t value_id) {
  loom_low_allocation_search_identity_t identity = {
      .value_ordinal = LOOM_VALUE_ORDINAL_INVALID,
      .storage_origin = LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID,
      .write_assignments =
          loom_low_allocation_write_assignment_map_from_value_map(
              context->assignment_map),
  };
  if (!loom_low_allocation_assignment_map_value_ordinal_for_value(
          context->assignment_map, value_id, &identity.value_ordinal)) {
    return identity;
  }
  const loom_low_allocation_write_interference_t* interference =
      context->unit_liveness->write_interference;
  if (interference != NULL) {
    identity.storage_origin =
        loom_low_allocation_write_interference_storage_origin_for_value_ordinal(
            interference, identity.value_ordinal);
  }
  return identity;
}

typedef struct loom_low_allocation_search_location_query_t {
  // Optional semantic and retained-write identities of the candidate.
  loom_low_allocation_search_identity_t identity;
  // Proven active conflicts in the bounded linear-location prefix.
  uint64_t active_conflicts[LOOM_LOW_ALLOCATION_ACTIVE_CONFLICT_WORD_COUNT];
  // Physical-domain candidate ranks retained for this scalar interval.
  loom_low_allocation_physical_domain_row_t physical_domain;
  // Common structural and instruction preference objective.
  loom_low_allocation_preference_query_t preferences;
  // Best attainable tier before extending the current physical frontier.
  uint32_t tier_limit;
  // First base outside a competing operand prefix, or zero in ordinary search.
  uint32_t preferred_minimum;
} loom_low_allocation_search_location_query_t;

static bool loom_low_allocation_search_has_active_conflict(
    const loom_low_allocation_search_location_query_t* query, uint32_t base) {
  return base < LOOM_LOW_ALLOCATION_ACTIVE_CONFLICT_LOCATION_COUNT &&
         (query->active_conflicts[base / 64u] &
          (UINT64_C(1) << (base % 64u))) != 0;
}

static loom_low_allocation_search_location_query_t
loom_low_allocation_search_location_query(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_query_t* prepared_query) {
  loom_low_allocation_search_location_query_t query = {
      .identity =
          {
              .value_ordinal = prepared_query->semantic_value_ordinal,
              .storage_origin = prepared_query->storage_origin,
              .write_assignments = prepared_query->write_assignments,
          },
      .physical_domain = prepared_query->physical_domain,
  };
  if (context->placement != NULL &&
      query.identity.value_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
    query.preferences = loom_low_allocation_preference_prepare(
        context->preferences, context->placement, context->assignment_map,
        context->target_constraints, query.identity.value_ordinal,
        LOOM_VALUE_ORDINAL_INVALID, context->preference_workspace);
  }
  if (!loom_target_residency_model_is_empty(context->residency.model)) {
    query.tier_limit = loom_target_residency_evaluate_tier(
        context->residency,
        context->target_constraints->max_assigned_location_end_by_reg_class,
        context->residency.model->direct_resources.resource_count);
  }
  return query;
}

static uint32_t loom_low_allocation_search_location_preference_penalty(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_location_query_t* query,
    const loom_low_allocation_assignment_t* candidate) {
  return loom_low_allocation_preference_penalty(
      context->descriptor_set, &query->preferences, candidate, NULL);
}

// Active checks may be discharged only by a complete conflict collection whose
// owners are all covered by the caller's planned storage releases. Projected
// hard-relation peers have their own candidates and still need active checks.
static bool loom_low_allocation_search_storage_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_identity_t* identity,
    const loom_low_allocation_assignment_t* candidate,
    bool check_active_assignments, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content);

static bool loom_low_allocation_search_hard_relation_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_low_placement_relation_t* relation,
    const loom_low_allocation_assignment_t* candidate, bool candidate_is_result,
    const loom_value_id_t* ignored_value_ids, uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy) {
  if (relation->kind != LOOM_LOW_PLACEMENT_RELATION_SAME_REGISTER_ORDINAL ||
      !iree_any_bit_set(relation->flags,
                        LOOM_LOW_PLACEMENT_RELATION_FLAG_HARD)) {
    return false;
  }
  loom_value_ordinal_t counterpart_ordinal =
      candidate_is_result ? relation->source_ordinal : relation->result_ordinal;
  if (context->placement->tied_storage_origins_by_value_ordinal != NULL) {
    counterpart_ordinal =
        context->placement
            ->tied_storage_origins_by_value_ordinal[counterpart_ordinal];
  }
  const loom_low_allocation_assignment_t* counterpart =
      loom_low_allocation_assignment_map_assignment_for_value_ordinal(
          context->assignment_map, counterpart_ordinal, NULL);
  if (counterpart == NULL) {
    const loom_low_allocation_resolved_fixed_value_t* fixed =
        loom_low_allocation_target_constraints_fixed_value_for_value_ordinal(
            context->target_constraints, counterpart_ordinal);
    counterpart = fixed ? &fixed->assignment : NULL;
  }
  if (counterpart != NULL &&
      counterpart->location_kind == LOOM_LOW_ALLOCATION_LOCATION_SPILL_SLOT) {
    // A provisional spill has no register ordinal. Materialization replaces
    // each use with a reload and rebuilds its placement relations before a
    // spill-free frame can be emitted.
    return false;
  }
  if (counterpart != NULL &&
      release_policy == LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE) {
    for (uint16_t i = 0; i < ignored_value_count; ++i) {
      if (counterpart->value_id == ignored_value_ids[i]) {
        return false;
      }
    }
  }
  if (counterpart == NULL) {
    const loom_liveness_interval_t* interval =
        loom_liveness_interval_for_value_ordinal(context->liveness,
                                                 counterpart_ordinal);
    uint16_t candidate_ordinal = 0;
    loom_low_find_physical_candidate_ordinal(
        context->descriptor_set, candidate->descriptor_reg_class_id,
        candidate->location_base, &candidate_ordinal);
    const uint16_t counterpart_class = interval->value_class.register_class_id;
    const uint32_t counterpart_location =
        loom_low_physical_candidate(context->descriptor_set, counterpart_class,
                                    candidate_ordinal)
            .location_base;
    const loom_low_allocation_assignment_t projected =
        loom_low_allocation_search_candidate_assignment(
            context, interval, counterpart_class,
            LOOM_LOW_ALLOCATION_LOCATION_PHYSICAL_REGISTER,
            counterpart_location, 1);
    const loom_low_allocation_search_identity_t projected_identity =
        loom_low_allocation_search_identity_for_value(context,
                                                      projected.value_id);
    // Selecting this ordinal commits every tuple member to its corresponding
    // register. Check the retained peer lifetime before making that choice;
    // waiting until the peer is visited can leave it with no legal location.
    return loom_low_allocation_search_storage_conflicts(
        context, &projected_identity, &projected,
        /*check_active_assignments=*/true, ignored_value_ids,
        ignored_value_count, ignored_storage_lease_value_ids,
        ignored_storage_lease_value_count, release_policy,
        /*shared_content=*/NULL);
  }
  const loom_low_allocation_assignment_t* result_assignment =
      candidate_is_result ? candidate : counterpart;
  const loom_low_allocation_assignment_t* source_assignment =
      candidate_is_result ? counterpart : candidate;
  return !loom_low_allocation_storage_placement_relation_satisfied(
      context->descriptor_set, relation, result_assignment, source_assignment);
}

static bool loom_low_allocation_search_hard_relations_conflict(
    loom_low_allocation_search_context_t* context,
    loom_value_ordinal_t value_ordinal,
    const loom_low_allocation_assignment_t* candidate,
    const loom_value_id_t* ignored_value_ids, uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy) {
  const loom_low_placement_table_t* placement = context->placement;
  if (placement == NULL || placement->hard_location_relation_count == 0 ||
      value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return false;
  }
  if (placement->tied_storage_origins_by_value_ordinal != NULL) {
    value_ordinal =
        placement->tied_storage_origins_by_value_ordinal[value_ordinal];
  }

  const loom_low_placement_relation_range_t result_range =
      loom_low_placement_relation_range_for_value_ordinal(placement,
                                                          value_ordinal);
  for (uint32_t i = 0; i < result_range.count; ++i) {
    const loom_low_placement_relation_t* relation =
        &placement->relations[result_range.start + i];
    if (loom_low_allocation_search_hard_relation_conflicts(
            context, relation, candidate, /*candidate_is_result=*/true,
            ignored_value_ids, ignored_value_count,
            ignored_storage_lease_value_ids, ignored_storage_lease_value_count,
            release_policy)) {
      return true;
    }
  }

  const loom_low_placement_relation_range_t source_range =
      loom_low_placement_relation_range_for_source_value_ordinal(placement,
                                                                 value_ordinal);
  for (uint32_t i = 0; i < source_range.count; ++i) {
    const uint32_t relation_index =
        placement->relation_indices_by_source_ordinal[source_range.start + i];
    const loom_low_placement_relation_t* relation =
        &placement->relations[relation_index];
    if (loom_low_allocation_search_hard_relation_conflicts(
            context, relation, candidate, /*candidate_is_result=*/false,
            ignored_value_ids, ignored_value_count,
            ignored_storage_lease_value_ids, ignored_storage_lease_value_count,
            release_policy)) {
      return true;
    }
  }
  return false;
}

static bool loom_low_allocation_search_storage_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_identity_t* identity,
    const loom_low_allocation_assignment_t* candidate,
    bool check_active_assignments, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content) {
  loom_low_allocation_write_interference_t* interference =
      context->unit_liveness->write_interference;
  loom_low_allocation_storage_origin_t retained_origin =
      LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID;
  if (interference != NULL &&
      identity->storage_origin != LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID) {
    retained_origin = loom_low_allocation_write_interference_conflicting_read(
        interference, &identity->write_assignments,
        context->unit_liveness->end_points, identity->storage_origin,
        candidate);
  }
  if (retained_origin != LOOM_LOW_ALLOCATION_STORAGE_ORIGIN_INVALID) {
    // Only the original-value prefix can identify an authored fixed value.
    // Its storage origins retain the corresponding liveness ordinals.
    if (retained_origin < context->liveness->value_count &&
        context->retained_fixed_value_index_plus_one == 0 &&
        context->target_constraints->fixed_value_count != 0) {
      context->retained_fixed_value_index_plus_one =
          context->target_constraints
              ->fixed_value_indices_by_ordinal[retained_origin];
    }
    return true;
  }
  if (check_active_assignments &&
      loom_low_allocation_active_set_conflicts(
          context->active_set, context->descriptor_set, context->unit_liveness,
          context->assignment_map->assignments,
          context->assignment_map->assignment_count, candidate,
          ignored_value_ids, ignored_value_count, shared_content)) {
    return true;
  }
  if (loom_low_allocation_target_constraints_fixed_storage_conflicts(
          context->target_constraints, context->unit_liveness, candidate,
          ignored_value_ids, ignored_value_count)) {
    return true;
  }
  if (loom_low_allocation_target_constraints_reserved_range_conflicts(
          context->target_constraints, candidate->descriptor_reg_class_id,
          candidate->location_kind, candidate->location_base,
          candidate->location_count)) {
    return true;
  }
  if (loom_low_allocation_storage_lease_state_find_conflict(
          context->storage_leases, context->descriptor_set, context->liveness,
          candidate, ignored_storage_lease_value_ids,
          ignored_storage_lease_value_count, release_policy)) {
    return true;
  }
  return false;
}

static bool loom_low_allocation_search_assignment_conflicts_with_identity(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_identity_t* identity,
    const loom_low_allocation_assignment_t* candidate,
    bool check_active_assignments, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content) {
  // Optional coalescing must respect replay before publishing a location.
  // A different legal location is not a replay of the retained allocation.
  if (context->retained_assignments_by_value_ordinal != NULL &&
      identity->value_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
    const loom_low_allocation_assignment_t* retained =
        context->retained_assignments_by_value_ordinal[identity->value_ordinal];
    if (retained == NULL || candidate->unit_count != retained->unit_count ||
        !loom_low_allocation_assignment_location_range_equal(candidate,
                                                             retained)) {
      return true;
    }
  }
  return loom_low_allocation_search_storage_conflicts(
             context, identity, candidate, check_active_assignments,
             ignored_value_ids, ignored_value_count,
             ignored_storage_lease_value_ids, ignored_storage_lease_value_count,
             release_policy, shared_content) ||
         loom_low_allocation_search_hard_relations_conflict(
             context, identity->value_ordinal, candidate, ignored_value_ids,
             ignored_value_count, ignored_storage_lease_value_ids,
             ignored_storage_lease_value_count, release_policy);
}

bool loom_low_allocation_search_assignment_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate,
    bool check_active_assignments, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content) {
  const loom_low_allocation_search_identity_t identity =
      loom_low_allocation_search_identity_for_value(context,
                                                    candidate->value_id);
  return loom_low_allocation_search_assignment_conflicts_with_identity(
      context, &identity, candidate, check_active_assignments,
      ignored_value_ids, ignored_value_count, ignored_storage_lease_value_ids,
      ignored_storage_lease_value_count, release_policy, shared_content);
}

bool loom_low_allocation_search_location_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval, uint16_t reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content) {
  const loom_low_allocation_assignment_t candidate =
      loom_low_allocation_search_candidate_assignment(
          context, interval, reg_class_id, location_kind, location_base,
          location_count);
  return loom_low_allocation_search_assignment_conflicts(
      context, &candidate, /*check_active_assignments=*/true, ignored_value_ids,
      ignored_value_count, ignored_storage_lease_value_ids,
      ignored_storage_lease_value_count, release_policy, shared_content);
}

typedef struct loom_low_allocation_search_location_choice_t {
  // Base location of the best legal candidate.
  uint32_t base;
  // Semantic candidate ordinal of the selected location.
  uint32_t candidate_ordinal;
  // Smallest legal semantic ordinal for explicit physical-view pressure-release
  // comparisons. Linear searches select the policy before packing placement.
  uint32_t first_candidate_ordinal;
  // Aggregate-preserving rank used between equal-penalty physical candidates.
  uint32_t packing_rank;
  // Soft placement penalty for base.
  uint32_t preference_penalty;
  // Attainable residency after placing this candidate.
  uint32_t residency_tier;
  // Retained physical-domain rank after placement preferences.
  uint32_t physical_domain_rank;
  // Whether the candidate consumes reserved narrower-domain capacity.
  bool physical_domain_reserved;
  // True when the choice fields are populated.
  bool found;
} loom_low_allocation_search_location_choice_t;

static bool loom_low_allocation_search_explicit_choice_is_better(
    bool candidate_reserved, uint32_t candidate_tier,
    uint32_t candidate_preference_penalty, uint32_t candidate_domain_rank,
    uint32_t candidate_packing_rank, uint32_t candidate_ordinal,
    const loom_low_allocation_search_location_choice_t* best) {
  if (!best->found) {
    return true;
  }
  if (candidate_reserved != best->physical_domain_reserved) {
    return !candidate_reserved;
  }
  if (candidate_tier != best->residency_tier) {
    return candidate_tier > best->residency_tier;
  }
  if (candidate_preference_penalty != best->preference_penalty) {
    return candidate_preference_penalty < best->preference_penalty;
  }
  if (candidate_domain_rank != best->physical_domain_rank) {
    return candidate_domain_rank < best->physical_domain_rank;
  }
  return candidate_packing_rank < best->packing_rank ||
         (candidate_packing_rank == best->packing_rank &&
          candidate_ordinal < best->candidate_ordinal);
}

uint32_t loom_low_allocation_search_linear_candidate_base(
    uint64_t candidate_index, uint32_t last_base, uint32_t required_alignment,
    uint32_t preferred_alignment) {
  if (required_alignment == preferred_alignment) {
    return (uint32_t)(candidate_index * required_alignment);
  }
  const uint64_t preferred_count =
      (uint64_t)last_base / preferred_alignment + 1;
  if (candidate_index < preferred_count) {
    return (uint32_t)(candidate_index * preferred_alignment);
  }
  const uint64_t remaining_index = candidate_index - preferred_count;
  const uint32_t remaining_per_group =
      preferred_alignment / required_alignment - 1;
  return (
      uint32_t)((remaining_index + 1 + remaining_index / remaining_per_group) *
                required_alignment);
}

uint32_t loom_low_allocation_search_assignment_residency_tier(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate) {
  if (loom_target_residency_model_is_empty(context->residency.model)) {
    return 0;
  }
  const uint16_t reg_class = candidate->descriptor_reg_class_id;
  const uint32_t* extents =
      context->target_constraints->max_assigned_location_end_by_reg_class;
  const uint32_t units =
      iree_max(extents[reg_class],
               loom_low_allocation_storage_assignment_pressure_extent(
                   context->descriptor_set, candidate));
  return loom_target_residency_evaluate_tier_with_direct_resource_override(
      context->residency, extents, reg_class, units);
}

loom_low_allocation_prefix_budget_t loom_low_allocation_search_prefix_budget(
    loom_target_residency_view_t residency, uint16_t reg_class_id,
    uint32_t max_units, const uint32_t* retained_extents,
    uint32_t memory_spill_units, uint32_t peak_live_units,
    uint32_t shifted_extent) {
  loom_low_allocation_prefix_budget_t budget = {
      .max_units = max_units, .minimum_tier = residency.required_tier};
  if (!retained_extents ||
      loom_target_residency_model_is_empty(residency.model)) {
    return budget;
  }

  // Even the retained extent may include fragmentation that later repair
  // would remove. Protect the tier at live demand wherever another launch
  // unit might fit. Within a single-unit range, a shift by the competing
  // demand bounds the increase over first fit.
  const uint32_t peak_tier =
      loom_target_residency_evaluate_tier_with_direct_resource_override(
          residency, retained_extents, reg_class_id, peak_live_units);
  const uint32_t pressure_units =
      loom_target_residency_view_proves_single_unit(residency, peak_tier)
          ? shifted_extent
          : peak_live_units;
  // Missing intervals can have disjoint lifetimes. Allow room for at most
  // the widest span backed by memory in this class.
  const uint32_t retained_units = iree_math_saturating_add_u32(
      retained_extents[reg_class_id], memory_spill_units);
  const uint32_t tier =
      loom_target_residency_evaluate_tier_with_direct_resource_override(
          residency, retained_extents, reg_class_id,
          iree_min(pressure_units, retained_units));
  budget.minimum_tier = iree_max(budget.minimum_tier, tier);

  // Direct and rounded shared resource curves are monotonic. Close the
  // trial's range at the last unit before either would lower its tier.
  uint32_t first = 0;
  uint32_t last = max_units;
  while (first < last) {
    const uint32_t middle = last - (last - first) / 2;
    if (loom_target_residency_evaluate_tier_with_direct_resource_override(
            residency, retained_extents, reg_class_id, middle) >=
        budget.minimum_tier) {
      first = middle;
    } else {
      last = middle - 1;
    }
  }
  budget.max_units = first;
  return budget;
}

bool loom_low_allocation_search_prefix_preserves_residency(
    loom_target_residency_view_t residency, uint16_t reg_class_id,
    loom_low_allocation_prefix_budget_t budget,
    const uint32_t* retained_extents, const uint32_t* candidate_extents) {
  if (loom_target_residency_model_is_empty(residency.model)) {
    return true;
  }
  const uint32_t candidate_tier = loom_target_residency_evaluate_tier(
      residency, candidate_extents,
      residency.model->direct_resources.resource_count);
  if (candidate_tier < budget.minimum_tier) {
    return false;
  }
  if (!retained_extents) {
    return true;
  }

  const uint32_t units =
      iree_max(retained_extents[reg_class_id], candidate_extents[reg_class_id]);
  return candidate_tier >=
         loom_target_residency_evaluate_tier_with_direct_resource_override(
             residency, retained_extents, reg_class_id, units);
}

// The committed register extents stay fixed while this search ranks locations.
// A placement inside the committed extent has exactly the query's tier,
// including any shared-resource limits derived from multiple register classes.
static uint32_t loom_low_allocation_search_candidate_tier(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_location_query_t* query,
    uint16_t reg_class_id, uint32_t pressure_extent) {
  if (query->tier_limit == 0) {
    return 0;
  }
  const uint32_t* extents =
      context->target_constraints->max_assigned_location_end_by_reg_class;
  if (pressure_extent <= extents[reg_class_id]) {
    return query->tier_limit;
  }
  return loom_target_residency_evaluate_tier_with_direct_resource_override(
      context->residency, extents, reg_class_id, pressure_extent);
}

// Evaluates one linear candidate selected in the caller's semantic order.
// Returns true when no later candidate can improve the selected choice.
static bool loom_low_allocation_search_consider_linear_location(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query, uint32_t base,
    loom_low_allocation_storage_release_policy_t release_policy,
    loom_low_allocation_search_location_choice_t* out_choice) {
  if (loom_low_allocation_search_has_active_conflict(query, base)) {
    return false;
  }
  loom_low_allocation_assignment_t candidate = *candidate_template;
  candidate.location_base = base;
  if (loom_low_allocation_search_assignment_conflicts_with_identity(
          context, &query->identity, &candidate,
          /*check_active_assignments=*/true,
          /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
          /*ignored_storage_lease_value_ids=*/NULL,
          /*ignored_storage_lease_value_count=*/0, release_policy,
          /*shared_content=*/NULL)) {
    return false;
  }
  const uint32_t preference_penalty =
      loom_low_allocation_search_location_preference_penalty(context, query,
                                                             &candidate);
  const uint32_t tier = loom_low_allocation_search_candidate_tier(
      context, query, candidate.descriptor_reg_class_id,
      iree_math_saturating_add_u32(base, candidate.location_count));
  if (out_choice->found &&
      (tier < out_choice->residency_tier ||
       (tier == out_choice->residency_tier &&
        preference_penalty >= out_choice->preference_penalty))) {
    return false;
  }
  *out_choice = (loom_low_allocation_search_location_choice_t){
      .base = base,
      .candidate_ordinal = base,
      .preference_penalty = preference_penalty,
      .residency_tier = tier,
      .found = true,
  };
  return preference_penalty == 0 && tier == query->tier_limit;
}

static bool loom_low_allocation_search_has_ordered_availability(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate,
    loom_low_allocation_storage_release_policy_t release_policy) {
  return loom_low_allocation_active_unit_index_can_order_candidate(
             &context->active_set->units, candidate) ||
         (context->fixed_availability != NULL &&
          loom_low_allocation_fixed_availability_can_order_candidate(
              context->fixed_availability, candidate)) ||
         loom_low_allocation_target_constraints_can_order_reserved_candidate(
             context->target_constraints, candidate) ||
         loom_low_allocation_storage_lease_state_can_order_candidate(
             context->storage_leases, context->descriptor_set, candidate,
             release_policy);
}

static bool loom_low_allocation_search_active_location_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template, uint32_t base) {
  loom_low_allocation_assignment_t candidate = *candidate_template;
  candidate.location_base = base;
  return loom_low_allocation_active_set_conflicts(
      context->active_set, context->descriptor_set, context->unit_liveness,
      context->assignment_map->assignments,
      context->assignment_map->assignment_count, &candidate,
      /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
      /*shared_content=*/NULL);
}

// Finds the next location not rejected by retained ordered conflict sources.
// Repeating monotone gap queries preserves the authored candidate order while
// jumping whole active, future-fixed, and permanently reserved runs. When
// active liveness cannot be indexed as definite continuous occupancy, reject
// its conflicts before consulting the remaining availability indexes.
static bool loom_low_allocation_search_find_ordered_unoccupied_location(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate,
    const loom_low_allocation_search_location_query_t* query,
    uint32_t minimum_base, uint32_t maximum_base,
    loom_low_allocation_location_search_direction_t direction,
    loom_low_allocation_storage_release_policy_t release_policy,
    uint32_t* out_base) {
  if (minimum_base > maximum_base) {
    return false;
  }
  const bool can_skip_active =
      loom_low_allocation_active_unit_index_can_order_candidate(
          &context->active_set->units, candidate);
  const bool can_skip_fixed =
      context->fixed_availability != NULL &&
      loom_low_allocation_fixed_availability_can_order_candidate(
          context->fixed_availability, candidate);
  const bool can_skip_reserved =
      loom_low_allocation_target_constraints_can_order_reserved_candidate(
          context->target_constraints, candidate);
  const bool can_skip_leases =
      loom_low_allocation_storage_lease_state_can_order_candidate(
          context->storage_leases, context->descriptor_set, candidate,
          release_policy);
  IREE_ASSERT(can_skip_active || can_skip_fixed || can_skip_reserved ||
              can_skip_leases);
  if (direction == LOOM_LOW_ALLOCATION_LOCATION_SEARCH_ASCENDING) {
    uint32_t cursor = minimum_base;
    while (cursor <= maximum_base) {
      if (loom_low_allocation_search_has_active_conflict(query, cursor)) {
        if (cursor == maximum_base) {
          return false;
        }
        ++cursor;
        continue;
      }
      const uint32_t initial_cursor = cursor;
      if (!can_skip_active &&
          loom_low_allocation_search_active_location_conflicts(
              context, candidate, cursor)) {
        if (cursor == maximum_base) {
          return false;
        }
        ++cursor;
        continue;
      }
      if (can_skip_active &&
          !loom_low_allocation_active_unit_index_find_unoccupied_location(
              &context->active_set->units, candidate, cursor, maximum_base,
              direction, &cursor)) {
        return false;
      }
      if (can_skip_fixed &&
          !loom_low_allocation_fixed_availability_find_next_location(
              context->fixed_availability, candidate, cursor, maximum_base,
              &cursor)) {
        return false;
      }
      if (can_skip_reserved &&
          !loom_low_allocation_target_constraints_find_next_unreserved_location(
              context->target_constraints, candidate, cursor, maximum_base,
              &cursor)) {
        return false;
      }
      if (can_skip_leases &&
          !loom_low_allocation_storage_lease_state_find_next_available_location(
              context->storage_leases, context->descriptor_set, candidate,
              release_policy, cursor, maximum_base, &cursor)) {
        return false;
      }
      if (cursor == initial_cursor) {
        *out_base = cursor;
        return true;
      }
    }
    return false;
  }

  uint32_t cursor = maximum_base;
  while (true) {
    if (loom_low_allocation_search_has_active_conflict(query, cursor)) {
      if (cursor == minimum_base) {
        return false;
      }
      --cursor;
      continue;
    }
    const uint32_t initial_cursor = cursor;
    if (!can_skip_active &&
        loom_low_allocation_search_active_location_conflicts(context, candidate,
                                                             cursor)) {
      if (cursor == minimum_base) {
        return false;
      }
      --cursor;
      continue;
    }
    if (can_skip_active &&
        !loom_low_allocation_active_unit_index_find_unoccupied_location(
            &context->active_set->units, candidate, minimum_base, cursor,
            direction, &cursor)) {
      return false;
    }
    if (can_skip_fixed &&
        !loom_low_allocation_fixed_availability_find_previous_location(
            context->fixed_availability, candidate, minimum_base, cursor,
            &cursor)) {
      return false;
    }
    if (can_skip_reserved &&
        !loom_low_allocation_target_constraints_find_previous_unreserved_location(
            context->target_constraints, candidate, minimum_base, cursor,
            &cursor)) {
      return false;
    }
    if (can_skip_leases &&
        !loom_low_allocation_storage_lease_state_find_previous_available_location(
            context->storage_leases, context->descriptor_set, candidate,
            release_policy, minimum_base, cursor, &cursor)) {
      return false;
    }
    if (cursor == initial_cursor) {
      *out_base = cursor;
      return true;
    }
  }
}

// Keep the ordinary search outlined so adding cold repair policies cannot
// perturb register allocation in the successful first-fit path.
IREE_ATTRIBUTE_NOINLINE static void
loom_low_allocation_search_find_location_for_release_policy(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query,
    uint32_t minimum_base, uint32_t last_base, uint32_t alignment,
    uint32_t scalar_packing_frontier,
    loom_low_allocation_storage_release_policy_t release_policy,
    loom_low_allocation_search_location_choice_t* out_choice) {
  *out_choice = (loom_low_allocation_search_location_choice_t){0};
  const uint64_t candidate_count = (uint64_t)last_base / alignment + 1;
  const uint64_t packing_count =
      ((uint64_t)scalar_packing_frontier + alignment - 1) / alignment;
  const uint32_t preferred_alignment = iree_max(
      alignment,
      loom_low_reg_class_preferred_unit_alignment(
          &context->descriptor_set
               ->reg_classes[candidate_template->descriptor_reg_class_id],
          candidate_template->unit_count));

  // Continuous scalars can skip dense runs retained by the owning conflict
  // sources. Every returned base still passes the complete conflict and
  // preference query below; only locations provably illegal under the same
  // predicate are omitted.
  const bool can_skip_ordered_locations =
      alignment == 1 && preferred_alignment == 1 &&
      packing_count <= candidate_count &&
      loom_low_allocation_search_has_ordered_availability(
          context, candidate_template, release_policy);
  if (can_skip_ordered_locations) {
    if (packing_count != 0 && minimum_base < packing_count) {
      uint32_t maximum_base = iree_min(last_base, (uint32_t)packing_count - 1u);
      while (minimum_base <= maximum_base) {
        uint32_t base = 0;
        if (!loom_low_allocation_search_find_ordered_unoccupied_location(
                context, candidate_template, query, minimum_base, maximum_base,
                LOOM_LOW_ALLOCATION_LOCATION_SEARCH_DESCENDING, release_policy,
                &base)) {
          break;
        }
        if (loom_low_allocation_search_consider_linear_location(
                context, candidate_template, query, base, release_policy,
                out_choice)) {
          return;
        }
        if (base == 0) {
          break;
        }
        maximum_base = base - 1u;
      }
    }

    uint32_t next_base = iree_max(minimum_base, (uint32_t)packing_count);
    while (next_base <= last_base) {
      uint32_t base = 0;
      if (!loom_low_allocation_search_find_ordered_unoccupied_location(
              context, candidate_template, query, next_base, last_base,
              LOOM_LOW_ALLOCATION_LOCATION_SEARCH_ASCENDING, release_policy,
              &base)) {
        break;
      }
      if (loom_low_allocation_search_consider_linear_location(
              context, candidate_template, query, base, release_policy,
              out_choice)) {
        return;
      }
      if (base == UINT32_MAX) {
        break;
      }
      next_base = base + 1u;
    }
    return;
  }

  // Scalars pack from high to low below their frontier, then low to high above
  // it. Tuples visit preferred-aligned bases before the remaining legal bases.
  // This breaks ties between equal penalties, so the first legal zero-penalty
  // candidate is final and later equal penalties cannot improve it.
  for (uint64_t i = 0; i < candidate_count; ++i) {
    const uint64_t ordinal = i < packing_count ? packing_count - i - 1 : i;
    const uint32_t base = loom_low_allocation_search_linear_candidate_base(
        ordinal, last_base, alignment, preferred_alignment);
    if (base < minimum_base) {
      continue;
    }
    if (loom_low_allocation_search_consider_linear_location(
            context, candidate_template, query, base, release_policy,
            out_choice)) {
      return;
    }
  }
}

// Fragmentation repair is an independent aggregate coloring, not another pass
// through the aligned-first order that already failed. Scalar repair retains
// the ordinary frontier-aware search above.
IREE_ATTRIBUTE_NOINLINE IREE_ATTRIBUTE_COLD static void
loom_low_allocation_search_find_dense_aggregate_location(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query,
    uint32_t minimum_base, uint32_t last_base, uint32_t alignment,
    loom_low_allocation_storage_release_policy_t release_policy,
    loom_low_allocation_search_location_choice_t* out_choice) {
  *out_choice = (loom_low_allocation_search_location_choice_t){0};
  const uint64_t candidate_count = (uint64_t)last_base / alignment + 1;
  for (uint64_t i = 0; i < candidate_count; ++i) {
    const uint32_t base = (uint32_t)(i * alignment);
    if (base < minimum_base) {
      continue;
    }
    if (loom_low_allocation_search_consider_linear_location(
            context, candidate_template, query, base, release_policy,
            out_choice)) {
      return;
    }
  }
}

// Keep repair dispatch out of its callers and the ordinary search above.
IREE_ATTRIBUTE_NOINLINE static void
loom_low_allocation_search_find_linear_location_for_release_policy(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query,
    uint32_t minimum_base, uint32_t last_base, uint32_t alignment,
    uint32_t scalar_packing_frontier,
    loom_low_allocation_storage_release_policy_t release_policy,
    loom_low_allocation_search_location_choice_t* out_choice) {
  if (IREE_UNLIKELY(candidate_template->unit_count > 1 &&
                    loom_low_allocation_scalar_packing_frontier(
                        &context->scalar_packing,
                        candidate_template->descriptor_reg_class_id))) {
    loom_low_allocation_search_find_dense_aggregate_location(
        context, candidate_template, query, minimum_base, last_base, alignment,
        release_policy, out_choice);
    return;
  }
  // Visit the two disjoint ranges in preference order. Both use the same
  // availability indexes, residency ranking, alignment, and conflict checks.
  const uint32_t preferred_minimum = query->preferred_minimum;
  const bool leave_prefix =
      minimum_base < preferred_minimum && preferred_minimum <= last_base;
  uint32_t first_base = leave_prefix ? preferred_minimum : minimum_base;
  loom_low_allocation_search_find_location_for_release_policy(
      context, candidate_template, query, first_base, last_base, alignment,
      leave_prefix ? 0 : scalar_packing_frontier, release_policy, out_choice);
  if (IREE_UNLIKELY(leave_prefix && !out_choice->found)) {
    first_base = minimum_base;
    last_base = preferred_minimum - 1;
    loom_low_allocation_search_find_location_for_release_policy(
        context, candidate_template, query, first_base, last_base, alignment,
        scalar_packing_frontier, release_policy, out_choice);
  }
  // Either packing direction can reverse a downstream pair. Break ties
  // within the selected range without reserving storage or releasing a lease.
  if (!out_choice->found || candidate_template->unit_count != 1 ||
      alignment != 1 ||
      release_policy != LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN ||
      !context->concat_affinity ||
      query->identity.value_ordinal == LOOM_VALUE_ORDINAL_INVALID) {
    return;
  }
  const uint32_t neighbor = out_choice->base ^ 1u;
  if (neighbor < first_base || neighbor > last_base ||
      !loom_low_allocation_concat_affinity_prefers_pair_word(
          context->concat_affinity, query->identity.value_ordinal, neighbor)) {
    return;
  }
  loom_low_allocation_search_location_choice_t other = {0};
  loom_low_allocation_search_consider_linear_location(
      context, candidate_template, query, neighbor, release_policy, &other);
  if (other.found && other.residency_tier == out_choice->residency_tier &&
      other.preference_penalty == out_choice->preference_penalty) {
    *out_choice = other;
  }
}

// A pending result from a predecessor may stall only the edge that skipped
// its consumer. Look for a release-free assignment within the registers the
// target already reserves, including unused units of the last granule.
IREE_ATTRIBUTE_NOINLINE static bool
loom_low_allocation_search_find_open_result_alternative(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate,
    const loom_low_allocation_search_location_query_t* query,
    uint64_t next_base, uint32_t last_base, uint32_t alignment,
    uint32_t scalar_packing_frontier,
    loom_low_allocation_search_location_choice_t* out_choice) {
  const uint16_t reg_class_id = candidate->descriptor_reg_class_id;
  uint64_t extent = context->target_constraints
                        ->max_assigned_location_end_by_reg_class[reg_class_id];
  const loom_target_residency_model_t* model = context->residency.model;
  if (model && model->direct_resources.reservation_granules) {
    extent = loom_target_residency_round_resource_units(
        extent, model->direct_resources.reservation_granules[reg_class_id]);
  }
  if (next_base > last_base || next_base + candidate->unit_count > extent) {
    return false;
  }
  const uint32_t last_open_base =
      (uint32_t)iree_min(last_base, extent - candidate->unit_count);
  loom_low_allocation_search_find_linear_location_for_release_policy(
      context, candidate, query, (uint32_t)next_base, last_open_base, alignment,
      iree_min(scalar_packing_frontier, last_open_base + 1u),
      LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN, out_choice);
  return out_choice->found;
}

// The lowest pressure-legal base identifies both the infeasible prefix and
// the lease a pressure release would cost. Search in packing order after
// choosing whether that release is worthwhile.
static loom_low_allocation_storage_release_policy_t
loom_low_allocation_search_find_linear_pressure_choice(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query,
    uint32_t last_base, uint32_t alignment, uint32_t scalar_packing_frontier,
    loom_low_allocation_search_location_choice_t* out_choice) {
  *out_choice = (loom_low_allocation_search_location_choice_t){0};
  const bool use_ordered_availability =
      alignment == 1 && loom_low_allocation_search_has_ordered_availability(
                            context, candidate_template,
                            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE);
  uint64_t next_base = 0;
  while (next_base <= last_base) {
    uint32_t base = (uint32_t)next_base;
    if (use_ordered_availability &&
        !loom_low_allocation_search_find_ordered_unoccupied_location(
            context, candidate_template, query, base, last_base,
            LOOM_LOW_ALLOCATION_LOCATION_SEARCH_ASCENDING,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE, &base)) {
      break;
    }
    next_base = (uint64_t)base + alignment;
    if (loom_low_allocation_search_has_active_conflict(query, base)) {
      continue;
    }
    loom_low_allocation_assignment_t candidate = *candidate_template;
    candidate.location_base = base;
    if (loom_low_allocation_search_assignment_conflicts_with_identity(
            context, &query->identity, &candidate,
            /*check_active_assignments=*/true,
            /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE,
            /*shared_content=*/NULL)) {
      continue;
    }
    const loom_low_storage_lease_record_t* conflict =
        loom_low_allocation_storage_lease_state_find_conflict(
            context->storage_leases, context->descriptor_set, context->liveness,
            &candidate, /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
            LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN);
    if (IREE_UNLIKELY(
            conflict && context->liveness->block_count > 1 &&
            conflict->kind == LOOM_LOW_STORAGE_LEASE_RESULT_WRITE &&
            candidate.start_point >=
                context->liveness->blocks[conflict->block_index].end_point) &&
        loom_low_allocation_search_find_open_result_alternative(
            context, candidate_template, query, next_base, last_base, alignment,
            scalar_packing_frontier, out_choice)) {
      return LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN;
    }
    const loom_low_allocation_storage_release_policy_t policy =
        conflict ? LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE
                 : LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN;
    loom_low_allocation_search_find_linear_location_for_release_policy(
        context, candidate_template, query, (uint32_t)base, last_base,
        alignment, scalar_packing_frontier, policy, out_choice);
    return policy;
  }
  return LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN;
}

// Returns the exclusive upper frontier where scalar values should pack from
// high to low. Semantic pressure can count overlapping aliases separately, so
// exceeding the capacity does not prove that physical storage cannot fit.
static uint32_t loom_low_allocation_search_scalar_packing_frontier(
    const loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval,
    const loom_low_allocation_class_capacity_t* capacity) {
  if (interval->unit_count != 1 || !capacity->is_bounded ||
      context->scalar_packing.overlapping_intervals.bit_count == 0) {
    return 0;
  }
  const iree_host_size_t interval_index =
      interval - context->liveness->intervals;
  if (!iree_bitmap_test(context->scalar_packing.overlapping_intervals,
                        interval_index)) {
    return 0;
  }
  const uint32_t frontier = loom_low_allocation_scalar_packing_frontier(
      &context->scalar_packing, capacity->descriptor_reg_class_id);
  return iree_min(frontier, capacity->max_units);
}

static void
loom_low_allocation_search_find_explicit_physical_register_for_release_policy(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query,
    uint16_t maximum_pressure_extent, uint32_t alignment,
    loom_low_allocation_storage_release_policy_t release_policy,
    loom_low_allocation_search_location_choice_t* out_choice) {
  *out_choice = (loom_low_allocation_search_location_choice_t){0};
  const loom_low_descriptor_set_t* descriptor_set = context->descriptor_set;
  const uint16_t reg_class_id = candidate_template->descriptor_reg_class_id;
  const loom_low_reg_class_t* reg_class =
      &descriptor_set->reg_classes[reg_class_id];
  const uint32_t unit_count = candidate_template->location_count;
  const bool uses_candidate_ordinals =
      loom_low_reg_class_uses_contiguous_physical_register_candidates(
          reg_class);
  const uint32_t candidate_count =
      loom_low_allocation_storage_explicit_location_candidate_count(
          descriptor_set, reg_class_id, unit_count);
  const bool needs_first_candidate =
      loom_low_allocation_search_has_pressure_release_records(context);
  for (uint32_t i = 0; i < candidate_count; ++i) {
    uint32_t location_base = 0;
    uint32_t candidate_ordinal = 0;
    uint32_t packing_rank = 0;
    uint32_t pressure_extent = 0;
    if (!loom_low_allocation_storage_explicit_location_candidate(
            descriptor_set, reg_class_id, unit_count, i, &location_base,
            &candidate_ordinal, &pressure_extent, &packing_rank) ||
        pressure_extent > maximum_pressure_extent ||
        (uses_candidate_ordinals && location_base % alignment != 0)) {
      continue;
    }
    const uint32_t domain_penalty =
        loom_low_allocation_physical_domain_row_candidate_rank(
            query->physical_domain, (uint16_t)candidate_ordinal);
    const bool domain_reserved =
        loom_low_allocation_physical_domain_row_candidate_is_reserved(
            query->physical_domain, (uint16_t)candidate_ordinal);
    // Reserved narrower-domain capacity cannot improve on an already legal
    // non-reserved choice. Pressure release still needs every legal ordinal.
    if (!needs_first_candidate && out_choice->found &&
        !out_choice->physical_domain_reserved && domain_reserved) {
      continue;
    }
    loom_low_allocation_assignment_t candidate = *candidate_template;
    candidate.location_base = location_base;
    if (loom_low_allocation_search_assignment_conflicts_with_identity(
            context, &query->identity, &candidate,
            /*check_active_assignments=*/true,
            /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0, release_policy,
            /*shared_content=*/NULL)) {
      continue;
    }
    const uint32_t preference_penalty =
        loom_low_allocation_search_location_preference_penalty(context, query,
                                                               &candidate);
    const uint32_t tier = loom_low_allocation_search_candidate_tier(
        context, query, reg_class_id, pressure_extent);
    const uint32_t first_candidate_ordinal =
        out_choice->found
            ? iree_min(out_choice->first_candidate_ordinal, candidate_ordinal)
            : candidate_ordinal;
    if (loom_low_allocation_search_explicit_choice_is_better(
            domain_reserved, tier, preference_penalty, domain_penalty,
            packing_rank, candidate_ordinal, out_choice)) {
      *out_choice = (loom_low_allocation_search_location_choice_t){
          .base = location_base,
          .candidate_ordinal = candidate_ordinal,
          .first_candidate_ordinal = first_candidate_ordinal,
          .packing_rank = packing_rank,
          .preference_penalty = preference_penalty,
          .residency_tier = tier,
          .physical_domain_rank = domain_penalty,
          .physical_domain_reserved = domain_reserved,
          .found = true,
      };
    } else {
      out_choice->first_candidate_ordinal = first_candidate_ordinal;
    }
    // Scalars are visited in packing order, so the first unconstrained,
    // zero-penalty choice is final unless pressure-release comparison also
    // needs the minimum semantic ordinal. Views retain physical-ID order for
    // indexed lookup.
    if (unit_count == 1 && !domain_reserved && preference_penalty == 0 &&
        tier == query->tier_limit && domain_penalty == 0 &&
        !needs_first_candidate) {
      return;
    }
  }
}

static void loom_low_allocation_search_find_for_release_policy(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate_template,
    const loom_low_allocation_search_location_query_t* query,
    bool uses_explicit_physical_registers, uint16_t explicit_candidate_count,
    uint32_t last_base, uint32_t alignment, uint32_t scalar_packing_frontier,
    loom_low_allocation_storage_release_policy_t release_policy,
    loom_low_allocation_search_location_choice_t* out_choice) {
  if (uses_explicit_physical_registers) {
    loom_low_allocation_search_find_explicit_physical_register_for_release_policy(
        context, candidate_template, query, explicit_candidate_count, alignment,
        release_policy, out_choice);
  } else {
    loom_low_allocation_search_find_linear_location_for_release_policy(
        context, candidate_template, query, /*minimum_base=*/0, last_base,
        alignment, scalar_packing_frontier, release_policy, out_choice);
  }
}

bool loom_low_allocation_search_find_physical_location(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_query_t* prepared_query,
    loom_low_allocation_class_capacity_t capacity, uint32_t* out_base) {
  context->retained_fixed_value_index_plus_one = 0;
  const loom_low_reg_class_t* reg_class =
      &context->descriptor_set->reg_classes[capacity.descriptor_reg_class_id];
  const bool uses_explicit_physical_registers =
      loom_low_reg_class_uses_explicit_physical_registers(reg_class);
  if (!uses_explicit_physical_registers && capacity.is_bounded &&
      prepared_query->candidate.unit_count > capacity.max_units) {
    return false;
  }

  const uint32_t alignment = prepared_query->alignment;
  IREE_ASSERT_NE(alignment, 0u);
  IREE_ASSERT_EQ(prepared_query->candidate.descriptor_reg_class_id,
                 capacity.descriptor_reg_class_id);
  IREE_ASSERT_EQ(prepared_query->candidate.location_kind,
                 capacity.location_kind);
  IREE_ASSERT_EQ(prepared_query->candidate.location_count,
                 prepared_query->candidate.unit_count);
  loom_low_allocation_assignment_t candidate_template =
      prepared_query->candidate;
  candidate_template.location_base = 0;
  loom_low_allocation_search_location_query_t location_query =
      loom_low_allocation_search_location_query(context, prepared_query);
  if (context->retained_assignments_by_value_ordinal != NULL &&
      location_query.identity.value_ordinal != LOOM_VALUE_ORDINAL_INVALID) {
    const loom_low_allocation_assignment_t* retained =
        context->retained_assignments_by_value_ordinal[location_query.identity
                                                           .value_ordinal];
    loom_low_allocation_assignment_t retained_candidate = candidate_template;
    if (retained != NULL) {
      retained_candidate.location_base = retained->location_base;
    }
    if (retained == NULL ||
        retained->descriptor_reg_class_id != capacity.descriptor_reg_class_id ||
        retained->unit_count != prepared_query->candidate.unit_count ||
        retained->location_kind != capacity.location_kind ||
        retained->location_count != prepared_query->candidate.unit_count ||
        !loom_low_allocation_target_constraints_location_range_fits_capacity(
            context->descriptor_set, &capacity, retained->location_kind,
            retained->location_base, retained->location_count) ||
        (!uses_explicit_physical_registers &&
         retained->location_base % alignment != 0) ||
        loom_low_allocation_search_assignment_conflicts_with_identity(
            context, &location_query.identity, &retained_candidate,
            /*check_active_assignments=*/true,
            /*ignored_value_ids=*/NULL, /*ignored_value_count=*/0,
            /*ignored_storage_lease_value_ids=*/NULL,
            /*ignored_storage_lease_value_count=*/0,
            prepared_query->allow_storage_lease_release
                ? LOOM_LOW_ALLOCATION_STORAGE_RELEASE_ALLOWED
                : LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN,
            /*shared_content=*/NULL)) {
      return false;
    }
    *out_base = retained->location_base;
    return true;
  }
  uint32_t last_base = 0;
  if (!uses_explicit_physical_registers && capacity.is_bounded) {
    last_base = capacity.max_units - prepared_query->candidate.unit_count;
  } else if (!uses_explicit_physical_registers) {
    const uint32_t search_limit =
        loom_low_allocation_target_constraints_assigned_location_search_limit(
            context->target_constraints, capacity.descriptor_reg_class_id,
            capacity.location_kind);
    if (!loom_low_allocation_search_align_up_u32(search_limit, alignment,
                                                 &last_base)) {
      return false;
    }
  }

  location_query.preferred_minimum =
      loom_low_allocation_search_preferred_minimum(context, &capacity);
  // A word of known conflicts avoids repeated hash probes while preserving
  // every constraint check for the remaining candidates. Bound projection
  // work independently of function size; large active sets keep indexed probes.
  if (!uses_explicit_physical_registers &&
      prepared_query->candidate.unit_count == 1 &&
      context->active_set->count <= 64) {
    location_query.active_conflicts[0] =
        loom_low_allocation_active_set_conflicting_locations(
            context->active_set, context->descriptor_set,
            context->unit_liveness, context->assignment_map->assignments,
            context->assignment_map->assignment_count, &candidate_template);
  }
  loom_low_allocation_active_unit_index_project_conflicts(
      &context->active_set->units, &candidate_template,
      location_query.active_conflicts);
  const uint32_t scalar_packing_frontier =
      prepared_query->scalar_packing_frontier;
  loom_low_allocation_search_location_choice_t release_free = {0};
  const uint16_t explicit_candidate_count =
      uses_explicit_physical_registers
          ? (uint16_t)iree_min(
                (uint32_t)reg_class->allocatable_count,
                capacity.is_bounded ? capacity.max_units : UINT32_MAX)
          : 0;
  const bool has_pressure_release_records =
      prepared_query->allow_storage_lease_release &&
      loom_low_allocation_search_has_pressure_release_records(context);
  const bool pressure_release_may_affect_candidate =
      has_pressure_release_records &&
      (uses_explicit_physical_registers ||
       loom_low_allocation_search_pressure_release_may_affect_candidate(
           context, &candidate_template));
  if (!uses_explicit_physical_registers &&
      pressure_release_may_affect_candidate) {
    const loom_low_allocation_storage_release_policy_t policy =
        loom_low_allocation_search_find_linear_pressure_choice(
            context, &candidate_template, &location_query, last_base, alignment,
            scalar_packing_frontier, &release_free);
    if (policy == LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE) {
      *out_base = release_free.base;
      return true;
    }
  } else {
    loom_low_allocation_search_find_for_release_policy(
        context, &candidate_template, &location_query,
        uses_explicit_physical_registers, explicit_candidate_count, last_base,
        alignment, scalar_packing_frontier,
        LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FORBIDDEN, &release_free);
  }
  loom_low_allocation_search_location_choice_t pressure_release = {0};
  if (uses_explicit_physical_registers &&
      pressure_release_may_affect_candidate &&
      (!release_free.found || release_free.first_candidate_ordinal != 0)) {
    loom_low_allocation_search_find_for_release_policy(
        context, &candidate_template, &location_query,
        uses_explicit_physical_registers, explicit_candidate_count, last_base,
        alignment, scalar_packing_frontier,
        LOOM_LOW_ALLOCATION_STORAGE_RELEASE_FOR_PRESSURE, &pressure_release);
  }
  if (pressure_release.found &&
      (!release_free.found || pressure_release.first_candidate_ordinal <
                                  release_free.first_candidate_ordinal)) {
    *out_base = pressure_release.base;
    return true;
  }
  const bool has_storage_release_records =
      prepared_query->allow_storage_lease_release &&
      loom_low_allocation_search_has_storage_release_records(context);
  if (has_storage_release_records &&
      (!release_free.found ||
       release_free.residency_tier < location_query.tier_limit)) {
    loom_low_allocation_search_location_choice_t release_allowed = {0};
    loom_low_allocation_search_find_for_release_policy(
        context, &candidate_template, &location_query,
        uses_explicit_physical_registers, explicit_candidate_count, last_base,
        alignment, scalar_packing_frontier,
        LOOM_LOW_ALLOCATION_STORAGE_RELEASE_ALLOWED, &release_allowed);
    if (release_allowed.found &&
        (!release_free.found ||
         (release_allowed.candidate_ordinal < release_free.candidate_ordinal &&
          release_allowed.residency_tier > release_free.residency_tier))) {
      *out_base = release_allowed.base;
      return true;
    }
  }
  if (!release_free.found) {
    return false;
  }
  *out_base = release_free.base;
  return true;
}

bool loom_low_allocation_search_find_free_location(
    loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval,
    loom_low_allocation_class_capacity_t capacity, uint32_t* out_base) {
  const loom_low_allocation_assignment_t candidate =
      loom_low_allocation_search_candidate_assignment(
          context, interval, capacity.descriptor_reg_class_id,
          capacity.location_kind, /*location_base=*/0, interval->unit_count);
  const loom_low_allocation_search_identity_t identity =
      loom_low_allocation_search_identity_for_value(context,
                                                    interval->value_id);
  const bool uses_explicit_physical_registers =
      loom_low_reg_class_uses_explicit_physical_registers(
          &context->descriptor_set
               ->reg_classes[capacity.descriptor_reg_class_id]);
  const loom_low_allocation_search_query_t query = {
      .candidate = candidate,
      .semantic_value_ordinal = identity.value_ordinal,
      .storage_origin = identity.storage_origin,
      .write_assignments = identity.write_assignments,
      .alignment = loom_low_allocation_live_range_interval_alignment(
          context->descriptor_set, context->liveness,
          context->placement->operand_constraints_by_interval, interval),
      .scalar_packing_frontier =
          loom_low_allocation_search_scalar_packing_frontier(context, interval,
                                                             &capacity),
      .physical_domain =
          uses_explicit_physical_registers && interval->unit_count == 1
              ? loom_low_allocation_physical_domains_for_interval(
                    context->physical_domains, context->liveness, interval)
              : (loom_low_allocation_physical_domain_row_t){0},
      .allow_storage_lease_release = true,
  };
  return loom_low_allocation_search_find_physical_location(context, &query,
                                                           capacity, out_base);
}
