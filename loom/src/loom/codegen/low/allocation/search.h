// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Concrete physical location search and conflict policy.

#ifndef LOOM_CODEGEN_LOW_ALLOCATION_SEARCH_H_
#define LOOM_CODEGEN_LOW_ALLOCATION_SEARCH_H_

#include "iree/base/api.h"
#include "iree/base/bitmap.h"
#include "iree/base/internal/arena.h"
#include "loom/analysis/liveness.h"
#include "loom/codegen/low/allocation/active_set.h"
#include "loom/codegen/low/allocation/assignment.h"
#include "loom/codegen/low/allocation/assignment_map.h"
#include "loom/codegen/low/allocation/concat_affinity.h"
#include "loom/codegen/low/allocation/content_identity.h"
#include "loom/codegen/low/allocation/physical_domains.h"
#include "loom/codegen/low/allocation/preference.h"
#include "loom/codegen/low/allocation/scalar_packing.h"
#include "loom/codegen/low/allocation/spill_plan.h"
#include "loom/codegen/low/allocation/storage.h"
#include "loom/codegen/low/allocation/storage_lease.h"
#include "loom/codegen/low/allocation/target_constraints.h"
#include "loom/codegen/low/allocation/unit_liveness.h"
#include "loom/codegen/low/allocation/write_interference.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/codegen/low/placement.h"
#include "loom/ir/ir.h"
#include "loom/target/residency.h"

#ifdef __cplusplus
extern "C" {
#endif

// Borrowed allocator facts used when probing physical storage.
typedef struct loom_low_allocation_search_context_t {
  // Module with the allocated function's local value domain acquired.
  const loom_module_t* module;
  // Descriptor set selected for the low function.
  const loom_low_descriptor_set_t* descriptor_set;
  // Liveness facts for the allocated low function body.
  const loom_liveness_analysis_t* liveness;
  // Per-allocation-unit liveness facts for |liveness|.
  const loom_low_allocation_unit_liveness_t* unit_liveness;
  // Target storage budgets, fixed values, and reserved ranges.
  loom_low_allocation_target_constraints_t* target_constraints;
  // Current assignment lookup table.
  const loom_low_allocation_assignment_map_t* assignment_map;
  // Exact locations required by a replay, indexed by current value ordinal.
  // Null leaves location selection unconstrained by a previous allocation.
  const loom_low_allocation_assignment_t* const*
      retained_assignments_by_value_ordinal;
  // Function-local structural and concrete-location placement relations.
  const loom_low_placement_table_t* placement;
  // Word order of downstream register pairs, when the function has concats.
  const loom_low_allocation_concat_affinity_t* concat_affinity;
  // Allocation-owned bound instruction preferences, or NULL when absent.
  const loom_low_placement_preference_index_t* preferences;
  // Reusable attempt-local preference query storage.
  loom_low_allocation_preference_workspace_t* preference_workspace;
  // Active assignment window at the interval currently being assigned.
  loom_low_allocation_active_set_t* active_set;
  // Attempt-local ordered availability of immutable fixed claims.
  loom_low_allocation_fixed_availability_t* fixed_availability;
  // Materialized storage leases and release eligibility.
  loom_low_allocation_storage_lease_state_t* storage_leases;
  // Retained producer reconstruction flags, dense by liveness value ordinal.
  // NULL before victim ranking has required classification.
  const uint8_t* rematerialization_flags;
  // Per-value memory traffic shared across victim queries and coloring trials.
  loom_low_allocation_spill_traffic_table_t* spill_traffic;
  // Whether spill victims are ranked by traffic per remaining
  // register-pressure area instead of absolute traffic. Hard register-required
  // candidates use absolute traffic because they cannot select themselves as
  // the alternative victim.
  bool use_pressure_efficiency;
  // Addressable prefix whose restricted intervals competed in first-fit.
  loom_low_allocation_register_prefix_t packed_prefix;
  // Units preferentially left for those intervals, or zero outside repair.
  uint16_t prefix_units;
  // Function-local residency view used for physical extent decisions.
  loom_target_residency_view_t residency;
  // Borrowed bitmap indexed by module value ID. Set values have definitions
  // that write physical storage outside their semantic execution domain.
  iree_bitmap_t expanded_execution_values;
  // Scalar/aggregate lifetime preferences computed before coloring.
  loom_low_allocation_scalar_packing_t scalar_packing;
  // Optional retained scalar physical-domain preferences for this attempt.
  const loom_low_allocation_physical_domains_t* physical_domains;
  // First fixed retained origin rejecting a location in the current search,
  // encoded as its fixed-value index plus one. Zero means none encountered.
  uint32_t retained_fixed_value_index_plus_one;
} loom_low_allocation_search_context_t;

// Ordinary locations and optional concat reservations share the same order.
// Values with a tighter address limit still start at register zero.
static inline uint32_t loom_low_allocation_search_preferred_minimum(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_class_capacity_t* capacity) {
  if (IREE_UNLIKELY(context->prefix_units) &&
      capacity->max_units > context->packed_prefix.unit_count &&
      loom_low_allocation_storage_reg_classes_share(
          context->descriptor_set, capacity->descriptor_reg_class_id,
          context->packed_prefix.descriptor_reg_class_id)) {
    return context->prefix_units;
  }
  return 0;
}

// Complete physical-location query independent of an SSA liveness interval.
// The caller owns lifetime and identity construction; the common search owns
// physical candidate enumeration, conflicts, packing, and residency policy.
typedef struct loom_low_allocation_search_query_t {
  // Unpublished assignment candidate with an exact physical lifetime.
  // |location_base| is ignored. Class and location shape must agree with the
  // searched capacity. |value_id| may be invalid for a value outside the
  // function's SSA domain.
  loom_low_allocation_assignment_t candidate;
  // Original SSA ordinal used by replay and semantic placement policy, or
  // INVALID for a compiler-planned value outside the function's SSA domain.
  loom_value_ordinal_t semantic_value_ordinal;
  // Canonical retained-write storage identity, or INVALID when the active
  // target has no retained-write rule for this value.
  loom_low_allocation_storage_origin_t storage_origin;
  // Assignment lookup over the retained-write storage-origin domain. Ignored
  // when |storage_origin| is invalid.
  loom_low_allocation_write_assignment_map_t write_assignments;
  // Required base-unit alignment. Must be a positive power of two.
  uint32_t alignment;
  // Exclusive scalar frontier below which candidates pack from high to low.
  uint32_t scalar_packing_frontier;
  // Optional explicit-register domain preferences for this value.
  loom_low_allocation_physical_domain_row_t physical_domain;
  // Whether assigning this value may retire eligible producer storage leases.
  // Compiler-planned helper values leave this false.
  bool allow_storage_lease_release;
} loom_low_allocation_search_query_t;

// Constructs a candidate with the interval's retained physical lifetime.
loom_low_allocation_assignment_t
loom_low_allocation_search_candidate_assignment(
    const loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval, uint16_t reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count);

// Returns true when |candidate| conflicts with active assignments, fixed
// values, reserved ranges, or storage leases. |shared_content| may justify
// exact read-only overlap with active assignments during aggregate placement;
// ordinary search and relocation pass NULL. Spill search disables the active
// check after collecting and covering every active conflict with its victims.
bool loom_low_allocation_search_assignment_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate,
    bool check_active_assignments, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content);

// Returns true when the interval assignment candidate conflicts with active
// assignments, fixed values, reserved ranges, or storage leases.
bool loom_low_allocation_search_location_conflicts(
    loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval, uint16_t reg_class_id,
    loom_low_allocation_location_kind_t location_kind, uint32_t location_base,
    uint32_t location_count, const loom_value_id_t* ignored_value_ids,
    uint16_t ignored_value_count,
    const loom_value_id_t* ignored_storage_lease_value_ids,
    uint16_t ignored_storage_lease_value_count,
    loom_low_allocation_storage_release_policy_t release_policy,
    const loom_low_allocation_content_identity_t* shared_content);

// Finds a concrete location for |interval| under |capacity| using the context's
// packing plan. Placement preferences and hard conflicts remain primary.
bool loom_low_allocation_search_find_free_location(
    loom_low_allocation_search_context_t* context,
    const loom_liveness_interval_t* interval,
    loom_low_allocation_class_capacity_t capacity, uint32_t* out_base);

// Finds a concrete location for a prepared assignment-shaped lifetime under
// |capacity|. The query may name no SSA value; retained-write interference uses
// its explicit storage origin and all other physical checks consume its exact
// lifetime. The returned location is provisional and is not published.
bool loom_low_allocation_search_find_physical_location(
    loom_low_allocation_search_context_t* context,
    const loom_low_allocation_search_query_t* query,
    loom_low_allocation_class_capacity_t capacity, uint32_t* out_base);

// Enumerates each aligned linear base in [0, last_base] exactly once, with
// preferred-aligned bases first. Both alignments are positive powers of two,
// preferred_alignment >= required_alignment, and candidate_index is less than
// last_base / required_alignment + 1. This order expresses a packing preference
// without excluding legal gaps or changing explicit physical-view semantics.
uint32_t loom_low_allocation_search_linear_candidate_base(
    uint64_t candidate_index, uint32_t last_base, uint32_t required_alignment,
    uint32_t preferred_alignment);

// Attainable residency after extending the current physical frontier to cover
// this candidate. An absent resource model returns zero for every candidate.
uint32_t loom_low_allocation_search_assignment_residency_tier(
    const loom_low_allocation_search_context_t* context,
    const loom_low_allocation_assignment_t* candidate);

// Bounds for one attempt to place every value of the pressured class.
typedef struct loom_low_allocation_prefix_budget_t {
  // Largest class footprint at the protected tier, within physical capacity.
  uint32_t max_units;
  // Minimum tier of the complete placement, including all other classes.
  uint32_t minimum_tier;
} loom_low_allocation_prefix_budget_t;

// Protects the tier reachable at peak live demand. If that tier fits only
// one launch unit, use the extent reached by shifting first fit past the
// restricted demand. Also bound growth from the retained extent by one
// missing span. NULL retained extents leave only the hard launch requirement.
loom_low_allocation_prefix_budget_t loom_low_allocation_search_prefix_budget(
    loom_target_residency_view_t residency, uint16_t reg_class_id,
    uint32_t max_units, const uint32_t* retained_extents,
    uint32_t memory_spill_units, uint32_t peak_live_units,
    uint32_t shifted_extent);

// Checks the realized coloring. Any unused allowance in the pressured class
// cannot pay for a residency loss in another class or a shared resource.
bool loom_low_allocation_search_prefix_preserves_residency(
    loom_target_residency_view_t residency, uint16_t reg_class_id,
    loom_low_allocation_prefix_budget_t budget,
    const uint32_t* retained_extents, const uint32_t* candidate_extents);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_ALLOCATION_SEARCH_H_
