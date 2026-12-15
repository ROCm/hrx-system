// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-neutral residency resource models and cliff evaluation.

#ifndef LOOM_TARGET_RESIDENCY_H_
#define LOOM_TARGET_RESIDENCY_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

// One target-provided residency cliff.
//
// A resource footprint at or above |cliff_units| has |tier_after| residency
// instead of |tier_before|. Cliffs for one resource form a strict descending
// tier chain ordered by increasing |cliff_units|.
typedef struct loom_target_residency_cliff_t {
  // Table-local direct or derived resource ID.
  uint16_t resource_id;
  // Resource units at which this cliff is crossed.
  uint32_t cliff_units;
  // Residency tier immediately before crossing the cliff.
  uint32_t tier_before;
  // Residency tier immediately after crossing the cliff.
  uint32_t tier_after;
} loom_target_residency_cliff_t;

// Contiguous residency-cliff rows for one direct resource.
typedef struct loom_target_residency_cliff_range_t {
  // First residency-cliff row for the resource.
  uint32_t start;
  // Number of residency-cliff rows for the resource.
  uint32_t count;
} loom_target_residency_cliff_range_t;

// Immutable direct residency resources.
//
// |cliffs| are grouped by resource ID and then increasing unit threshold.
// |cliff_ranges| is dense by direct resource ID.
typedef struct loom_target_residency_direct_resource_table_t {
  // Stable resource names indexed by direct resource ID.
  const iree_string_view_t* names;
  // Residency-cliff rows grouped by direct resource ID.
  const loom_target_residency_cliff_t* cliffs;
  // Number of entries in |cliffs|.
  iree_host_size_t cliff_count;
  // Dense cliff ranges indexed by direct resource ID.
  const loom_target_residency_cliff_range_t* cliff_ranges;
  // Number of direct resources and entries in each resource-indexed array.
  uint16_t resource_count;
  // Positive granules by resource ID. Extending use within a granule preserves
  // the encoded allocation, physical demand, and every shared contribution.
  // NULL when only the exact extent is known.
  const uint16_t* reservation_granules;
} loom_target_residency_direct_resource_table_t;

// One direct-resource contribution to a derived residency resource.
typedef struct loom_target_residency_derived_member_t {
  // Dense derived resource ID owning this member.
  uint16_t resource_id;
  // Dense contributing direct resource ID.
  uint16_t direct_resource_id;
  // Member units are rounded up to this granularity before aggregation.
  uint32_t contribution_granularity;
} loom_target_residency_derived_member_t;

// One target-defined residency resource derived from direct resources.
typedef struct loom_target_residency_derived_resource_t {
  // Stable target resource name used by diagnostics and reports.
  iree_string_view_t name;
  // Total resource units shared by resident target execution units.
  uint32_t pool_units;
  // Allocation granularity used by target resource accounting.
  uint32_t allocation_granularity;
  // First member row in the owning derived-resource table.
  uint16_t member_start;
  // Number of contiguous member rows owned by this resource.
  uint16_t member_count;
  // First cliff row in the owning derived-resource table.
  uint16_t cliff_start;
  // Number of contiguous cliff rows owned by this resource.
  uint16_t cliff_count;
} loom_target_residency_derived_resource_t;

// Contiguous reverse-index rows for one direct resource.
typedef struct loom_target_residency_derived_member_range_t {
  // First member-index row for the direct resource.
  uint16_t start;
  // Number of member-index rows for the direct resource.
  uint16_t count;
} loom_target_residency_derived_member_range_t;

// Immutable derived residency resources and direct-resource memberships.
//
// Members and cliffs are grouped by derived resource. The optional reverse
// index maps direct resources back to member rows for incremental hot paths.
// Both reverse-index pointers are either null or present together.
typedef struct loom_target_residency_derived_resource_table_t {
  // Derived residency-resource rows in stable target order.
  const loom_target_residency_derived_resource_t* resources;
  // Number of entries in |resources|.
  uint16_t resource_count;
  // Member rows grouped by derived resource.
  const loom_target_residency_derived_member_t* members;
  // Number of entries in |members|.
  uint16_t member_count;
  // Resource cliff rows grouped by derived resource.
  const loom_target_residency_cliff_t* cliffs;
  // Number of entries in |cliffs|.
  uint16_t cliff_count;
  // Optional member-row indices grouped by direct resource.
  const uint16_t* member_indices_by_direct_resource;
  // Optional dense reverse-index ranges by direct resource ID.
  const loom_target_residency_derived_member_range_t*
      member_ranges_by_direct_resource;
} loom_target_residency_derived_resource_table_t;

// Immutable target residency policy shared by planning and final accounting.
typedef struct loom_target_residency_model_t {
  // Best residency tier available before any resource cliff is crossed.
  uint32_t best_tier;
  // Direct target resources and their cliff chains.
  loom_target_residency_direct_resource_table_t direct_resources;
  // Resources derived from rounded direct-resource contributions.
  loom_target_residency_derived_resource_table_t derived_resources;
} loom_target_residency_model_t;

// One replacement in a dense direct-resource vector.
typedef struct loom_target_residency_direct_resource_override_t {
  // Direct resource ID whose units are replaced.
  uint16_t resource_id;
  // Replacement resource units.
  uint32_t units;
} loom_target_residency_direct_resource_override_t;

// Function-local view of immutable target curves under fixed residency bounds.
// Launch shape or resources not being varied by a planner can make upper tiers
// unattainable, while one indivisible launch unit can require a minimum tier.
// Neither bound changes the underlying hardware curves.
typedef struct loom_target_residency_view_t {
  // Borrowed immutable target policy, or NULL when unavailable.
  const loom_target_residency_model_t* model;
  // Highest attainable tier, at most model->best_tier. Zero is a real limit.
  uint32_t tier_limit;
  // Slots per partition consumed by one indivisible launch unit, rounded up.
  // Zero means the shape is unknown or imposes no launch requirement.
  uint32_t required_tier;
} loom_target_residency_view_t;

// Binds fixed residency bounds to a model. UINT32_MAX selects the model's full
// upper range. An unavailable model produces an empty view without bounds.
static inline loom_target_residency_view_t
loom_target_residency_view_with_bounds(
    const loom_target_residency_model_t* model, uint32_t tier_limit,
    uint32_t required_tier) {
  loom_target_residency_view_t view = {
      .model = model,
      .tier_limit = model != NULL ? iree_min(model->best_tier, tier_limit) : 0,
      .required_tier = model != NULL ? required_tier : 0,
  };
  return view;
}

// Binds a fixed residency ceiling without an indivisible launch requirement.
static inline loom_target_residency_view_t loom_target_residency_view(
    const loom_target_residency_model_t* model, uint32_t tier_limit) {
  return loom_target_residency_view_with_bounds(model, tier_limit, 0);
}

// Returns true when |tier| admits the view's indivisible launch unit.
static inline bool loom_target_residency_view_meets_required_tier(
    loom_target_residency_view_t view, uint32_t tier) {
  return view.required_tier == 0 || tier >= view.required_tier;
}

// Returns true if the rounded requirement proves that |tier| admits just
// one complete launch unit. For a requirement of R, each unit consumes more
// than R-1 slots per partition on average. Beyond 2*(R-1) another unit may
// fit. An unknown requirement never proves this bound.
static inline bool loom_target_residency_view_proves_single_unit(
    loom_target_residency_view_t view, uint32_t tier) {
  return view.required_tier != 0 && tier >= view.required_tier &&
         tier <= UINT64_C(2) * (view.required_tier - 1);
}

// Flags describing one cliff-chain evaluation.
typedef uint32_t loom_target_residency_cliff_evaluation_flags_t;
enum loom_target_residency_cliff_evaluation_flag_bits_e {
  // Reducing units can recover a better tier.
  LOOM_TARGET_RESIDENCY_CLIFF_EVALUATION_FLAG_HAS_BETTER_TIER = 1u << 0,
  // Increasing units can cross a worse tier.
  LOOM_TARGET_RESIDENCY_CLIFF_EVALUATION_FLAG_HAS_WORSE_TIER = 1u << 1,
};

// Evaluation of one ordered residency-cliff chain.
typedef struct loom_target_residency_cliff_evaluation_t {
  // Residency tier selected for the supplied units.
  uint32_t tier;
  // Immediate better tier recoverable by reducing units.
  uint32_t better_tier;
  // Units that must be removed to recover |better_tier|.
  uint64_t reduction_units_to_better_tier;
  // Immediate worse tier reached by increasing units.
  uint32_t worse_tier;
  // Absolute resource footprint at which |worse_tier| begins.
  uint32_t worse_cliff_units;
  // Additional units that cross into |worse_tier|.
  uint64_t additional_units_to_worse_tier;
  // Presence bits for optional better and worse tier fields.
  loom_target_residency_cliff_evaluation_flags_t flags;
} loom_target_residency_cliff_evaluation_t;

// Identifies the table owning a query result resource.
typedef enum loom_target_residency_resource_kind_e {
  // Resource units were supplied directly by the caller.
  LOOM_TARGET_RESIDENCY_RESOURCE_KIND_DIRECT = 0,
  // Resource units were derived from rounded direct contributions.
  LOOM_TARGET_RESIDENCY_RESOURCE_KIND_DERIVED = 1,
} loom_target_residency_resource_kind_t;

// Flags describing one resource in a whole-model query.
typedef uint32_t loom_target_residency_resource_evaluation_flags_t;
enum loom_target_residency_resource_evaluation_flag_bits_e {
  // This resource attains the model's current worst residency tier.
  LOOM_TARGET_RESIDENCY_RESOURCE_EVALUATION_FLAG_LIMITING = 1u << 0,
  // A future cliff can lower whole-model residency below its current tier.
  LOOM_TARGET_RESIDENCY_RESOURCE_EVALUATION_FLAG_HAS_NEXT_WORSE_TIER = 1u << 1,
};

// Evaluation of one direct or derived resource in a whole-model query.
typedef struct loom_target_residency_resource_evaluation_t {
  // Stable target resource name.
  iree_string_view_t name;
  // Table owning this resource.
  loom_target_residency_resource_kind_t kind;
  // Resource ID local to |kind|.
  uint16_t resource_id;
  // Directly supplied or derived resource units.
  uint64_t units;
  // Residency tier selected by this resource.
  uint32_t tier;
  // Next tier for this resource that would worsen whole-model residency.
  uint32_t next_worse_tier;
  // Absolute footprint at which |next_worse_tier| begins.
  uint32_t next_worse_cliff_units;
  // Additional units that would worsen whole-model residency.
  uint64_t additional_units_to_next_worse_tier;
  // Units this resource must shed to attain the query's next better tier.
  uint64_t reduction_units_to_next_better_tier;
  // Limiting and optional-field presence bits.
  loom_target_residency_resource_evaluation_flags_t flags;
} loom_target_residency_resource_evaluation_t;

// Whole-model residency evaluation and per-resource transition distances.
typedef struct loom_target_residency_query_t {
  // True when a non-null model was supplied and evaluated.
  bool model_available;
  // Best tier declared by the model.
  uint32_t best_tier;
  // Worst current tier across all direct and derived resources.
  uint32_t tier;
  // True when reducing limiting resources can improve |tier|.
  bool has_next_better_tier;
  // First higher whole-model tier reachable by reducing limiting resources.
  uint32_t next_better_tier;
  // Direct evaluations followed by derived evaluations.
  const loom_target_residency_resource_evaluation_t* resources;
  // Total number of entries in |resources|.
  iree_host_size_t resource_count;
  // Number of direct entries at the start of |resources|.
  iree_host_size_t direct_resource_count;
  // Number of resources attaining |tier| when |tier| is below |best_tier|.
  iree_host_size_t limiting_resource_count;
} loom_target_residency_query_t;

// Presence and validity bits for a compact residency transition summary.
typedef uint32_t loom_target_residency_summary_flags_t;
enum loom_target_residency_summary_flag_bits_e {
  // Every resource and launch fact required by the selected model was exact.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_VALID = 1u << 0,
  // Reducing limiting resources can recover |next_better_tier|.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_HAS_NEXT_BETTER_TIER = 1u << 1,
  // Exactly one reducible resource footprint limits current residency. A fixed
  // launch ceiling can be the sole limiter without providing these fields.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_HAS_UNIQUE_LIMITING_RESOURCE = 1u << 2,
  // The unique limiting resource has a modeled next-worse cliff.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_HAS_LIMITING_RESOURCE_NEXT_WORSE_TIER =
      1u << 3,
  // Final metadata does not supply every resource count required by the model.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_INCOMPLETE_RESOURCE_COUNTS = 1u << 4,
  // The fixed workgroup size required for launch accounting is unavailable.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_UNKNOWN_WORKGROUP_SIZE = 1u << 5,
  // A minimum tier for one indivisible launch unit is available.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_HAS_REQUIRED_TIER = 1u << 6,
  // The selected tier cannot admit one indivisible launch unit.
  LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_REQUIRED_TIER_UNSATISFIED = 1u << 7,
};

// Compact target-owned summary retained after a full residency query expires.
//
// Valid summaries require exact final resource and launch facts. Invalid
// summaries can retain reasons for unavailable guidance, but their
// numeric transition fields must not be presented as exact target facts.
// Per-resource distances are retained only for a unique limiting resource;
// reductions across multiple resources may use incomparable units.
typedef struct loom_target_residency_summary_t {
  // Presence and validity bits for optional summary fields.
  loom_target_residency_summary_flags_t flags;
  // Best residency tier declared by the selected target model.
  uint32_t best_tier;
  // Current residency tier selected by exact final resources.
  uint32_t tier;
  // Minimum tier required by one indivisible launch unit when
  // HAS_REQUIRED_TIER is set.
  uint32_t required_tier;
  // First higher whole-model tier reachable by reducing limiting resources
  // without changing the launch shape, when HAS_NEXT_BETTER_TIER is set.
  uint32_t next_better_tier;
  // Number of resources, including fixed launch ceilings, jointly attaining
  // |tier| below |best_tier|.
  uint32_t limiting_resource_count;
  // Stable name of the unique limiting resource.
  iree_string_view_t limiting_resource;
  // Final units consumed by |limiting_resource|.
  uint64_t limiting_resource_units;
  // Units |limiting_resource| must shed to reach |next_better_tier|.
  uint64_t limiting_resource_reduction_units_to_next_better_tier;
  // Next lower tier reached by growing |limiting_resource|.
  uint32_t limiting_resource_next_worse_tier;
  // Absolute limiting-resource footprint at the next-worse cliff.
  uint64_t limiting_resource_next_worse_cliff_units;
  // Additional limiting-resource units available before the next-worse cliff.
  uint64_t limiting_resource_additional_units_to_next_worse_tier;
} loom_target_residency_summary_t;

// How an individual constraint participates in the target residency model.
typedef enum loom_target_residency_constraint_kind_e {
  // A rounded footprint consumes a pool shared by resident execution units.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_POOLED_RESOURCE = 0,
  // The footprint is recorded but imposes no independent residency limit.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_UNCONSTRAINED_RESOURCE = 1,
  // A fixed execution shape imposes a ceiling, not a reducible footprint.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_FIXED_LIMIT = 2,
} loom_target_residency_constraint_kind_t;

// Availability and transition facts for one retained residency constraint.
typedef uint32_t loom_target_residency_constraint_flags_t;
enum loom_target_residency_constraint_flag_bits_e {
  // The final resource footprint and its rounded allocation are known.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_FLAG_HAS_USAGE = 1u << 0,
  // The independent ceiling from this constraint is known.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_FLAG_HAS_TIER = 1u << 1,
  // Complete final facts establish whether this constraint is limiting.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_FLAG_HAS_LIMITING_RELATION = 1u << 2,
  // This constraint attains the current tier below the hardware ceiling.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_FLAG_LIMITING = 1u << 3,
  // The footprint reduction is required for the summary's next better tier.
  LOOM_TARGET_RESIDENCY_CONSTRAINT_FLAG_HAS_REDUCTION = 1u << 4,
};

// Target-owned final resource facts retained for reporting. Units, scopes and
// names borrow stable target strings; numeric facts are copied by value.
// Independent ceilings and joint transitions are different: a nonlimiting
// resource can cap the next tier without requiring a footprint reduction.
typedef struct loom_target_residency_constraint_t {
  // Stable resource or fixed-ceiling name.
  iree_string_view_t name;
  // Contribution of this constraint to the target model.
  loom_target_residency_constraint_kind_t kind;
  // Availability and limiting-relation bits.
  loom_target_residency_constraint_flags_t flags;
  // Footprint unit, such as "registers" or "bytes"; empty for fixed limits.
  iree_string_view_t unit;
  // Execution scope owning one footprint, such as "subgroup" or "workgroup".
  iree_string_view_t allocation_scope;
  // Execution scope sharing the pool, such as "SIMD" or "occupancy domain".
  iree_string_view_t pool_scope;
  // Final unrounded footprint, when HAS_USAGE is set.
  uint64_t units;
  // Footprint after target allocation rounding, when HAS_USAGE is set.
  uint64_t rounded_units;
  // Pool capacity in |unit| shared within |pool_scope|.
  uint64_t pool_units;
  // Allocation rounding granularity in |unit|.
  uint32_t allocation_granularity;
  // Independent modeled ceiling, when HAS_TIER is set.
  uint32_t tier;
  // Reduction required alongside all other limiting resources' reductions,
  // when HAS_REDUCTION is set. Fixed limits never provide this field.
  uint64_t reduction_units_to_next_better_tier;
} loom_target_residency_constraint_t;

// Optional inventory produced with final resource accounting. The caller owns
// the backing arena and must copy rows before releasing that arena.
typedef struct loom_target_residency_constraint_list_t {
  // Contiguous constraint rows in target-defined order.
  const loom_target_residency_constraint_t* rows;
  // Number of entries in |rows|.
  iree_host_size_t count;
} loom_target_residency_constraint_list_t;

// Returns true when |summary| was derived from complete target-owned facts.
static inline bool loom_target_residency_summary_is_valid(
    const loom_target_residency_summary_t* summary) {
  return iree_any_bit_set(summary->flags,
                          LOOM_TARGET_RESIDENCY_SUMMARY_FLAG_VALID);
}

// Returns true when |table| contains no direct resources and no cliffs.
static inline bool loom_target_residency_direct_resource_table_is_empty(
    const loom_target_residency_direct_resource_table_t* table) {
  return table->resource_count == 0 && table->cliff_count == 0;
}

// Returns the direct-resource cliff range for |resource_id|.
static inline loom_target_residency_cliff_range_t
loom_target_residency_direct_resource_cliff_range(
    const loom_target_residency_direct_resource_table_t* table,
    uint16_t resource_id) {
  return table->cliff_ranges[resource_id];
}

// Returns true when |table| contains no derived resources.
static inline bool loom_target_residency_derived_resource_table_is_empty(
    const loom_target_residency_derived_resource_table_t* table) {
  return table->resource_count == 0;
}

// Returns true when |model| contributes no direct or derived resources.
//
// A null model is unavailable, while a non-null empty model remains an
// available best-tier model. Callers needing that distinction use query.
static inline bool loom_target_residency_model_is_empty(
    const loom_target_residency_model_t* model) {
  return model == NULL ||
         (loom_target_residency_direct_resource_table_is_empty(
              &model->direct_resources) &&
          loom_target_residency_derived_resource_table_is_empty(
              &model->derived_resources));
}

// Rounds resource units to a multiple of |granularity| without wrapping.
uint64_t loom_target_residency_round_resource_units(uint64_t units,
                                                    uint32_t granularity);

// Returns the reverse-index range for |direct_resource_id|.
static inline loom_target_residency_derived_member_range_t
loom_target_residency_derived_resource_member_range(
    const loom_target_residency_derived_resource_table_t* table,
    uint16_t direct_resource_id) {
  return table->member_ranges_by_direct_resource[direct_resource_id];
}

// Evaluates one actionable residency-cliff chain.
//
// |initial_tier| bounds the tier before the first supplied cliff. Every
// supplied cliff must lead below that bound. Incremental planners pass their
// retained actionable suffix; complete model chains use the model's best tier.
// The chain must be strictly ordered, contiguous and descending. Evaluation
// does not rediscover the suffix or rewrite the chain to represent a function
// ceiling.
void loom_target_residency_evaluate_cliffs(
    const loom_target_residency_cliff_t* cliffs, iree_host_size_t cliff_count,
    uint32_t initial_tier, uint64_t units,
    loom_target_residency_cliff_evaluation_t* out_evaluation);

// Returns the first cliff below |tier_limit|, or |cliff_count| when none can
// lower it. Incremental planners retain this cursor instead of reconsidering
// unattainable tiers for each candidate.
iree_host_size_t loom_target_residency_cliff_start_below_tier(
    const loom_target_residency_cliff_t* cliffs, iree_host_size_t cliff_count,
    uint32_t tier_limit);

// Evaluates the complete model and applies the view's fixed ceiling.
//
// |direct_resource_units| is dense by direct resource ID and has exactly
// |direct_resource_unit_count| entries. This trusted hot-path query performs no
// allocation; the model and resource vector have already crossed their owning
// validation boundaries.
uint32_t loom_target_residency_evaluate_tier(
    loom_target_residency_view_t view, const uint32_t* direct_resource_units,
    iree_host_size_t direct_resource_unit_count);

// Evaluates the complete model after replacing selected direct resources.
//
// Override resource IDs are unique, valid model direct-resource IDs. The base
// vector follows the same dense contract as
// loom_target_residency_evaluate_tier. This trusted hot-path query performs no
// allocation.
uint32_t loom_target_residency_evaluate_tier_with_direct_resource_overrides(
    loom_target_residency_view_t view, const uint32_t* direct_resource_units,
    iree_host_size_t direct_resource_unit_count,
    const loom_target_residency_direct_resource_override_t* overrides,
    iree_host_size_t override_count);

// Returns true when any direct or derived resource selects a lower tier in
// |candidate_direct_resource_units| than in |baseline_direct_resource_units|.
//
// Both vectors are dense by direct resource ID and have exactly
// |direct_resource_unit_count| entries. The view ceiling is applied to each
// resource before comparison so cliffs above an unattainable tier are ignored.
bool loom_target_residency_any_resource_tier_decreases(
    loom_target_residency_view_t view,
    const uint32_t* baseline_direct_resource_units,
    const uint32_t* candidate_direct_resource_units,
    iree_host_size_t direct_resource_unit_count);

// Evaluates the whole-model tier after overriding one direct resource.
//
// |view.model| is available. |direct_resource_units| is a planning vector dense
// by direct resource ID with the count declared by |view.model|. The selected
// resource is evaluated with |override_units| instead of its vector entry. This
// performs no allocation and is intended for hot-path candidate comparisons.
uint32_t loom_target_residency_evaluate_tier_with_direct_resource_override(
    loom_target_residency_view_t view, const uint32_t* direct_resource_units,
    uint16_t direct_resource_id, uint32_t override_units);

// Evaluates all resources and the resulting whole-model residency tier.
//
// |direct_resource_units| is dense by direct resource ID and must exactly
// match the model's direct resource count. Query storage is allocated from
// |arena| and remains valid until the arena is reset or deinitialized. A null
// model succeeds with |model_available| false and performs no allocation.
iree_status_t loom_target_residency_query(
    const loom_target_residency_model_t* model,
    const uint64_t* direct_resource_units,
    iree_host_size_t direct_resource_unit_count, iree_arena_allocator_t* arena,
    loom_target_residency_query_t* out_query);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_RESIDENCY_H_
