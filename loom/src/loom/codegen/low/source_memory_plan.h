// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Source memory access planning.
//
// This layer owns the target-independent half of memory lowering: decomposing
// typed view/vector accesses and physical byte accesses plus value facts into a
// compact source plan with arena-compatible lifetime. Targets wrap this plan
// with their own addressing modes, descriptor choices, register classes, and
// machine-specific fallback decisions.

#ifndef LOOM_CODEGEN_LOW_SOURCE_MEMORY_PLAN_H_
#define LOOM_CODEGEN_LOW_SOURCE_MEMORY_PLAN_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "loom/codegen/low/memory_access.h"
#include "loom/codegen/low/source_memory_layout.h"
#include "loom/ir/attribute.h"
#include "loom/ir/ir.h"
#include "loom/ops/cache.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/vector/memory.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_view_region_table_t loom_view_region_table_t;

typedef uint8_t loom_low_source_memory_operation_kind_t;

enum loom_low_source_memory_operation_kind_e {
  // MemoryAccess interface operation kinds retain their canonical ordinals.
  LOOM_LOW_SOURCE_MEMORY_OPERATION_LOAD = LOOM_MEMORY_ACCESS_OPERATION_LOAD,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_STORE = LOOM_MEMORY_ACCESS_OPERATION_STORE,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_PREFETCH =
      LOOM_MEMORY_ACCESS_OPERATION_PREFETCH,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_REDUCE =
      LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_REDUCE,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_RMW =
      LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_RMW,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_CMPXCHG =
      LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_CMPXCHG,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_LOAD =
      LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_LOAD,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_STORE =
      LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_STORE,
  // Produces the complete address of a view without performing memory IO.
  LOOM_LOW_SOURCE_MEMORY_OPERATION_VIEW_CARRIER =
      LOOM_MEMORY_ACCESS_OPERATION_COUNT_,
  LOOM_LOW_SOURCE_MEMORY_OPERATION_COUNT_,
};

typedef enum loom_low_source_memory_dynamic_index_source_e {
  // The access has no dynamic index.
  LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_NONE = 0,
  // The dynamic index is an arbitrary SSA value.
  LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_VALUE = 1,
  // The dynamic index is produced by kernel.workitem.id.
  LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_WORKITEM_ID = 2,
  // The dynamic index is produced by kernel.workgroup.id.
  LOOM_LOW_SOURCE_MEMORY_DYNAMIC_INDEX_SOURCE_WORKGROUP_ID = 3,
} loom_low_source_memory_dynamic_index_source_t;

typedef enum loom_low_source_memory_vector_offset_kind_e {
  // The source memory op has no per-lane offset vector.
  LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_NONE = 0,
  // The source memory op's per-lane offset vector is proven to be lane ordinal
  // i, matching the ordinary contiguous vector footprint.
  LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_IDENTITY_IOTA = 1,
  // The source memory op has per-lane offsets that are not proven contiguous.
  LOOM_LOW_SOURCE_MEMORY_VECTOR_OFFSET_OTHER = 2,
} loom_low_source_memory_vector_offset_kind_t;

typedef uint32_t loom_low_source_memory_access_rejection_flags_t;

#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_UNSUPPORTED_OP \
  ((uint32_t)1u << 0)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DESCRIBE_FAILED \
  ((uint32_t)1u << 1)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_LAYOUT ((uint32_t)1u << 2)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_ELEMENT_WIDTH \
  ((uint32_t)1u << 3)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_RANK ((uint32_t)1u << 4)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_LANE_COUNT \
  ((uint32_t)1u << 5)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VECTOR_AXIS_STRIDE \
  ((uint32_t)1u << 6)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_STATIC_OFFSET \
  ((uint32_t)1u << 7)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_INDEX_COUNT \
  ((uint32_t)1u << 8)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_AXIS ((uint32_t)1u << 9)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_DYNAMIC_STRIDE \
  ((uint32_t)1u << 10)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_SOURCE ((uint32_t)1u << 11)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE ((uint32_t)1u << 12)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_VIEW_BASE_OVERFLOW \
  ((uint32_t)1u << 13)
#define LOOM_LOW_SOURCE_MEMORY_ACCESS_REJECTION_CACHE_POLICY \
  ((uint32_t)1u << 14)

// Stable reason selected from source-memory planning or target-contract
// matching. The planner-owned reasons through CACHE_POLICY intentionally match
// the bit positions above so the retained bitset can be classified in O(1).
typedef enum loom_low_source_memory_rejection_reason_e {
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_UNSUPPORTED_OP = 0,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DESCRIBE_FAILED = 1,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_LAYOUT = 2,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_WIDTH = 3,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_RANK = 4,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_COUNT = 5,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_AXIS_STRIDE = 6,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_STATIC_OFFSET = 7,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_COUNT = 8,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_AXIS = 9,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE = 10,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_SOURCE = 11,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_BASE = 12,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VIEW_BASE_OVERFLOW = 13,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_CACHE_POLICY = 14,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_REPRESENTABILITY = 15,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_OPERATION_KIND = 16,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ROOT_VALUE = 17,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ROOT_KIND = 18,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_MEMORY_SPACE = 19,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_BYTE_COUNT = 20,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_VECTOR_LANE_BYTE_STRIDE = 21,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_MINIMUM_ALIGNMENT = 22,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_SOURCE_INDEX_PRESERVATION = 23,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_VIEW_BASE_TERM_COUNT = 24,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_STRIDE_VALUES = 25,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_DYNAMIC_INDEX_SOURCE = 26,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_LAYOUT = 27,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_BYTE_OFFSET_WIDTH = 28,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ADDRESS_MATERIALIZATION = 29,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_UNIFORMITY = 30,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_ELEMENT_STRIDE = 31,
  LOOM_LOW_SOURCE_MEMORY_REJECTION_REASON_COUNT = 32,
} loom_low_source_memory_rejection_reason_t;

typedef struct loom_low_source_memory_access_diagnostic_t {
  // Bitset of source-access rejection reasons observed while planning.
  loom_low_source_memory_access_rejection_flags_t rejection_bits;
} loom_low_source_memory_access_diagnostic_t;

// Classifies the operation family represented by a MemoryAccess op.
bool loom_low_source_memory_operation_kind_from_access(
    loom_memory_access_t access,
    loom_low_source_memory_operation_kind_t* out_operation_kind);

#define LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_AXIS_NONE UINT8_MAX
#define LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY (LOOM_TYPE_MAX_RANK + 1)
// Each realization originates from a disjoint expression containing at least
// two canonical dynamic terms. A retained strict component may represent only
// a subset of those terms, but there can still be at most half as many
// realizations as canonical terms.
#define LOOM_LOW_SOURCE_MEMORY_DYNAMIC_REALIZATION_CAPACITY \
  (LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY / 2)

typedef struct loom_low_source_memory_dynamic_term_t {
  // Dynamic source SSA value multiplied into this address term.
  loom_value_id_t index;
  // Dynamic dimension SSA values multiplied into this term's byte stride.
  loom_value_id_t stride_values[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY];
  // Number of populated entries in stride_values.
  uint8_t stride_value_count;
  // Source provenance for the dynamic index value.
  loom_low_source_memory_dynamic_index_source_t source;
  // Workitem/workgroup dimension when |source| is a coordinate.
  loom_kernel_dimension_t dimension;
  // View axis represented by |index|, or AXIS_NONE for a dynamic view base or
  // a recovered term from an already-linearized index expression.
  uint8_t axis;
  // Static byte stride multiplied by |index| and each stride value before
  // adding the term to the address.
  int64_t byte_stride;
  // Facts for |index| multiplied by all stride factors and |byte_stride|, in
  // bytes.
  loom_value_facts_t byte_facts;
  // Power-of-two shift used to compute the static byte stride, or
  // LOOM_LOW_SOURCE_MEMORY_ACCESS_BYTE_SHIFT_NONE when multiplication or
  // target-specific handling is required. Dynamic stride values are still
  // multiplied separately.
  uint32_t byte_shift;
} loom_low_source_memory_dynamic_term_t;

typedef struct loom_low_source_memory_dynamic_realization_t {
  // Equivalent source SSA term available when already materialized.
  loom_low_source_memory_dynamic_term_t term;
  // Canonical dynamic terms represented by term. Members need not be adjacent
  // in the normalized source expression.
  uint16_t term_mask;
} loom_low_source_memory_dynamic_realization_t;

typedef struct loom_low_source_memory_dynamic_component_t {
  // Dominating source SSA term that exactly represents the selected byte sum.
  // Borrows immutable storage from the function's retained source-access plans.
  const loom_low_source_memory_dynamic_term_t* term;
  // Canonical dynamic terms represented by term, including noncontiguous sets.
  uint16_t term_mask;
} loom_low_source_memory_dynamic_component_t;

typedef struct loom_low_source_memory_access_plan_t {
  // Source operation category being planned.
  loom_low_source_memory_operation_kind_t operation_kind;
  // Source view or memory-object SSA value consumed by the memory operation.
  loom_value_id_t view_value_id;
  // Source view or memory-object SSA value materializing the resource base.
  loom_value_id_t base_view_value_id;
  // Borrowed analyzed region when address terms are relative to its existing
  // base-view carrier instead of the storage root. Its root-relative offset
  // remains unknown; address precision does not establish alias precision.
  // The function's view-region analysis outlives its source-access plans.
  const struct loom_view_region_t* materialized_base_region;
  // Target-independent memory space selected from source view facts.
  loom_value_fact_memory_space_t memory_space;
  // Proven target-independent address-layout classification.
  loom_low_source_memory_address_layout_t address_layout;
  // Number of logical axes in the typed source view, or zero for byte access.
  uint8_t view_rank;
  // Participant domain in which the origin and retained strides are identical.
  uint8_t uniform_scope;
  // Logical scalar type used by the source observation for type-disjoint
  // aliasing, or NONE when the observation is type-universal.
  loom_scalar_type_t alias_type;
  // Optional caller-owned strides for all view axes, retained independently of
  // the indexed origin. Fragment consumers require these even at zero origin.
  const loom_low_source_memory_axis_byte_stride_t* axis_byte_strides;
  // Backing allocation identity for memory effects.
  loom_value_id_t root_value_id;
  // Source address supplying byte zero for this plan's offsets.
  loom_value_id_t byte_origin_value_id;
  // Producer-retained symbol that materializes the byte origin, or null.
  loom_symbol_ref_t root_symbol;
  // Participant domain in which the byte origin denotes the same address.
  loom_value_fact_uniform_scope_t root_uniform_scope;
  // Minimum power-of-two alignment of the byte origin, capped at the largest
  // power of two representable in uint32_t.
  uint32_t root_minimum_alignment;
  // Comparable alias scope for disjointness proofs, or NONE.
  loom_value_fact_alias_scope_id_t alias_scope_id;
  // Active source restrict domain and access-path association.
  loom_value_fact_restrict_access_t restrict_access;
  // Byte count of one addressed view element.
  uint32_t element_byte_count;
  // Static number of vector lanes addressed by the operation.
  uint32_t vector_lane_count;
  // Byte stride between adjacent vector lanes along the vector axis. A
  // single-lane access uses element_byte_count as its contiguous packet stride.
  int64_t vector_lane_byte_stride;
  // Classification of any per-lane offset vector carried by the source op.
  loom_low_source_memory_vector_offset_kind_t vector_offset_kind;
  // Total static byte offset, including a folded physical allocation base.
  int64_t static_byte_offset;
  // Physical allocation-base contribution included in static_byte_offset.
  // Subtract this when publishing source-root-relative memory effects.
  int64_t physical_root_byte_offset;
  // Static byte offset contributed by the source view base.
  int64_t static_view_base_byte_offset;
  // Source SSA value that materializes the dynamic view-base byte offset, or
  // invalid when the view base is fully static. The value may also carry the
  // static contribution recorded below.
  loom_value_id_t dynamic_view_base_value_id;
  // Static byte contribution already present in
  // |dynamic_view_base_value_id|. Zero when that value is a recovered dynamic
  // term instead of the authored complete view-base expression.
  int64_t dynamic_view_base_value_static_byte_offset;
  // Facts for the complete dynamic view-base byte contribution, excluding
  // |static_view_base_byte_offset|. These combine canonical term facts and
  // any stronger relational facts retained by view-region analysis.
  loom_value_facts_t dynamic_view_base_byte_facts;
  // Minimum power-of-two byte alignment at this access, combining proved
  // address facts and the typed access requirement. Carriers, prefetch hints,
  // and physical-byte operations use only address facts; this never strengthens
  // the root.
  uint32_t minimum_alignment;
  // Low bits of the dynamic displacement divisors from byte_origin_value_id.
  // Generated memory rules specify at most a 16-bit alignment.
  uint16_t dynamic_displacement_mask;
  // Low bits of the static offset and dynamic divisors from view_value_id.
  uint16_t view_displacement_mask;
  // Dynamic address terms. The first |dynamic_view_base_term_count| entries
  // belong to the source view base; remaining entries describe indexed access.
  loom_low_source_memory_dynamic_term_t
      dynamic_terms[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_TERM_CAPACITY];
  // Number of populated dynamic address terms.
  uint8_t dynamic_term_count;
  // Number of leading dynamic address terms contributed by the source view
  // base.
  uint8_t dynamic_view_base_term_count;
  // Execution semantics copied from the source memory access and preserved by
  // every physical memory packet selected for that access.
  loom_memory_access_flags_t access_flags;
  // Atomic semantics retained from the MemoryAccess interface. Only atomic
  // operation kinds consume these fields; ordinary accesses leave them zero.
  struct {
    // Single-operation or compare-exchange success ordering.
    uint8_t ordering;
    // Compare-exchange failure ordering, or the single-operation ordering.
    uint8_t failure_ordering;
    // Participating synchronization domain.
    uint8_t scope;
  } atomic;
  // Whether canonicalization moved a nonzero byte contribution from a source
  // dynamic index into |static_byte_offset|. Original source index operands
  // cannot be combined with the canonical static offset when this is true.
  bool source_index_static_offset_extracted;
  // Byte stride of the sole authored dynamic coordinate when its axis has a
  // static stride. Zero when multiple coordinates or dynamic extents prevent
  // using one source index directly with an instruction's static scale.
  int64_t source_index_byte_stride;
  // Optional source expressions equivalent to disjoint canonical term sets.
  // These preserve reusable SSA provenance without changing the canonical
  // address representation used for analysis.
  loom_low_source_memory_dynamic_realization_t
      dynamic_realizations[LOOM_LOW_SOURCE_MEMORY_DYNAMIC_REALIZATION_CAPACITY];
  // Number of populated dynamic realization entries.
  uint8_t dynamic_realization_count;
  // Smallest observed aligned window (log2 bytes) containing this access
  // and two other displacements on the same dynamic origin, or zero if none.
  // A cost hint for materialization only. Memory effects remain canonical.
  uint8_t minimum_shared_displacement_bits;
  // Shared lowering's selected cross-access source realization. This only
  // changes materialization; canonical terms and correlated bounds stay intact.
  loom_low_source_memory_dynamic_component_t retained_component;
  // Optional cache policy copied from the source memory op.
  loom_vector_memory_cache_policy_t cache_policy;
  // Required visibility selected by the shared acquire plan. Thread scope
  // means no per-access obligation. This is independent of advisory caching.
  uint8_t read_visibility_scope;
  // Analyzed ordinary load observes memory unchanged since source entry.
  // Callers must separately establish the memory contract at that entry.
  bool reads_entry_contents;
} loom_low_source_memory_access_plan_t;

// Retain an explicit request in detail reports when the selected access
// has no matching cache controls.
static inline loom_cache_policy_resolution_t
loom_low_source_memory_unencoded_cache_policy(
    const loom_low_source_memory_access_plan_t* access) {
  if (!access->cache_policy.build_flags) {
    return (loom_cache_policy_resolution_t){0};
  }
  return (loom_cache_policy_resolution_t){
      .scope = access->cache_policy.cache_scope,
      .temporal = access->cache_policy.cache_temporal,
      .effect = LOOM_CACHE_POLICY_EFFECT_UNSUPPORTED,
  };
}

static_assert(
    offsetof(loom_low_source_memory_access_plan_t, alias_type) +
            sizeof(((loom_low_source_memory_access_plan_t*)0)->alias_type) <=
        offsetof(loom_low_source_memory_access_plan_t, axis_byte_strides),
    "the alias type must fit before the existing source-plan pointer field");

// Scope over which the complete origin and retained view strides are identical.
// Reads only canonical source facts; targets need no source-producer walk.
static inline loom_value_fact_uniform_scope_t
loom_low_source_memory_access_uniform_scope(
    const loom_low_source_memory_access_plan_t* plan) {
  return (loom_value_fact_uniform_scope_t)plan->uniform_scope;
}

// Returns a selected component when its complete member set remains in the
// requested suffix and its byte coefficient converts exactly to coordinate
// units. Consumers that already materialized a view base pass its term count.
static inline const loom_low_source_memory_dynamic_component_t*
loom_low_source_memory_access_retained_component(
    const loom_low_source_memory_access_plan_t* access, uint8_t first_term,
    uint32_t coordinate_unit_byte_count) {
  const loom_low_source_memory_dynamic_component_t* component =
      &access->retained_component;
  return component->term != NULL &&
                 !(component->term_mask & ((1u << first_term) - 1u)) &&
                 component->term->byte_stride % coordinate_unit_byte_count == 0
             ? component
             : NULL;
}

static inline bool loom_low_source_memory_access_is_dynamic(
    const loom_low_source_memory_access_plan_t* plan) {
  return plan->dynamic_term_count != 0;
}

static inline loom_value_id_t loom_low_source_memory_access_base_view_value_id(
    const loom_low_source_memory_access_plan_t* plan) {
  return plan->base_view_value_id != LOOM_VALUE_ID_INVALID
             ? plan->base_view_value_id
             : plan->view_value_id;
}

// Materialized address consumed with the plan's canonical byte offsets. This
// may be an advancing view carrier while byte_origin_value_id retains the
// original address.
static inline loom_value_id_t loom_low_source_memory_access_address_value_id(
    const loom_low_source_memory_access_plan_t* plan) {
  return plan->materialized_base_region != NULL ? plan->base_view_value_id
                                                : plan->byte_origin_value_id;
}

// True when a contiguous access starts at its materialized root and advances
// it to exactly the address of |next_view|. Consumes analyzed view projections.
bool loom_low_source_memory_access_advances_root_to_view(
    const loom_low_source_memory_access_plan_t* plan,
    const loom_view_region_table_t* views, loom_value_id_t next_view);

static inline const loom_low_source_memory_dynamic_term_t*
loom_low_source_memory_access_single_dynamic_term(
    const loom_low_source_memory_access_plan_t* plan) {
  return plan->dynamic_term_count == 1 ? &plan->dynamic_terms[0] : NULL;
}

// Returns true when the complete dynamic byte offset is already materialized
// by dynamic_view_base_value_id. This is only exact when all dynamic terms come
// from the view base and that SSA value contains no extracted static addend.
static inline bool
loom_low_source_memory_access_dynamic_offset_has_materialized_view_base(
    const loom_low_source_memory_access_plan_t* plan) {
  return plan->dynamic_term_count != 0 &&
         plan->dynamic_term_count == plan->dynamic_view_base_term_count &&
         plan->dynamic_view_base_value_id != LOOM_VALUE_ID_INVALID &&
         plan->dynamic_view_base_value_static_byte_offset == 0;
}

// Returns true when |value_id| names a block argument in |module|. Targets use
// this to recognize source roots already materialized by ABI lowering.
static inline bool loom_low_source_memory_value_is_block_argument(
    const loom_module_t* module, loom_value_id_t value_id) {
  if (value_id >= module->values.count) {
    return false;
  }
  return loom_value_is_block_arg(loom_module_value(module, value_id));
}

// Returns true when |term|'s dynamic byte offset is proven to fit in an
// unsigned integer with |bit_count| bits.
static inline bool loom_low_source_memory_dynamic_term_fits_unsigned_bit_count(
    const loom_low_source_memory_dynamic_term_t* term, uint8_t bit_count) {
  return loom_value_facts_fit_unsigned_bit_count(term->byte_facts, bit_count);
}

// Returns facts for the complete dynamic byte offset plus
// |static_byte_offset|. Aggregate view-base facts and exact indexed
// realizations retain relational bounds that cannot be represented
// independently on their canonical terms.
loom_value_facts_t loom_low_source_memory_dynamic_offset_facts(
    const loom_low_source_memory_access_plan_t* plan,
    int64_t static_byte_offset);

// Returns true when the sum of all dynamic byte terms plus
// |static_byte_offset| is proven to fit in an unsigned integer with
// |bit_count| bits.
bool loom_low_source_memory_dynamic_offset_fits_unsigned_bit_count(
    const loom_low_source_memory_access_plan_t* plan,
    int64_t static_byte_offset, uint8_t bit_count);

// Adds a target-selected physical allocation-root offset to |plan|.
// Returns false without changing the plan when the offset cannot be represented
// by the signed static byte-offset field.
bool loom_low_source_memory_access_plan_include_root_byte_offset(
    loom_low_source_memory_access_plan_t* plan, uint64_t root_byte_offset);

// Returns the conservative byte envelope added by vector lanes within a single
// planned memory packet.
bool loom_low_source_memory_access_plan_lane_byte_envelope(
    const loom_low_source_memory_access_plan_t* plan, int64_t* out_begin_offset,
    int64_t* out_end_offset);

// Returns source operation semantics that must survive target-low lowering.
static inline loom_low_memory_access_source_flags_t
loom_low_source_memory_access_plan_source_flags(
    const loom_low_source_memory_access_plan_t* plan) {
  switch (plan->operation_kind) {
    case LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_LOAD:
    case LOOM_LOW_SOURCE_MEMORY_OPERATION_ATOMIC_STORE:
      return LOOM_LOW_MEMORY_ACCESS_SOURCE_FLAG_ATOMIC_OBSERVATION;
    default:
      return 0;
  }
}

// Builds a dependency/scheduling summary from an already selected source
// memory access plan. |out_interval| is caller-owned and may be borrowed by the
// returned summary when interval precision is available.
void loom_low_source_memory_access_plan_make_summary(
    const loom_low_source_memory_access_plan_t* plan,
    loom_low_byte_interval_t* out_interval,
    loom_low_memory_access_summary_t* out_summary);

// Builds a target-independent source memory plan for source memory ops from an
// analyzed function-local view-region table. Logical accesses are decomposed
// through their typed view; physical accesses use their explicit byte offset
// and buffer-reference facts. Planning only performs non-mutating summary
// lookups and never walks source producers.
//
// Returns false when the source op cannot be decomposed into a complete source
// plan. Targets are responsible for checking their own memory spaces, address
// forms, descriptor availability, immediate ranges, and register footprints.
// When non-NULL, |axis_byte_strides| has room for the view's rank entries and
// receives their complete materializable products. The plan borrows this
// caller-owned storage; consumers needing only the origin may pass NULL.
bool loom_low_source_memory_access_plan_build(
    const loom_view_region_table_t* view_regions, const loom_op_t* source_op,
    loom_low_source_memory_axis_byte_stride_t* axis_byte_strides,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic);

// Builds a target-independent source memory plan for an indexed view access.
//
// This is the component-level sibling of vector.load/store planning for source
// ops that are not themselves memory transfers but still name a logical view
// element or vector footprint, such as sanitizer access assertions.
bool loom_low_source_memory_access_plan_build_indexed(
    const loom_view_region_table_t* view_regions,
    loom_low_source_memory_operation_kind_t operation_kind,
    loom_value_id_t view_value_id, loom_value_slice_t dynamic_indices,
    loom_attribute_t static_indices, loom_type_t vector_type,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_low_source_memory_axis_byte_stride_t* axis_byte_strides,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic);

// Builds the complete root-relative address plan for a typed view origin.
//
// Unlike whole-view planning, this describes one logical element at the view
// origin. Dynamic shapes and arbitrary valid strides therefore do not need a
// contiguous-footprint proof. The resulting plan retains every dynamic term
// needed to materialize the view's complete address.
bool loom_low_source_memory_access_plan_build_view_origin(
    const loom_view_region_table_t* view_regions, loom_value_id_t view_value_id,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic);

// Builds a target-independent source memory plan for a whole typed view.
//
// This is the view-payload sibling of vector.load/store planning. It requires
// a compact row-major layout and treats the full static footprint of
// |view_value_id| as one contiguous vector payload. Singleton-axis strides do
// not affect that footprint. Dynamic base terms are preserved from the
// analyzed view-region summary.
// Targets use this for memory-to-memory movement ops such as async
// global-to-workgroup gathers, where the source IR names a view projection
// rather than an indexed vector load.
bool loom_low_source_memory_access_plan_build_view(
    const loom_view_region_table_t* view_regions,
    loom_low_source_memory_operation_kind_t operation_kind,
    loom_value_id_t view_value_id,
    loom_vector_memory_cache_policy_t cache_policy,
    loom_low_source_memory_access_plan_t* out_plan,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic);

// Selects the highest-priority reason retained by source-memory planning.
loom_low_source_memory_rejection_reason_t
loom_low_source_memory_access_rejection_reason(
    loom_low_source_memory_access_rejection_flags_t rejection_bits);

// Returns the stable constraint key for retained source-memory rejection bits.
iree_string_view_t loom_low_source_memory_access_rejection_key(
    loom_low_source_memory_access_rejection_flags_t rejection_bits);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_SOURCE_MEMORY_PLAN_H_
