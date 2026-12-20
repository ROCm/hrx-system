// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Per-value fact table: direct-addressed pooled segments of loom_value_facts_t
// keyed by loom_value_id_t. Arena-allocated. A zero-initialized table is valid
// (empty).
//
// Lookup always succeeds: returns unknown facts for undefined entries
// or out-of-range value IDs. Undefined entries are detected by
// known_divisor == 0 (valid facts always have known_divisor >= 1), so newly
// allocated slots need only zero initialization.
//
// A directory indexes 64-value pages by module-wide SSA ID. Defining a value
// backs its page. Gaps use only directory slots. Explicit reservations back
// every page of the requested interval. Existing numeric pointers stay valid
// across directory growth, scope clearing, and further reservations. Compute
// runs a forward pass over a region tree, calling each op's fact inference
// function to seed initial facts from constants and op semantics.
//
// The table is a reusable component: borrowed by the rewriter for
// canonicalization, owned by pass-scoped storage, and usable standalone for IPO
// or analysis tools.
//
// Typical lifecycle:
//
//   loom_value_fact_table_t table = {0};
//   IREE_RETURN_IF_ERROR(loom_value_fact_table_initialize(
//       &table, arena, value_count));
//   IREE_RETURN_IF_ERROR(loom_value_fact_table_compute(
//       &table, module, function));
//   loom_value_facts_t facts = loom_value_fact_table_lookup(&table, id);

#ifndef LOOM_UTIL_FACT_TABLE_H_
#define LOOM_UTIL_FACT_TABLE_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/facts.h"
#include "loom/ir/ir.h"
#include "loom/ir/type_dependencies.h"
#include "loom/util/fact_extensions.h"
#include "loom/util/fact_identity.h"
#include "loom/util/fact_layout.h"
#include "loom/util/fact_loop_reads.h"
#include "loom/util/fact_origin.h"
#include "loom/util/fact_range.h"
#include "loom/util/fact_select_dependencies.h"

#ifdef __cplusplus
extern "C" {
#endif

static_assert(LOOM_TYPE_COUNT_ <= 32,
              "widen fact-table result type-kind storage");

//===----------------------------------------------------------------------===//
// Fact table
//===----------------------------------------------------------------------===//

typedef struct loom_value_fact_region_entry_t loom_value_fact_region_entry_t;
typedef struct loom_value_fact_region_frame_t loom_value_fact_region_frame_t;
typedef struct loom_value_fact_condition_scratch_t
    loom_value_fact_condition_scratch_t;
typedef struct loom_value_fact_exact_lane_origin_entry_t
    loom_value_fact_exact_lane_origin_entry_t;
typedef struct loom_value_fact_vector_partitions_t
    loom_value_fact_vector_partitions_t;
typedef struct loom_value_fact_integer_relations_t
    loom_value_fact_integer_relations_t;
typedef struct loom_value_fact_integer_casts_t loom_value_fact_integer_casts_t;
typedef struct loom_condition_edge_projection_t
    loom_condition_edge_projection_t;
typedef struct loom_cfg_graph_t loom_cfg_graph_t;
typedef struct loom_target_facts_t loom_target_facts_t;
typedef struct loom_value_fact_loop_replay_t loom_value_fact_loop_replay_t;
typedef struct loom_value_fact_definition_distributions_t
    loom_value_fact_definition_distributions_t;

enum {
  LOOM_VALUE_FACT_SEGMENT_SHIFT = 6,
  LOOM_VALUE_FACT_SEGMENT_CAPACITY = 1 << LOOM_VALUE_FACT_SEGMENT_SHIFT,
  LOOM_VALUE_FACT_SEGMENT_MASK = LOOM_VALUE_FACT_SEGMENT_CAPACITY - 1,
  LOOM_VALUE_FACT_MAX_PAGES = (UINT32_MAX >> LOOM_VALUE_FACT_SEGMENT_SHIFT) + 1,
};

// Independently backed columns of a value-ID page. Each stores 64 entries
// of its declared type. Scope membership of a column is independent of
// numeric facts: an identity source can name an otherwise untouched value.
typedef enum loom_value_fact_column_e {
  LOOM_VALUE_FACT_COLUMN_IDENTITY,
  LOOM_VALUE_FACT_COLUMN_EXACT_SCALAR,
  LOOM_VALUE_FACT_COLUMN_UNIFORM_ELEMENT,
  LOOM_VALUE_FACT_COLUMN_STATIC_LANE,
  LOOM_VALUE_FACT_COLUMN_UNIFORM_SCALE,
  LOOM_VALUE_FACT_COLUMN_CONTEXTUAL_QUERY,
  LOOM_VALUE_FACT_COLUMN_COUNT,
} loom_value_fact_column_t;

// Scope membership and replay state for a reserved or published value-ID page.
typedef struct loom_value_fact_segment_t {
  // One-based absolute number of the next allocated page. Zero ends the list.
  uint32_t next_allocated_page;
  // Bit per column initialized in this scope. Reset together at retirement.
  uint32_t active_columns;
  // Scope membership for entries in this segment.
  uint64_t touched_bits;
  // First value ID of the next touched segment, or INVALID at the tail.
  loom_value_id_t next_touched_segment_id;
  // Conservative membership of scalar-origin and integer-cast endpoints.
  // IDs 32 apart share a bit, so a clear bit excludes both from projection.
  uint32_t numeric_endpoint_bits;
  // Transient publication generations while iterative replay is active.
  uint32_t* replay_generations;
  // Reusable arrays. An inactive column may contain stale scope pointers.
  void* columns[LOOM_VALUE_FACT_COLUMN_COUNT];
} loom_value_fact_segment_t;

// Auxiliary publications can own replay state before numeric facts exist.
// Numeric storage, once present, stays at a stable address until table reset.
typedef struct loom_value_fact_numeric_segment_t {
  // Common prefix for page membership and replay.
  loom_value_fact_segment_t state;
  // Numeric facts addressed by the low bits of the SSA value ID.
  loom_value_facts_t entries[LOOM_VALUE_FACT_SEGMENT_CAPACITY];
} loom_value_fact_numeric_segment_t;

// Each aligned arena allocation leaves the low address bit free. Recording
// the numeric kind in the directory lets lookup select an inline entry
// without first reading the segment header.
typedef uintptr_t loom_value_fact_page_t;
enum { LOOM_VALUE_FACT_PAGE_NUMERIC = 1 };

static inline loom_value_fact_segment_t* loom_value_fact_page_state(
    loom_value_fact_page_t page) {
  return (loom_value_fact_segment_t*)(page &
                                      ~(uintptr_t)LOOM_VALUE_FACT_PAGE_NUMERIC);
}

// Per-analysis context passed to op fact inference callbacks.
struct loom_fact_context_t {
  // Table that owns the value facts and any extension payloads allocated by
  // inference helpers.
  loom_value_fact_table_t* table;

  // Function-like op whose projected region is currently being analyzed. Empty
  // when facts are computed for individual detached ops instead of a full
  // function-like projection.
  loom_func_like_t function;

  // Entry origin for the projected region currently being analyzed.
  // Unknown for detached operations and non-function region analyses.
  loom_value_fact_reference_origin_t reference_origin;

  // Optional immutable target facts for target-sensitive inference. Generic
  // analyses leave this NULL and receive source-level facts. Target-family
  // domains access family-owned data through their checked fact cast.
  const loom_target_facts_t* target_facts;

  // Resolves an authored region target through its owner's symbol-fact cache.
  // The returned immutable facts outlive this populated scope. Missing target
  // definitions or an absent resolver leave an explicitly targeted region
  // unbound. Numeric inference uses the selected environment's domains.
  struct {
    // Owner of the symbol-fact projection cache.
    void* user_data;
    // Projects a verified target reference; only allocation may fail.
    iree_status_t (*fn)(void* user_data, const loom_module_t* module,
                        loom_symbol_ref_t target,
                        const loom_target_facts_t** out_facts);
  } resolve_region_target;

  // Optionally resolves direct-call result facts through an analysis-owned
  // callable summary. Generic scopes leave this empty and retain ordinary
  // type-derived facts at call boundaries. The callback fills every result;
  // unsupported calls return unknown facts rather than inspecting callees.
  struct {
    // Owner of the callable summary cache.
    void* user_data;
    // Imports one verified call's result facts into this fact context.
    iree_status_t (*fn)(void* user_data, loom_fact_context_t* context,
                        const loom_module_t* module, const loom_op_t* op,
                        const loom_value_facts_t* operand_facts,
                        loom_value_facts_t* result_facts);
  } resolve_call_results;

  // Optional type-domain resolver installed by layers that own registered type
  // descriptors. The fact table itself intentionally does not depend on the
  // generated type registry; callers that can map |type| to a descriptor can
  // return descriptor->fact_domain here.
  loom_value_fact_type_domain_resolver_callback_t resolve_type_domain;

  // Optional immutable inference scope supplied by the owning analysis during
  // a complete solve. Refinement changes scratch facts for operand and
  // predicate references, not global facts of values outside the operation.
  struct {
    // Borrowed state that outlives the solve.
    void* user_data;
    // Applies scope constraints to operand facts and returns the corresponding
    // numeric representatives, borrowed until the inference callback returns.
    const loom_value_id_t* (*fn)(void* user_data,
                                 const loom_value_fact_table_t* table,
                                 const loom_op_t* op,
                                 loom_value_facts_t* operand_facts);
    // Refines one additional SSA reference in the same immutable operation
    // scope and returns its numeric representative without changing shared
    // operand scratch or the referenced value's definition-time facts.
    loom_value_id_t (*value_fn)(void* user_data,
                                const loom_value_fact_table_t* table,
                                const loom_op_t* op, loom_value_id_t value,
                                loom_value_facts_t* facts);
    // Rebuilds all cached refinement state visible to |op| while a nested
    // solve's fact-read collector is active. Every dependency must be exposed
    // through table queries. Owners without this exact preparation contract
    // leave it NULL; nested loop solves then retain ordinary recomputation.
    void (*replay_prepare_fn)(void* user_data,
                              const loom_value_fact_table_t* table,
                              const loom_op_t* op);
  } refine_operands;

  // Stack-owned result publication during a complete inference callback.
  // Queries under additional conditions leave this NULL: they can return
  // summaries and intern extension payloads, but cannot publish indexed result
  // origins or update the owning solve's interprocedural observations.
  loom_value_fact_origin_publication_t* publication;
};

// Returns the physical width of one scalar or reference element. Ordinary
// scalar widths are target-independent; index, offset, and opaque reference
// cells require the selected target's representation. Zero means unknown.
uint32_t loom_fact_context_element_bitwidth(const loom_fact_context_t* context,
                                            loom_type_t type);

enum loom_value_fact_region_storage_flag_bits_e {
  LOOM_VALUE_FACT_REGION_STORAGE_FLAG_NONE = 0u,
  // CFG snapshots own compact allocations. Clear the scope before destroying
  // backing table arenas. Ordinary arena-lifetime tables leave this unset.
  LOOM_VALUE_FACT_REGION_STORAGE_FLAG_RECLAIM_CFG = 1u << 0,
};
typedef uint32_t loom_value_fact_region_storage_flags_t;

struct loom_value_fact_table_t {
  // Arena for reusable fact segments, their page directory, and oversized
  // extension storage.
  iree_arena_allocator_t* arena;
  // Arena for pooled extension entries, payloads, hash buckets, and scratch.
  iree_arena_allocator_t* transient_arena;

  // Addressable pages, including empty slots between distant publications.
  loom_value_fact_page_t* segments;
  // Geometrically grown directory containing |segments| and expansion headroom.
  loom_value_fact_page_t* segment_directory;
  // Number of allocated directory slots, including growth headroom.
  iree_host_size_t segment_directory_capacity;
  // Absolute 64-value page number addressed by segments[0].
  uint32_t first_page;
  // Addressable pages, including holes between disjoint publications.
  uint32_t page_count;
  // Highest defined value ID plus one.
  iree_host_size_t count;
  // One-based absolute number of the first allocated page, or zero when empty.
  uint32_t first_allocated_page;
  // First page in the cached contiguous numeric reservation.
  uint32_t reserved_page_begin;
  // Exclusive end of the cached reservation. Zero for an empty table.
  uint32_t reserved_page_end;
  // First value ID of the touched-segment list, or INVALID when empty.
  loom_value_id_t first_touched_segment_id;
  // Number of values with numeric facts or direct-origin storage in the scope,
  // including temporarily undefined entries.
  iree_host_size_t touched_count;
  // Type kinds of results defined in the current scope. Incremental rewrites
  // retain kinds until the scope is cleared, making this a conservative set.
  uint32_t result_type_kind_bits;
  // Context object passed to op-specific fact inference callbacks.
  loom_fact_context_t context;

  // Optional completion consumer installed by the owner of pending inference.
  // Nested summaries report completion within this table's solver traversal.
  // Preview tables can borrow inference context without completing this work.
  struct {
    // Borrowed consumer state, valid while the callback is installed.
    void* user_data;
    // Consumes completed work without modifying source IR or value facts.
    void (*fn)(void* user_data, const loom_op_t* op);
  } summary_computed;

  // Borrowed, synchronous counted-body evaluator. NULL uses ordered traversal.
  // The binding owner restores the previous evaluator after its summary solve.
  struct loom_value_fact_loop_update_t* loop_update;

  // Immutable scope inputs supplied by a surrounding analysis. Independent
  // entry arguments and opaque results consult these on every solve instead
  // of retaining constraints accumulated in their derived rows.
  struct {
    // Source for same-ID imports, including their identities and origins.
    const loom_value_fact_table_t* table;
    // Alternatively, this scope's typed inputs in entry argument order.
    const loom_value_facts_t* arguments;
    // Transient membership bitmap spanning only the selected ID range.
    uint64_t* selected_bits;
    // Module-local word containing the lowest selected ID.
    uint32_t first_word;
    // Number of allocated words in selected_bits.
    uint32_t word_count;
  } seeds;

  // The current numeric solve is replaying a completed traversal without IR
  // edits. Constant results and structural selector dependencies remain valid.
  // Nested solves inherit this state; each solver restores its caller's state.
  bool replaying;

  // Facts derived under path conditions require whole-scope invalidation after
  // edits. The incremental rewriter cannot maintain their guard dependencies.
  bool has_conditioned_results;

  // At least one structured region entry has Boolean branch semantics.
  bool has_boolean_branch_regions;

  // This fact scope has published at least one counted-loop domain.
  bool has_counted_loop_domains;

  // A numeric endpoint was published outside the touched segment domain.
  // Presence queries remain conservative until the next populated scope.
  bool has_unindexed_numeric_endpoint;

  // Extension entries bypassed the block pool and persist across scopes.
  bool has_persistent_extension_entries;

  // Structured region entries with visible projected integer relations.
  uint32_t condition_integer_projection_count;

  // Union of active page columns. Unused families skip the directory lookup.
  uint32_t active_columns;

  // Signed relations carried by scoped SSA aliases, including sparse interior
  // literal exclusions that scalar interval facts cannot represent. All
  // storage is allocated lazily in the transient arena; scopes without
  // retained relations leave this NULL.
  loom_value_fact_integer_relations_t* integer_relations;

  // Sparse interpretations for conversions that can change numeric value.
  // Allocated only when inferred and released with the populated scope.
  loom_value_fact_integer_casts_t* integer_casts;

  // Stronger per-execution uniformity, retained independently of global facts.
  // Allocated only when temporal projection weakens a result's distribution.
  loom_value_fact_definition_distributions_t* definition_distributions;

  // Region execution context and optional CFG structure retained by the fact
  // owner. Entries and buckets have transient scope lifetime.
  struct {
    // Hash buckets containing collision chains keyed by region address.
    loom_value_fact_region_entry_t** buckets;
    // Power-of-two hash bucket count.
    iree_host_size_t bucket_count;
    // Number of analyzed regions.
    iree_host_size_t count;
    // Number of published CFG snapshots, used to skip CFG-only rewrite work.
    iree_host_size_t cfg_count;
    // This scope has computed structured loop or branch summaries. Retained
    // until scope reset, including after rewrites remove the original owners.
    bool has_structured_summaries;
    // True after encountering an independent execution target. Ordinary
    // function inference bypasses per-operation region target lookup.
    bool has_independent_targets;
    // Allocation lifetime selected by the table owner before inference.
    loom_value_fact_region_storage_flags_t storage_flags;
  } regions;

  // Interned fact extension payloads. Extension IDs stored in
  // loom_value_facts_t are one-based indexes into entries and are only valid
  // for this table/context.
  struct {
    // Extension entries indexed by one-based extension ID minus one. Only
    // entries below count are valid in the current scope.
    loom_value_fact_extension_entry_t* entries;
    // Allocated extension entry count.
    iree_host_size_t capacity;
    // Defined extension entry count.
    iree_host_size_t count;
    // Hash buckets storing one-based extension IDs, or zero for empty buckets.
    loom_value_fact_extension_id_t* buckets;
    // Allocated hash bucket count.
    iree_host_size_t bucket_count;
  } extensions;

  // Exact logical-lane value origins keyed by aggregate value ID. This is
  // separate from static lane origins because provenance may cross a lossy
  // conversion while the nearest exact numeric origin stops at that
  // conversion. Sparse storage makes the cost proportional to known exact
  // origins instead of the highest module-wide value ID.
  struct {
    // Sparse entries sorted by aggregate value ID.
    loom_value_fact_exact_lane_origin_entry_t* entries;
    // Retained slots in the scope, including withdrawn proofs.
    iree_host_size_t count;
    // Allocated sparse entry count retained across populated scopes.
    iree_host_size_t capacity;
  } exact_lane_origins;

  // Contextual query columns hold one-based indexes into these descriptors.
  struct {
    // SSA anchors in descriptor order for target-condition evaluation.
    loom_value_id_t* value_ids;
    // Allocated anchor count, retained independently across failed growth.
    iree_host_size_t value_capacity;
    // One descriptor per retained value; ANY marks a withdrawn proof.
    loom_value_fact_contextual_query_origin_t* origins;
    // Number of populated sparse origins in the current scope.
    iree_host_size_t origin_count;
    // Allocated sparse origin entry count.
    iree_host_size_t origin_capacity;
  } contextual_query_origins;

  // Scope-local physical-layout provenance. Allocated only when an exact SSA
  // layout recipe or storage-schema identity must survive local inference;
  // separate from numeric extensions that cross call scopes.
  loom_value_fact_layout_origins_t* layout_origins;

  // Scope-local exact vector partitions indexed by logical vector value ID.
  loom_value_fact_vector_partitions_t* vector_partitions;

  // Canonical transitive select conditions keyed by SSA value ID. Both the
  // set storage and root pages have populated-scope lifetime and are absent
  // for scopes with no value-selecting operations.
  struct {
    // Canonical set storage allocated on the first nonempty dependency.
    loom_value_set_index_t* index;
    // Sparse root pages; NULL entries represent empty ranges of SSA IDs.
    loom_value_fact_select_dependency_page_t** pages;
    // Allocated page pointer count, or zero before the first publication.
    iree_host_size_t page_capacity;
  } select_dependencies;

  // Exact identities carrying authored or inherited relations awaiting
  // path-local fact transport.
  // The pointer array is allocated only when such an identity is discovered.
  struct {
    // Operations observed exact during scope population or incremental change.
    loom_op_t** ops;
    // Number of pending observations. Cyclic solves may repeat an operation.
    iree_host_size_t count;
    // Allocated operation pointer count.
    iree_host_size_t capacity;
  } exact_relations;

  // Reusable scratch buffers for fact inference calls. Allocated on first use,
  // grown only when an evaluation needs more slots. Old buffers are
  // abandoned in the arena and freed in bulk with the arena.
  struct {
    // Fact scratch buffer state.
    struct {
      // Scratch fact values used for operand and result fact arrays.
      loom_value_facts_t* values;
      // Allocated fact scratch entry count.
      iree_host_size_t capacity;
    } facts;
    // Continuations shared by lexical traversals and reentrant loop solvers.
    struct {
      // Active nested frames; each traversal keeps its root on the native
      // stack.
      loom_value_fact_region_frame_t* values;
      // Live prefix reserved across all suspended and current traversals.
      iree_host_size_t count;
      // Allocated frame count, reused until the scope is cleared.
      iree_host_size_t capacity;
    } regions;
    // Family publication marks for the current ordinary operation.
    struct {
      // One family bitset per result ordinal, reused between operations.
      uint8_t* values;
      // Allocated result count, grown only for larger operations.
      iree_host_size_t capacity;
    } origins;
    // Value ID scratch buffer state.
    struct {
      // Scratch value IDs used by transforms that materialize replacements.
      loom_value_id_t* values;
      // Allocated value ID scratch entry count.
      iree_host_size_t capacity;
    } value_ids;
    // Exact vector-partition component scratch buffer state.
    struct {
      // Scratch components populated by structural fact producers.
      struct loom_value_fact_vector_partition_component_t* values;
      // Allocated component scratch entry count.
      iree_host_size_t capacity;
    } vector_partition_components;
    // Reusable alias-ordinal index used by predicate and relation publication.
    struct {
      // Hash buckets of one-based alias ordinals; all zero outside a map lease.
      uint16_t* buckets;
      // Allocated bucket count, grown geometrically with alias cardinality.
      iree_host_size_t capacity;
    } alias_ordinals;
    // Definition ownership reused across sequential structured-loop solves.
    struct {
      // Packed root generation and nearest-loop ordinal by value ID.
      loom_value_fact_loop_owner_t* entries;
      // Value-ID range covered by entries, retained for the populated scope.
      loom_value_fact_range_t range;
      // Nonzero generation assigned to the most recently indexed root.
      uint32_t generation;
    } loop_owners;
    // Lazily allocated query scratch for condition-loop edge projections.
    loom_value_fact_condition_scratch_t* condition;
  } scratch;
  // Fact publication tracking, activated lazily by iterative solvers.
  struct {
    // Stack-owned outer/nested solve boundary; NULL outside loop inference.
    loom_value_fact_loop_replay_t* loop;
    // Active dependency collector; NULL for flat loops and snapshot comparison.
    loom_value_fact_loop_reads_t* reads;
    // Even publication serial, or zero when tracking is inactive. Wraparound
    // expires every evaluation before the serial restarts.
    uint32_t generation;
  } replay;
#ifndef NDEBUG
  // Diagnostics for retained coherent observations; absent in release builds.
  struct {
    // Current semantic mutation batch or populated scope generation.
    uint64_t generation;
    // Queued equations have not completed publication.
    bool pending;
  } observation;
#endif
};

// Initializes the table with the given arena and pre-allocates enough pooled
// segments for |initial_capacity| values. All entries are zero-initialized
// (known_divisor == 0 means undefined). The arena is stored and used for
// subsequent reusable segment growth, extension payloads, and scratch buffers.
iree_status_t loom_value_fact_table_initialize(
    loom_value_fact_table_t* table, iree_arena_allocator_t* arena,
    iree_host_size_t initial_capacity);

// Initializes the table using separate arenas for persistent direct-address
// segments and transient scope-local payloads. Use this when reusing one table
// across multiple populated scopes: clear touched entries, reset the transient
// arena, and keep the fact segments live.
iree_status_t loom_value_fact_table_initialize_with_arenas(
    loom_value_fact_table_t* table, iree_arena_allocator_t* arena,
    iree_arena_allocator_t* transient_arena, iree_host_size_t initial_capacity);

// Reserves entries for |range|, preserving defined facts and touched
// membership. Empty ranges allocate nothing. Missing segment payloads are
// allocated exactly once, while their pointer directory grows geometrically.
// An empty table rounds the requested range to segment boundaries and omits
// preceding module values. Does not populate entries.
iree_status_t loom_value_fact_table_reserve_range(
    loom_value_fact_table_t* table, loom_value_fact_range_t range);

// Reserves entries for [0, |minimum_capacity|), preserving defined facts and
// touched membership. A contiguous zero-based reservation doubles until it
// covers the minimum. Only missing segments are allocated; numeric entries are
// never copied. An empty table starts at the requested minimum rounded to a
// segment boundary. Does not populate entries.
iree_status_t loom_value_fact_table_reserve(loom_value_fact_table_t* table,
                                            iree_host_size_t minimum_capacity);

// Clears facts populated in the current scope and forgets transient extension
// payload, hash, and scratch state. Callers that provided a separate transient
// arena should reset that arena after this call. Direct-address segments and
// oversized extension entries remain allocated for reuse.
void loom_value_fact_table_clear_scope(loom_value_fact_table_t* table);

// Retains unique scope membership without defining numeric facts. Direct-origin
// setters use this so withdrawal and republication cannot duplicate cleanup
// work.
iree_status_t loom_value_fact_table_touch(loom_value_fact_table_t* table,
                                          loom_value_id_t value_id);

// Allocation-free cursor over the values retained in a populated fact scope.
// Values appear exactly once in deterministic but unspecified order. Updating
// facts or origins for existing members is permitted; changing scope membership
// or clearing the table invalidates an active cursor.
typedef struct loom_value_fact_scope_iterator_t {
  // Table whose touched-segment list is being traversed.
  const loom_value_fact_table_t* table;
  // First value ID of the current segment, or INVALID after exhaustion.
  loom_value_id_t segment_value_id;
  // Values in the current segment that have not yet been returned.
  uint64_t remaining_bits;
} loom_value_fact_scope_iterator_t;

// Begins iterating values retained in |table|. A NULL or empty table produces
// an empty range.
void loom_value_fact_table_scope_begin(
    const loom_value_fact_table_t* table,
    loom_value_fact_scope_iterator_t* out_iterator);

// Returns the next retained value or INVALID at the end of the range.
loom_value_id_t loom_value_fact_scope_next(
    loom_value_fact_scope_iterator_t* iterator);

// Retains a dependency in a preallocated active collector. Reads allocate
// nothing; their owning solve publishes complete snapshots at completion.
// Keep this bookkeeping out of the many inlined numeric query callsites.
static inline void loom_value_fact_table_record_read(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  if (table && table->replay.reads) {
    loom_value_fact_loop_record_read(table->replay.reads, value_id);
  }
}

// Returns the directory entry for a value, or zero for an unallocated page.
static inline loom_value_fact_page_t loom_value_fact_table_find_page(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  const uint32_t index =
      (value_id >> LOOM_VALUE_FACT_SEGMENT_SHIFT) - table->first_page;
  return index < table->page_count ? table->segments[index] : 0;
}

// Returns whether the scope has used this family of auxiliary facts.
static inline bool loom_value_fact_table_has_column(
    const loom_value_fact_table_t* table, loom_value_fact_column_t column) {
  return (table->active_columns & (1u << column)) != 0;
}

// Column storage is stable even when a header-only page gains numeric
// entries. Access entries only while the column is active in this scope.
static inline void* loom_value_fact_table_find_column(
    const loom_value_fact_table_t* table, loom_value_id_t value_id,
    loom_value_fact_column_t column) {
  if (!loom_value_fact_table_has_column(table, column)) {
    return NULL;
  }
  const loom_value_fact_segment_t* segment = loom_value_fact_page_state(
      loom_value_fact_table_find_page(table, value_id));
  return segment && (segment->active_columns & (1u << column))
             ? segment->columns[column]
             : NULL;
}

// Materializes one column for the value's page. Origin publications retain
// scope membership. Identity sources leave numeric membership unchanged.
iree_status_t loom_value_fact_table_acquire_column(
    loom_value_fact_table_t* table, loom_value_id_t value_id,
    loom_value_fact_column_t column, void** out_entries);

// Publication token before representative redirection. Only declared
// identity operations publish tokens. Equal numeric facts are independent.
static inline loom_value_fact_identity_t* loom_value_fact_identity_lookup(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  loom_value_fact_identity_t* const* entries =
      (loom_value_fact_identity_t* const*)loom_value_fact_table_find_column(
          table, value_id, LOOM_VALUE_FACT_COLUMN_IDENTITY);
  return entries ? entries[value_id & LOOM_VALUE_FACT_SEGMENT_MASK] : NULL;
}

// Returns a stable numeric slot, or NULL when the page has no numeric storage.
// This does not record a dependency read.
static inline const loom_value_facts_t* loom_value_fact_table_find_entry(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  const loom_value_fact_page_t page =
      loom_value_fact_table_find_page(table, value_id);
  if (!(page & LOOM_VALUE_FACT_PAGE_NUMERIC)) {
    return NULL;
  }
  const loom_value_fact_numeric_segment_t* segment =
      (const loom_value_fact_numeric_segment_t*)(page -
                                                 LOOM_VALUE_FACT_PAGE_NUMERIC);
  return &segment->entries[value_id & LOOM_VALUE_FACT_SEGMENT_MASK];
}

// Returns zero for values without publications or evaluations in this scope.
// Callers only use this while replay tracking is active.
static inline uint32_t loom_value_fact_table_replay_generation(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  const loom_value_fact_segment_t* state = loom_value_fact_page_state(
      loom_value_fact_table_find_page(table, value_id));
  if (!state) {
    return 0;
  }
  return state->replay_generations[value_id & LOOM_VALUE_FACT_SEGMENT_MASK];
}

// Sets a replay generation for an entry in the allocated range. Replay
// tracking must be active, which guarantees transient generation storage.
static inline void loom_value_fact_table_set_replay_generation(
    loom_value_fact_table_t* table, loom_value_id_t value_id,
    uint32_t generation) {
  const uint32_t index =
      (value_id >> LOOM_VALUE_FACT_SEGMENT_SHIFT) - table->first_page;
  loom_value_fact_page_state(table->segments[index])
      ->replay_generations[value_id & LOOM_VALUE_FACT_SEGMENT_MASK] =
      generation;
}

// Returns true when |value_id| has explicitly defined facts in |table|.
static inline bool loom_value_fact_table_has_entry(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  loom_value_fact_table_record_read(table, value_id);
  const loom_value_facts_t* entry =
      loom_value_fact_table_find_entry(table, value_id);
  return entry && entry->known_divisor != 0;
}

// Looks up defined facts for a value in O(1). Returns false for undefined or
// out-of-range value IDs without writing |out_facts|.
static inline bool loom_value_fact_table_try_lookup(
    const loom_value_fact_table_t* table, loom_value_id_t value_id,
    loom_value_facts_t* out_facts) {
  loom_value_fact_table_record_read(table, value_id);
  const loom_value_facts_t* entry =
      loom_value_fact_table_find_entry(table, value_id);
  if (!entry || entry->known_divisor == 0) {
    return false;
  }
  *out_facts = *entry;
  return true;
}

// Looks up facts for a value. Returns unknown facts if the value ID is out of
// range or the entry is undefined.
static inline loom_value_facts_t loom_value_fact_table_lookup(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  loom_value_fact_table_record_read(table, value_id);
  const loom_value_facts_t* entry =
      loom_value_fact_table_find_entry(table, value_id);
  if (!entry || entry->known_divisor == 0) {
    return loom_value_facts_unknown();
  }
  return *entry;
}

// Whether the buffer or view names immutable storage, including a choice
// among different constant allocations.
static inline bool loom_value_fact_table_reference_is_immutable(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  return loom_value_facts_reference_memory_space(
             &table->context, loom_value_fact_table_lookup(table, value_id)) ==
         LOOM_VALUE_FACT_MEMORY_SPACE_CONSTANT;
}

// Returns a retained per-execution uniform scope, or NONE when unavailable.
loom_value_fact_uniform_scope_t loom_value_fact_table_definition_uniform_scope(
    const loom_value_fact_table_t* table, loom_value_id_t value_id);

// Publishes one result's complete per-execution proof. NONE withdraws it.
iree_status_t loom_value_fact_table_define_uniform_scope(
    loom_value_fact_table_t* table, loom_value_id_t value_id,
    loom_value_fact_uniform_scope_t scope);

// Projects distribution at a particular observation while preserving numeric
// facts. The ordinary value-only lookup remains valid for every observation.
// The verified SSA value must be visible at observer. Stronger proofs apply
// inside the definition's block or natural loop, without crossing loop exits.
// Cross-region and irreducible cross-block observations retain global facts.
loom_value_facts_t loom_value_fact_table_lookup_at(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_id_t value_id, const loom_op_t* observer);

// Resolves a referenced value in the active inference operation's scope.
// Returns its numeric representative and writes the scoped numeric facts.
// Outside a complete inference publication this is a definition-time lookup.
// Numeric representatives may have different types; they are not SSA rewrites.
loom_value_id_t loom_value_fact_table_lookup_inference_value(
    const loom_value_fact_table_t* table, loom_value_id_t value,
    loom_value_facts_t* out_facts);

// Returns a shaped type's maximum element count from its static dimensions and
// indexed dynamic-extent facts. UINT64_MAX denotes an unavailable or
// overflowing bound. Work is bounded by the type's rank and allocates no
// storage.
uint64_t loom_value_fact_table_maximum_element_count(
    const loom_value_fact_table_t* table, loom_type_t type);

// Returns true for a shared retained identity or equal exact integer values.
// Callers establish compatible types and interpretation; this is value
// identity, not ordered floating-point equality (an identical NaN remains
// unordered). Equal ranges do not prove runtime equality. A NULL table permits
// raw SSA identity alone; invalid value IDs never compare equal. The query is
// indexed and does not change either value's refined facts.
bool loom_value_fact_table_values_equal(const loom_value_fact_table_t* table,
                                        loom_value_id_t lhs,
                                        loom_value_id_t rhs);

// Returns the CFG graph built while computing facts for |region|, or NULL when
// the region was not part of the populated fact scope. The returned graph is
// borrowed from |table| and remains valid until the scope is cleared or the
// owning rewriter replaces or withdraws the region's structural snapshot.
const loom_cfg_graph_t* loom_value_fact_table_lookup_cfg_graph(
    const loom_value_fact_table_t* table, const loom_region_t* region);

// Returns the operation retained when this region's context was established.
loom_op_t* loom_value_fact_table_region_parent(
    const loom_value_fact_table_t* table, const loom_region_t* region);

// Refines |facts| to the canonical domain retained for |value_id|. This
// includes its scalar type range and any same-block shaped extent constraint.
loom_value_facts_t loom_value_fact_table_refine_definition_domain(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_value_facts_t facts);

// Rebuilds independent entry arguments from immutable inputs and contracts.
iree_status_t loom_value_fact_table_refresh_entry_args(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_block_t* block, loom_op_t* parent_op);

// Publishes the temporal distribution and repetition inherited from enclosing
// control flow. |may_repeat| includes structured loops and enclosing CFG
// cycles. The region traversal owns this transitive context; nested regions
// import their parent block's scope before computing any child facts.
iree_status_t loom_value_fact_table_set_region_temporal_scope(
    loom_value_fact_table_t* table, const loom_region_t* region,
    loom_op_t* parent_op, loom_value_facts_t scope, bool may_repeat);

// Returns inherited temporal context met with this block's execution scope
// when it belongs to a CFG cycle. This bounds facts for operations whose
// results can differ between dynamic executions. Missing context is unknown;
// a detached op cannot establish uniformity across unknown enclosing cycles.
loom_value_facts_t loom_value_fact_table_block_temporal_scope(
    const loom_value_fact_table_t* table, const loom_block_t* block);

// Returns whether a block may execute more than once per function invocation.
// Consumes retained enclosing repetition and the block's own CFG component.
// Missing context cannot prove single execution and returns true.
bool loom_value_fact_table_block_may_repeat(
    const loom_value_fact_table_t* table, const loom_block_t* block);

// Publishes the root context before a region solve. The caller supplies the
// enclosing target through context.target_facts; an independent target on
// |parent_op|'s region descriptor takes precedence.
iree_status_t loom_value_fact_table_seed_root_target_scope(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_region_t* region, const loom_op_t* parent_op);

// Resolves direct child region targets once at their owning operation. Ordinary
// structured regions inherit the operation's retained context; independently
// executing regions use an explicit target or inherit the enclosing target
// when their target attribute is absent. Effects in the region may address
// resources of the full deployment. Outlining projects the contract for
// executable worker code separately.
iree_status_t loom_value_fact_table_seed_nested_target_scopes(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op);

// Returns the retained execution target of |block|. This lookup never walks
// ancestors. Unregistered blocks in a mixed-target solve have no target facts.
const loom_target_facts_t* loom_value_fact_table_block_target_facts(
    const loom_value_fact_table_t* table, const loom_block_t* block);

// Publishes condition facts and their SSA mapping onto |region| arguments. The
// projection must use the table's transient arena and remains producer-owned.
// Recomputing a structured summary updates it in place.
iree_status_t loom_value_fact_table_set_region_condition_projection(
    loom_value_fact_table_t* table, const loom_region_t* region,
    loom_condition_edge_projection_t* projection);

// Retains the Boolean selector truth established upon entry to |region|.
// Repeated publication of the same immutable interface role is idempotent.
iree_status_t loom_value_fact_table_set_region_branch_truth(
    loom_value_fact_table_t* table, const loom_region_t* region,
    loom_region_branch_truth_t truth);

// Returns the Boolean selector truth established upon entry to |region|.
loom_region_branch_truth_t loom_value_fact_table_lookup_region_branch_truth(
    const loom_value_fact_table_t* table, const loom_region_t* region);

// Publishes the choice on the first region's existing execution context.
// LOOM_REGION_INDEX_NONE means the decision is dynamic or has no declared
// arm mapping. Publishing it withdraws any previously proved choice.
uint8_t loom_value_fact_table_publish_branch_selection(
    loom_value_fact_table_t* table, loom_region_branch_t branch,
    loom_value_facts_t selector);

// Returns the published choice for a branch with a required first region,
// or LOOM_REGION_INDEX_NONE without a proof. Selecting an absent optional
// arm proves that the branch executes no operations.
uint8_t loom_value_fact_table_lookup_branch_selection(
    const loom_value_fact_table_t* table, const loom_op_t* op);

// Returns retained condition-projection storage for |region|, or NULL when no
// condition facts have been established. Recomputing a condition may leave the
// projection empty so later rewrites can reuse its capacity.
const loom_condition_edge_projection_t*
loom_value_fact_table_lookup_region_condition_projection(
    const loom_value_fact_table_t* table, const loom_region_t* region);

// Borrows the counted induction ID when its body has a single possible
// induction value. The body's relations still hold if all uses fold away.
const loom_value_id_t* loom_value_fact_table_lookup_constant_induction(
    const loom_value_fact_table_t* table, const loom_region_t* region);

// Returns mutable retained condition-projection storage for an owning fact
// producer. Consumers query the const view above.
loom_condition_edge_projection_t*
loom_value_fact_table_lookup_mutable_region_condition_projection(
    loom_value_fact_table_t* table, const loom_region_t* region);

// Receives a borrowed graph from a populated fact scope. The callback must not
// mutate that scope or its graphs; any retained pointer has the same lifetime
// as lookup_cfg_graph. A failing callback terminates enumeration.
typedef struct loom_value_fact_cfg_graph_callback_t {
  // Callback state borrowed for the duration of enumeration.
  void* user_data;
  // Invoked once for each currently published graph, in unspecified order.
  iree_status_t (*fn)(void* user_data, const loom_cfg_graph_t* graph);
} loom_value_fact_cfg_graph_callback_t;

// Enumerates existing graph snapshots without walking IR or constructing
// graphs. Withdrawn snapshots are omitted. An empty scope invokes no callbacks.
iree_status_t loom_value_fact_table_enumerate_cfg_graphs(
    const loom_value_fact_table_t* table,
    loom_value_fact_cfg_graph_callback_t callback);

// Defines (or updates) facts for a value, growing the table if needed.
iree_status_t loom_value_fact_table_define(loom_value_fact_table_t* table,
                                           loom_value_id_t value_id,
                                           loom_value_facts_t facts);

// Returns a populated value to the not-yet-computed state during a cyclic
// update without removing its scope membership or allocating another record.
void loom_value_fact_table_undefine(loom_value_fact_table_t* table,
                                    loom_value_id_t value_id);

// Returns true when the populated scope has defined a result of |type_kind|.
static inline bool loom_value_fact_table_has_result_type_kind(
    const loom_value_fact_table_t* table, loom_type_kind_t type_kind) {
  return table != NULL && iree_any_bit_set(table->result_type_kind_bits,
                                           UINT32_C(1) << type_kind);
}

// Returns the canonical SSA identity retained for |value_id|, or |value_id|
// itself when the table is NULL or no identity has been established. This is
// read-only indexed lookup through O(log publications) representative links,
// not an IR traversal. Unmerged publications have no links to follow.
// Replacement preserves live representatives before deferred numeric inference.
static inline loom_value_id_t loom_value_fact_table_query_identity(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  loom_value_fact_table_record_read(table, value_id);
  if (!table) {
    return value_id;
  }
  loom_value_fact_identity_t* identity =
      loom_value_fact_identity_lookup(table, value_id);
  if (!identity) {
    return value_id;
  }
  const loom_value_id_t representative =
      loom_value_fact_identity_root(identity)->representative;
  return representative != LOOM_VALUE_ID_INVALID ? representative : value_id;
}

// Returns the retained numeric representative, independently of storage type.
// Producers flatten exact origins; lookup follows at most one numeric link.
// Same-type SSA identity remains a separate representation contract.
static inline loom_value_id_t loom_value_fact_table_query_numeric_identity(
    const loom_value_fact_table_t* table, loom_value_id_t value_id) {
  value_id = loom_value_fact_table_query_identity(table, value_id);
  if (!table) {
    return value_id;
  }
  const loom_value_id_t* entries =
      (const loom_value_id_t*)loom_value_fact_table_find_column(
          table, value_id, LOOM_VALUE_FACT_COLUMN_EXACT_SCALAR);
  if (!entries) {
    return value_id;
  }
  const loom_value_id_t source =
      entries[value_id & LOOM_VALUE_FACT_SEGMENT_MASK];
  return source == LOOM_VALUE_ID_INVALID
             ? value_id
             : loom_value_fact_table_query_identity(table, source);
}

// Records an endpoint of a nontrivial numeric interpretation. Publications
// are monotonic within the scope: withdrawing a proof needs no index update.
void loom_value_fact_table_record_numeric_endpoint(
    loom_value_fact_table_t* table, loom_value_id_t value_id);

// Whether another value may represent this integer relation endpoint through
// a declared identity, an exact scalar origin, or an integer cast. A negative
// result leaves only direct uses. A positive result requires the ordinary
// interpretation queries. This summary is for use discovery between solves.
bool loom_value_fact_table_may_project_integer_endpoint(
    const loom_value_fact_table_t* table, loom_value_id_t value_id);

// Returns true when exact relation-bearing identities await consumption.
static inline bool loom_value_fact_table_has_pending_exact_relations(
    const loom_value_fact_table_t* table) {
  return table && table->exact_relations.count > 0;
}

// Returns exact identity operations with authored predicates on dynamic values
// or retained counterpart relations. The borrowed observation array may contain
// the same operation more than once after a cyclic solve and remains valid
// until the transient fact arena is reset. No storage is allocated when empty.
void loom_value_fact_table_pending_exact_relations(
    const loom_value_fact_table_t* table, loom_op_t* const** out_ops,
    iree_host_size_t* out_op_count);

// Marks every currently pending exact-relation observation as consumed. The
// pointer storage remains available for later incremental observations.
void loom_value_fact_table_clear_pending_exact_relations(
    loom_value_fact_table_t* table);

// Borrowed subset of a fact table. The table and value IDs must remain valid
// while the view is consumed. Value IDs are unique and may name unset entries.
typedef struct loom_value_fact_table_view_t {
  // Source table owning the facts and their extension payloads.
  const loom_value_fact_table_t* table;
  // Module-local value IDs selected by the producer of this scope.
  const loom_value_id_t* value_ids;
  // Number of entries in value_ids.
  iree_host_size_t value_count;
} loom_value_fact_table_view_t;

// Clones the defined entries selected by |source|, with their identities and
// origins, into |target| using the same value IDs. When |module| is provided,
// extension payloads use the type-owned domain implied by each value ID.
// Undefined entries remain unset in |target| so normal block-argument and op
// fact seeding can fill them.
iree_status_t loom_value_fact_table_clone_values(
    loom_value_fact_table_t* target, loom_value_fact_table_view_t source,
    const loom_module_t* module);

// Imports selected inputs and retains their immutable source for entry
// arguments and opaque result inference. Unlike an ordinary clone, this
// preserves external inputs when subsequent solves replace their derived facts.
// The source and selected facts remain valid and unchanged until target's
// scope is cleared. Changing a seeded value's meaning requires rebuilding the
// scope. Ordinary semantic-preserving rewrites and type refinement retain the
// input contract.
iree_status_t loom_value_fact_table_seed_values(
    loom_value_fact_table_t* target, loom_value_fact_table_view_t source,
    const loom_module_t* module);

// Seeds an immutable callee entry with already imported argument facts.
// |arguments| shares |table|'s extension IDs and remains valid in formal
// argument order until the scope is cleared. SSA identities and predicates
// in the caller's namespace do not cross this boundary.
iree_status_t loom_value_fact_table_seed_arguments(
    loom_value_fact_table_t* table, const loom_value_id_t* formals,
    const loom_value_facts_t* arguments, uint16_t count);

// Returns whether an enclosing analysis supplies the value's complete input
// facts. A supplied full domain is distinct from an unseeded input whose native
// domain still has to be established by the local entry owner.
static inline bool loom_value_fact_table_has_seed(
    const loom_value_fact_table_t* table, loom_value_id_t value) {
  const uint32_t word = value / 64 - table->seeds.first_word;
  return word < table->seeds.word_count && (table->seeds.selected_bits[word] &
                                            (UINT64_C(1) << (value % 64))) != 0;
}

// Propagates SSA identities and retained materialization and contextual origins
// through declared value-alias and fact-identity operations. Numeric facts are
// computed separately. Identity changes set |inout_changed| when non-NULL
// without clearing changes already reported by numeric inference.
iree_status_t loom_value_fact_table_propagate_origins(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, bool* inout_changed);

// Computes facts for a single op. Ordinary ops call their vtable fact inference
// function; LoopLike and RegionBranch ops visit their nested regions and
// summarize the values returned to the parent results. Ops without either form
// of fact inference derive result facts only from their types. Scalar integer
// results retain their type's numeric domain even when inference is unknown.
iree_status_t loom_value_fact_table_compute_op(loom_value_fact_table_t* table,
                                               const loom_module_t* module,
                                               const loom_op_t* op);

// Activates numeric and auxiliary change tracking for the current fact scope.
// Iterative solvers call this before their first traversal; nested solves share
// the publication serial. clear_scope releases the transient column. This does
// not enter immutable replay: the solver owns table->replaying separately.
iree_status_t loom_value_fact_table_enable_replay_generations(
    loom_value_fact_table_t* table);

// Publishes a changed fact for an already touched value or a retained
// per-execution definition proof.
// A complete inference establishes the result's evaluation watermark later.
// Inactive replay tracking costs no storage and needs no serial update.
void loom_value_fact_table_publish_change(loom_value_fact_table_t* table,
                                          loom_value_id_t value_id);

// Computes facts for a single op and reports whether any result facts changed
// relative to the table's previous entries.
iree_status_t loom_value_fact_table_compute_op_and_report(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, bool* out_changed);

// Publishes an op's results using maintained nested-region facts. RegionBranch
// ops publish the decision and summarize reachable yields without reevaluating
// their bodies. LoopLike ops solve feedback. Callers establish direct inputs
// and nested execution context first. Ordinary ops compute all result facts.
iree_status_t loom_value_fact_table_compute_op_summary(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, bool* out_changed);

// Independently maintained parts of a value publication.
enum loom_value_fact_component_bits_e {
  // Inferred facts, including origins, identities, relations and distribution.
  LOOM_VALUE_FACT_COMPONENT_INFERRED = 1u << 0,
  // Structural set of scalar selectors controlling the value.
  LOOM_VALUE_FACT_COMPONENT_SELECTORS = 1u << 1,
  LOOM_VALUE_FACT_COMPONENT_ALL =
      LOOM_VALUE_FACT_COMPONENT_INFERRED | LOOM_VALUE_FACT_COMPONENT_SELECTORS,
};
typedef uint8_t loom_value_fact_components_t;

// A scope's operand refinement can read values outside the declared operands.
static inline bool loom_value_fact_table_infers_from_operands(
    const loom_value_fact_table_t* table, const loom_op_vtable_t* vtable) {
  return vtable &&
         (vtable->vtable_flags & LOOM_OP_VTABLE_FACTS_FROM_OPERANDS) &&
         !table->context.refine_operands.fn;
}

// Refreshes |components| of an existing op summary and reports the union of
// changes across its results. An omitted component must still be current.
iree_status_t loom_value_fact_table_update_op_summary(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, loom_value_fact_components_t components,
    loom_value_fact_components_t* out_changed);

// Computes nested regions using the already established function context.
// Acyclic lexical descent retains continuations in transient storage. LoopLike
// and CFG summaries own the iterative solves for their regions.
iree_status_t loom_value_fact_table_compute_region_tree(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_region_t* region, loom_op_t* parent_op);

// Applies each result's indexed type-extent constraints before publishing its
// facts. Missing result facts are unknown. Only final changes are reported to
// the rewrite owner; other definitions are never modified by publication.
iree_status_t loom_value_fact_table_define_results(
    loom_value_fact_table_t* table, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* result_facts,
    uint16_t result_count, bool* out_changed);

// Seeds the table by running a forward pass over |region| and its nested
// regions. |function| supplies the logical function context for op fact
// inference, and may be empty for detached regions. |parent_op| is the op that
// owns |region|; it is used to seed entry-block argument facts such as loop IV
// ranges. Visits ops in dominance order so operand facts are available before
// use. Unconstrained index entry parameters have the selected target's signed
// native domain, or the source domain without a target. Declared preconditions,
// imported facts, computed values, and internal block arguments retain their
// producer-established domains. Offset and fixed-width parameters retain their
// source domains. Independent entry arguments are rebuilt from immutable
// imported inputs, declaration projections, and current IR contracts on each
// solve. Use seed_values or seed_arguments for external inputs. define and
// clone_values publish derived facts that inference may replace.
iree_status_t loom_value_fact_table_compute_region(
    loom_value_fact_table_t* table, const loom_module_t* module,
    loom_func_like_t function, loom_region_t* region, loom_op_t* parent_op);

// Seeds the table by running a forward pass over |function|'s root regions and
// nested regions. Non-body root regions are analyzed before the body so source
// containers can compute launch/configuration facts that body ops query through
// the same fact table.
iree_status_t loom_value_fact_table_compute(loom_value_fact_table_t* table,
                                            const loom_module_t* module,
                                            loom_func_like_t function);

// Returns a facts scratch buffer with at least |count| entries.
// The returned pointer is valid until the next call. Grows the
// allocation if needed; never shrinks.
iree_status_t loom_value_fact_table_facts_scratch(
    loom_value_fact_table_t* table, iree_host_size_t count,
    loom_value_facts_t** out);

// Returns a value ID scratch buffer with at least |count| entries.
// Same lifetime and growth semantics as facts_scratch.
iree_status_t loom_value_fact_table_value_id_scratch(
    loom_value_fact_table_t* table, iree_host_size_t count,
    loom_value_id_t** out);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_UTIL_FACT_TABLE_H_
