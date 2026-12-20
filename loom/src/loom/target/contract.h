// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target contract query ABI.
//
// Contract queries are the read-only selection layer shared by target
// legalization, target-low legality, and source-to-low emission. They answer
// whether a source op is already in a form accepted by the selected target
// bundle and descriptor set. Unsupported program forms are reported as compact
// query results; non-OK status is reserved for infrastructure failures.
//
// Target packages provide generated contract fragments and dense indices in
// rodata. Queries use direct dialect/op lookup; index construction and fragment
// composition happen at build time, independently for each target policy.

#ifndef LOOM_TARGET_CONTRACT_H_
#define LOOM_TARGET_CONTRACT_H_

#include <stdint.h>

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/codegen/low/descriptors.h"
#include "loom/error/parameter.h"
#include "loom/ir/ir.h"
#include "loom/ir/scalar_type.h"
#include "loom/ir/types.h"
#include "loom/ops/func/ops.h"
#include "loom/target/facts.h"
#include "loom/target/types.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_view_region_table_t loom_view_region_table_t;
typedef struct loom_matrix_fragment_layout_t loom_matrix_fragment_layout_t;
typedef struct loom_native_contraction_facts_t loom_native_contraction_facts_t;
typedef struct loom_local_value_domain_t loom_local_value_domain_t;

// Returns true when |type| has a complete vector-carrier mapping under the
// selected target facts and policy. A concrete source value retains its
// identity and optional analysis facts so targets can admit value-dependent
// representations. Hypothetical packet types use a NULL value fact table and
// LOOM_VALUE_ID_INVALID; they must not inherit the representation of the
// aggregate they will replace.
typedef bool (*loom_target_vector_carrier_supported_fn_t)(
    void* user_data, const loom_target_facts_t* target_facts,
    const loom_module_t* module, const loom_value_fact_table_t* fact_table,
    loom_value_id_t value_id, loom_type_t type);

typedef struct loom_target_vector_carrier_supported_callback_t {
  // Optional target query for complete vector-carrier admission.
  loom_target_vector_carrier_supported_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_target_vector_carrier_supported_callback_t;

// Target representation contract for shared packed-bitstream legalization.
typedef struct loom_target_bitstream_policy_t {
  // Preferred scalar integer word width. Supported values are 32 and 64 bits.
  uint8_t word_bit_count;
  // Complete admission query for packet carriers created by the bitstream
  // legalization. This is independent of authored aggregate admission.
  loom_target_vector_carrier_supported_callback_t packet_carrier_supported;
} loom_target_bitstream_policy_t;

// Selects a byte-addressable integer carrier for compiler-created predicate
// scratch. Stores zero-extend i1 and loads truncate back to i1; logical
// arithmetic and its identities stay in i1. The selected target must support
// these conversions and ordinary loads/stores of the returned scalar type.
typedef loom_scalar_type_t (*loom_target_predicate_storage_type_fn_t)(
    const loom_target_facts_t* target_facts);

// Doubleword division after native instruction selection declines an operation.
typedef uint8_t loom_target_wide_division_strategy_t;
enum loom_target_wide_division_strategy_e {
  // Normalize the divisor to one word and correct the quotient estimate.
  LOOM_TARGET_WIDE_DIVISION_NORMALIZED_ESTIMATE = 0,
  // Visit significant quotient bits for runtime divisors on serial dividers.
  LOOM_TARGET_WIDE_DIVISION_SHIFT_SUBTRACT,
  // Retain exact divisors for target Low plans, estimate runtime quotients.
  LOOM_TARGET_WIDE_DIVISION_CONSTANT_PLAN,
};

// Preferred exact transfers for shared bulk-buffer decomposition. Each bit
// names its power-of-two byte width (1 | 2 | 4 | 8, for example). Scalar
// transfers use integers; vector transfers use contiguous i32 lanes. Targets
// publish widths whose ordinary memory contracts support load and, for mutable
// spaces, store. Scalar types also support the ordinary integer bit operations
// used to assemble patterns and compare loaded words.
// Empty policies retain byte transfers.
typedef struct loom_target_bulk_memory_policy_t {
  // Bit N admits memory space N, including UNKNOWN for unqualified buffers.
  // Other spaces retain byte transfers and their ordinary legality checks.
  loom_memory_space_mask_t memory_spaces;
  // Preferred scalar byte widths, up to eight bytes. Byte access is implicit.
  uint8_t scalar_byte_widths;
  // Preferred vector byte widths, from eight through 64 bytes.
  uint8_t vector_byte_widths;
  // Required scalar alignment is min(transfer width, this byte alignment).
  uint8_t scalar_alignment;
  // Required vector alignment is min(transfer width, this byte alignment).
  uint8_t vector_alignment;
} loom_target_bulk_memory_policy_t;

// Maximum number of logical lane candidates in a packet policy. Shared
// component planning represents the candidate intersection as one bit per
// policy entry.
#define LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT 64u

// Disables the aggregate payload ceiling while retaining any explicit
// per-element lane ceilings. Scalar targets use this when vector operations
// lower without a native packet representation.
#define LOOM_TARGET_VECTOR_PACKET_UNBOUNDED_BIT_COUNT UINT16_MAX

// Target vector packet candidates consumed by shared legalization.
//
// The target contributes representation widths only. Shared planners query
// projected operations through the target contract before selecting a packet
// width. A handled answer is authoritative; targets whose custom Low planner
// leaves structural memory candidates unhandled retain their declared packet
// decomposition. Membership here is not itself a final legality claim.
typedef struct loom_target_vector_packet_lane_limit_t {
  // Scalar element type whose structural carrier has a logical lane ceiling.
  loom_scalar_type_t element_type;
  // Maximum logical lanes carried by one structural packet.
  uint16_t maximum_lane_count;
} loom_target_vector_packet_lane_limit_t;

typedef enum loom_target_vector_packet_policy_flag_bits_e {
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NONE = 0u,
  // Leaves rejected dynamic windows attached to their decomposable producer
  // graphs so target legalization can replay packets at runtime origins.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_WINDOW_REPLAY = 1u << 0,
  // Coordinates components touching oversized memory roots with the memory
  // packet planner so they never slice an unsupported memory snapshot.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_MEMORY_ROOT_COMPONENTS = 1u << 1,
  // Projects unsupported static vector carriers across callable, CFG,
  // LoopLike, and RegionBranch boundaries using native lane candidates.
  // Object-function signatures retain their authored platform ABI.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_BOUNDARY_PROJECTION = 1u << 2,
  // Selects fact-bounded dynamic windows directly from retained SSA packet
  // snapshots instead of reifying those snapshots in private memory.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_DYNAMIC_SNAPSHOT_SELECTION = 1u << 3,
  // Keeps elementwise graphs in native carriers even if individual operations
  // need composition or narrower transfers. Shaped transfers preserve their
  // graph until view linearization exposes the contiguous lane intervals.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_RETAIN_COMPUTE_WIDTH = 1u << 4,
  // Keeps packet snapshots in SSA. Rewrites that require temporary private
  // storage remain with their target fallback instead.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING = 1u << 5,
  // Requires a projected contract for replay. RETAIN_COMPUTE_WIDTH also
  // admits lane programs whose individual packets need further legalization.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_REPLAY_REQUIRES_CONTRACT = 1u << 6,
  // Uses scalar elements as the final boundary components when the target has
  // no vector carrier. This affects callable and control-flow projection only;
  // it does not declare singleton vectors to be native packets.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_SCALAR_BOUNDARY_COMPONENTS = 1u << 7,
  // Keep statically lowerable bitcast stores in one scheduling region so the
  // target can overlap independent memory operations across packets.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_STATIC_BITCAST_STORES = 1u << 8,
  // Native lane counts are descending powers of two. Static components can
  // cover a partial packet with smaller admitted powers of two.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_POWER_OF_TWO_COMPONENTS = 1u << 9,
  // A native packet can join and split two half-width dense, unaligned
  // windows. A closed pointwise expression may duplicate the common lanes.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_OVERLAPPING_WINDOWS = 1u << 10,
  // Overlap native reads in bounded groups. When all inputs and the
  // result cannot stay live together, let the store retire one group at
  // a time. Keep a unary read in flight within its group.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_GROUP_NATIVE_READS = 1u << 11,
  // Prefer a loop of native packets to a large straight-line computation
  // feeding one store. Independent of read-ahead when capturing a snapshot.
  LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_PREFER_NATIVE_STREAMS = 1u << 12,
} loom_target_vector_packet_policy_flag_bits_t;
typedef uint16_t loom_target_vector_packet_policy_flags_t;

typedef struct loom_target_vector_packet_policy_t {
  // Native packet widths in bits used by structural memory and carrier
  // legalization. Widths are byte-aligned powers of two, widest first.
  const uint16_t* native_bit_counts;
  // Logical lane counts for decomposable components, widest first.
  const uint16_t* native_lane_counts;
  // Physical target width of index lanes. Zero uses the abstract source width.
  uint8_t index_bit_count;
  // Physical target width of offset lanes. Zero uses the abstract source width.
  uint8_t offset_bit_count;
  // Target-selected packet planning capabilities.
  loom_target_vector_packet_policy_flags_t flags;
  // Elements whose single lanes need vector carriers. A legal one-lane
  // memory projection covers every lane in the dense source transfer.
  loom_scalar_type_set_t singleton_vector_elements;
  // Largest payload a generated lane loop can index in one carrier. Zero
  // imposes no extra bound. A wider matrix carrier may still support native
  // computation and whole-value transfers.
  uint16_t maximum_indexed_bit_count;
  // Shared register capacity for simultaneously captured native packets.
  // Zero leaves capture placement to the component expansion budget.
  uint8_t packet_register_count;
  // Allocation units in one ordinary carrier for pressure estimation.
  // Zero delegates physical placement to the emitted program's consumer.
  uint8_t vector_register_units;
  // Descriptor class of the units, when |vector_register_units| is nonzero.
  uint16_t vector_register_class;
  // Addressable carriers for values up to half width. Zero uses the full
  // bank. Restricted instruction encodings can alias its low registers.
  uint8_t narrow_register_count;
  // Prefer conditional memory updates when a loop can preserve a vector
  // without a store, allowing implied guards to skip subsequent updates.
  bool prefer_conditional_stores;
  // Preferred power-of-two span for grouped row and narrowing stores, or zero.
  uint8_t row_store_bytes;
  // Number of shared low address bits at which to stagger workgroup reads.
  uint8_t row_stagger_bits;
  // Optional per-invocation unit limit in this class at full residency.
  uint32_t (*register_unit_limit)(const loom_target_facts_t* target_facts,
                                  uint16_t register_class);
  // Native carrier width for narrowing directly from a uniform load. It
  // fits both element types and covers at least one result transfer. Zero
  // or NULL leaves the partition to the ordinary transfer budget.
  uint16_t (*conversion_load_lanes)(
      const loom_low_descriptor_set_t* descriptors, loom_scalar_type_t input,
      loom_scalar_type_t result);
  // Costly result elements indexed by vector operation ordinal, or NULL.
  // These suppress optional splitting beyond the static component budget.
  const loom_scalar_type_set_t* costly_vector_elements;
  // Sparse per-element lane ceilings for structural packet widths.
  const loom_target_vector_packet_lane_limit_t* structural_lane_limits;
  // Largest payload in bits that remains owned by ordinary structural
  // lowering instead of packet legalization. The unbounded sentinel leaves
  // every payload with ordinary lowering while retaining structural limits.
  uint16_t maximum_unpacketized_bit_count;
  // Maximum number of packet operations materialized for one static
  // decomposable component. Zero uses the shared conservative limit.
  uint16_t maximum_component_expansion_op_count;
  // Number of entries in |native_bit_counts|.
  uint8_t native_bit_count_count;
  // Number of entries in |native_lane_counts|, at most
  // LOOM_TARGET_VECTOR_PACKET_LANE_COUNT_LIMIT.
  uint8_t native_lane_count_count;
  // Number of entries in |structural_lane_limits|.
  uint8_t structural_lane_limit_count;
  // Maximum operations per packet when scheduling independently admitted
  // components together. Zero keeps their original insertion points.
  uint8_t maximum_joined_packet_op_count;
} loom_target_vector_packet_policy_t;

// Returns true when a static vector exceeds either the policy's aggregate bit
// budget or its element-specific logical lane ceiling. Dynamic vectors and
// element types without a physical bit width return false for their owning
// legalization path to handle.
bool loom_target_vector_packet_policy_requires_packets(
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type);

// Companion for a query that changes the number of lanes between inputs and
// outputs. Both this record and its optional shapes are borrowed by the query.
typedef struct loom_target_contract_vector_companion_t {
  // Second authored static vector lane count.
  uint32_t source_lane_count;
  // Packet lanes corresponding to the second count.
  uint32_t projected_lane_count;
  // Optional packet shapes indexed by primary (0) and companion (1) count.
  // Only dimensions and encoding are projected. Elements remain value-specific.
  const loom_type_t* packet_shapes;
} loom_target_contract_vector_companion_t;

// Scoped projection for one read-only contract query. An empty projection
// reads authored types directly. An ordinary projection presents rank-one
// packets. A rate-changing operation can supply a second count and the exact
// shapes needed to preserve its axis. Address and execution facts stay intact.
typedef struct loom_target_contract_vector_lane_projection_t {
  // Authored static vector lane count selected for projection.
  uint32_t source_lane_count;
  // Packet lanes corresponding to the primary count.
  uint32_t projected_lane_count;
  // Optional second count and shapes for a paired projection.
  const loom_target_contract_vector_companion_t* companion;
} loom_target_contract_vector_lane_projection_t;

// Returns the vector lane count visible to a projected contract query. Facts
// for unrelated lane counts retain their authored value.
static inline uint32_t loom_target_contract_query_vector_lane_count(
    loom_target_contract_vector_lane_projection_t projection,
    uint32_t authored_lane_count) {
  if (projection.source_lane_count != 0 &&
      authored_lane_count == projection.source_lane_count) {
    return projection.projected_lane_count;
  }
  if (projection.companion &&
      authored_lane_count == projection.companion->source_lane_count) {
    return projection.companion->projected_lane_count;
  }
  return authored_lane_count;
}

// Returns the projected type for |value_id|. Callers first test for an empty
// projection so ordinary authored queries remain on the direct type-table
// path and only projected queries perform shape projection.
loom_type_t loom_target_contract_query_projected_value_type(
    loom_target_contract_vector_lane_projection_t projection,
    const loom_module_t* module, loom_value_id_t value_id);

// Returns the scoped query type for |value_id|.
static inline loom_type_t loom_target_contract_query_value_type(
    loom_target_contract_vector_lane_projection_t projection,
    const loom_module_t* module, loom_value_id_t value_id) {
  if (projection.source_lane_count == 0) {
    return loom_module_value_type(module, value_id);
  }
  return loom_target_contract_query_projected_value_type(projection, module,
                                                         value_id);
}

typedef enum loom_target_contract_query_outcome_e {
  // No linked contract fragment or provider has an opinion about the op.
  LOOM_TARGET_CONTRACT_QUERY_UNHANDLED = 0,
  // The op is already legal for the selected target contract.
  LOOM_TARGET_CONTRACT_QUERY_LEGAL = 1,
  // The op family is recognized but unsupported by the selected target
  // contract.
  LOOM_TARGET_CONTRACT_QUERY_UNSUPPORTED = 2,
  // The op violates the source contract required before target selection.
  LOOM_TARGET_CONTRACT_QUERY_INVALID_IR = 3,
  // The target owns a structured rejection for the authored operation.
  // Legalization must preserve it and must not expand its direct consumers
  // through reference fallback before the rejection is emitted.
  LOOM_TARGET_CONTRACT_QUERY_TERMINAL_REJECTION = 4,
} loom_target_contract_query_outcome_t;

typedef struct loom_target_contract_rejection_t {
  // Stable structured diagnostic identity.
  loom_error_ref_t error_ref;
  // Materialized diagnostic parameters.
  const loom_diagnostic_param_t* params;
  // Number of materialized diagnostic parameters.
  iree_host_size_t param_count;
} loom_target_contract_rejection_t;

enum loom_target_contract_descriptor_matrix_transform_flag_bits_e {
  // The selected descriptor computes the transposed matrix product by
  // exchanging source LHS/RHS operands and transposing M/N request facts.
  LOOM_TARGET_CONTRACT_DESCRIPTOR_MATRIX_TRANSFORM_TRANSPOSE_MN = 1u << 0,
};
typedef uint32_t loom_target_contract_descriptor_matrix_transform_flags_t;

typedef enum loom_target_contract_projection_flag_bits_e {
  LOOM_TARGET_CONTRACT_PROJECTION_FLAG_NONE = 0u,
  // Projected legality depends on whole-vector lane provenance. Vector packet
  // planning must project the producer closure with the selected operation so
  // every packet acquires a complete packet-local origin.
  LOOM_TARGET_CONTRACT_PROJECTION_FLAG_ROOT_PRODUCER_CLOSURE = 1u << 0,
  // An operand or result is an indivisible target carrier. A rejected
  // projection cannot fall back to the source operation's scalar lanes.
  LOOM_TARGET_CONTRACT_PROJECTION_FLAG_WHOLE_VALUE = 1u << 1,
} loom_target_contract_projection_flag_bits_t;
typedef uint8_t loom_target_contract_projection_flags_t;

typedef struct loom_target_contract_query_result_t {
  // Query outcome.
  loom_target_contract_query_outcome_t outcome;
  // Requirements for preserving the selected contract under lane projection.
  loom_target_contract_projection_flags_t projection_flags;
  // Active binding ordinal selected or rejected by the query.
  uint16_t binding_index;
  // Composed case ordinal selected or rejected by the query.
  uint16_t case_index;
  // Policy rule-set ordinal selected or rejected by the query.
  uint16_t rule_set_index;
  // Rule row ordinal selected or rejected by the query.
  uint16_t rule_index;
  // Diagnostic row ordinal retained by the rejected rule.
  uint16_t diagnostic_index;
  // Number of guards matched before the selected rejected guard.
  uint16_t matched_guard_count;
  // Exact source-to-native transform selected with a descriptor-matrix row.
  loom_target_contract_descriptor_matrix_transform_flags_t
      selected_descriptor_matrix_transform_flags;
  // Low descriptor row selected by the accepted rule, or NULL.
  const loom_low_descriptor_t* selected_descriptor;
  // Matrix-fragment lane/register layout selected with the source contract, or
  // NULL when the queried op is not a matrix-fragment contract.
  const loom_matrix_fragment_layout_t* selected_matrix_fragment_layout;
  // Compact native contraction placement selected with the source contract,
  // or NULL when the selected target primitive has no modeled native layout.
  const loom_native_contraction_facts_t* selected_native_contraction_facts;
  // Compact target-independent rejection flags.
  uint32_t source_rejection_bits;
  // Optional target-independent rejection detail enum.
  uint32_t source_rejection_detail;
  // Compact target-owned rejection flags.
  uint32_t target_rejection_bits;
  // Value fact categories missing for the selected rule.
  uint32_t missing_fact_bits;
  // Target feature bits missing from the selected bundle.
  uint64_t missing_feature_bits;
  // Optional rejection payload. Usually points into rodata or a scoped arena.
  const loom_target_contract_rejection_t* rejection;
} loom_target_contract_query_result_t;

typedef iree_status_t (*loom_target_contract_query_get_or_allocate_state_fn_t)(
    void* user_data, const void* key, iree_host_size_t data_length,
    void** out_data);

typedef struct loom_target_contract_query_state_allocator_t {
  // Callback invoked to find or allocate target-owned query state.
  loom_target_contract_query_get_or_allocate_state_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_target_contract_query_state_allocator_t;

typedef uint8_t loom_target_contract_system_t;

enum loom_target_contract_system_e {
  // No contract-system row is attached.
  LOOM_TARGET_CONTRACT_SYSTEM_NONE = 0,
  // Descriptor-rule row selected from a generated descriptor-rule pool.
  LOOM_TARGET_CONTRACT_SYSTEM_DESCRIPTOR_RULE = 1,
  // Value-alias row with no emitted low descriptor.
  LOOM_TARGET_CONTRACT_SYSTEM_VALUE_ALIAS = 2,
  // Value-elide lower-rule row with no emitted low descriptor.
  LOOM_TARGET_CONTRACT_SYSTEM_VALUE_ELIDE = 3,
  // Source-memory row selected from a generated source-memory pool.
  LOOM_TARGET_CONTRACT_SYSTEM_SOURCE_MEMORY = 4,
  // Environment row selected from a generated environment pool.
  LOOM_TARGET_CONTRACT_SYSTEM_ENVIRONMENT = 5,
  // Descriptor-matrix row selected from a generated matrix-contract pool.
  LOOM_TARGET_CONTRACT_SYSTEM_DESCRIPTOR_MATRIX = 6,
  // Guard-only lower-rule row for a bounded non-descriptor recipe.
  LOOM_TARGET_CONTRACT_SYSTEM_RECIPE_RULE = 7,
  // Explicit target rejection for an operation family with no matching native
  // case. Reference legalization may rewrite the operation before lowering.
  LOOM_TARGET_CONTRACT_SYSTEM_UNSUPPORTED = 8,
  // Descriptor-rule row used only by source-to-Low planning and emission.
  LOOM_TARGET_CONTRACT_SYSTEM_DESCRIPTOR_RULE_LOWERING_ONLY = 9,
};

#define LOOM_TARGET_CONTRACT_ROW_NONE ((uint16_t)UINT16_MAX)

typedef struct loom_target_contract_op_entry_t {
  // First case row for the dialect-local op index.
  uint16_t case_start;
  // Number of case rows available for the dialect-local op index.
  uint16_t case_count;
  // Number of lower-rule cases participating in target queries. Excludes
  // matrix adapters, unsupported markers, and metadata-only cases.
  uint16_t query_rule_count;
} loom_target_contract_op_entry_t;

// Returns an empty target contract op entry.
static inline loom_target_contract_op_entry_t
loom_target_contract_op_entry_empty(void) {
  return (loom_target_contract_op_entry_t){
      /*.case_start=*/LOOM_TARGET_CONTRACT_ROW_NONE,
      /*.case_count=*/0,
      /*.query_rule_count=*/0,
  };
}

// Returns true when |entry| has no case rows.
static inline bool loom_target_contract_op_entry_is_empty(
    loom_target_contract_op_entry_t entry) {
  return entry.case_count == 0;
}

typedef struct loom_target_contract_dialect_table_t {
  // Number of dialect-local op entries.
  uint16_t op_count;
  // Dense op entries indexed by loom_op_dialect_index.
  const loom_target_contract_op_entry_t* op_entries;
} loom_target_contract_dialect_table_t;

typedef struct loom_target_contract_case_t {
  // Contract system that owns the selected row.
  loom_target_contract_system_t system;
  // Active binding ordinal that owns the selected row.
  uint8_t binding_index;
  // System-specific row index, or LOOM_TARGET_CONTRACT_ROW_NONE.
  uint16_t row_index;
} loom_target_contract_case_t;

typedef struct loom_target_contract_descriptor_rule_t {
  // Descriptor-rule row in the target-owned rule interpreter table.
  uint16_t rule_index;
} loom_target_contract_descriptor_rule_t;

typedef uint8_t loom_target_contract_descriptor_matrix_source_t;

enum loom_target_contract_descriptor_matrix_source_e {
  // No descriptor-matrix source adapter is selected.
  LOOM_TARGET_CONTRACT_DESCRIPTOR_MATRIX_SOURCE_NONE = 0,
  // Source vector.mma op adapted through the generic matrix contract request.
  LOOM_TARGET_CONTRACT_DESCRIPTOR_MATRIX_SOURCE_VECTOR_MMA = 1,
};

typedef struct loom_target_contract_descriptor_matrix_rule_t {
  // Shared source adapter used to build a generic matrix contract request.
  loom_target_contract_descriptor_matrix_source_t source;
  // Reserved byte for future per-row behavior flags.
  uint8_t reserved;
  // Reserved halfword for future row-local descriptor ranges.
  uint16_t reserved0;
} loom_target_contract_descriptor_matrix_rule_t;

typedef uint8_t loom_target_contract_fragment_flags_t;

enum loom_target_contract_fragment_flag_bits_e {
  // Fragment cases participate in read-only target contract queries.
  LOOM_TARGET_CONTRACT_FRAGMENT_FLAG_TARGET_QUERY =
      (loom_target_contract_fragment_flags_t)(1u << 0),
};

typedef struct loom_target_contract_fragment_t {
  // Fragment behavior flags.
  loom_target_contract_fragment_flags_t flags;
  // Number of descriptor-rule rows.
  uint16_t descriptor_rule_count;
  // Number of descriptor-matrix rows.
  uint16_t descriptor_matrix_count;
  // Descriptor-rule row pool.
  const loom_target_contract_descriptor_rule_t* descriptor_rules;
  // Descriptor-matrix row pool.
  const loom_target_contract_descriptor_matrix_rule_t* descriptor_matrices;
} loom_target_contract_fragment_t;

// Returns true when |fragment| participates in read-only target contract
// queries.
static inline bool loom_target_contract_fragment_queries_target(
    const loom_target_contract_fragment_t* fragment) {
  return (fragment->flags & LOOM_TARGET_CONTRACT_FRAGMENT_FLAG_TARGET_QUERY) !=
         0;
}

typedef struct loom_target_contract_binding_t {
  // Generated fragment rodata, or NULL for an inactive family binding slot.
  const loom_target_contract_fragment_t* fragment;
  // Policy rule-set ordinal corresponding to |fragment|'s descriptor-rule
  // rows, or UINT16_MAX for an inactive family binding slot.
  uint16_t rule_set_index;
  // Primary-descriptor feature class shared by every lowering rule, or zero.
  uint8_t required_primary_feature_class;
} loom_target_contract_binding_t;

typedef struct loom_target_contract_index_t {
  // First dialect id covered by dialects.
  uint8_t dialect_base_id;
  // Number of dense dialect slots.
  uint8_t dialect_count;
  // Dense dialect slots indexed by dialect id minus dialect_base_id.
  const loom_target_contract_dialect_table_t* dialects;
  // Exclusive upper bound for composed case row indices, or zero when empty.
  uint16_t case_index_bound;
  // Composed case rows referenced by dense op entries.
  const loom_target_contract_case_t* cases;
  // Number of family-stable fragment binding slots addressable by cases.
  uint8_t binding_count;
  // Number of operation kinds that may root a multi-operation source graph.
  uint16_t source_graph_root_op_kind_count;
  // Number of root or related operation kinds in query-visible source graphs.
  uint16_t source_graph_op_kind_count;
  // Family-stable fragment bindings. Composed cases reference active slots;
  // unreferenced slots may be inactive in this target profile.
  const loom_target_contract_binding_t* bindings;
  // Relocation-free candidate-selection rows, buckets, and ordinal sequences.
  const uint32_t* selection_data;
  // Sorted operation kinds that may root a multi-operation source graph.
  const loom_op_kind_t* source_graph_root_op_kinds;
  // Sorted union of root and related-node kinds from every query-visible source
  // graph in the composed index.
  const loom_op_kind_t* source_graph_op_kinds;
} loom_target_contract_index_t;

// Looks up the compact case span for an op kind in a composed index.
static inline loom_target_contract_op_entry_t
loom_target_contract_index_lookup_kind(
    const loom_target_contract_index_t* index, loom_op_kind_t op_kind) {
  const uint8_t dialect_id = loom_op_dialect_id(op_kind);
  const uint8_t op_index = loom_op_dialect_index(op_kind);
  if (dialect_id < index->dialect_base_id) {
    return loom_target_contract_op_entry_empty();
  }
  const uint8_t dialect_index = dialect_id - index->dialect_base_id;
  if (dialect_index >= index->dialect_count) {
    return loom_target_contract_op_entry_empty();
  }
  const loom_target_contract_dialect_table_t* dialect_table =
      &index->dialects[dialect_index];
  if (op_index >= dialect_table->op_count) {
    return loom_target_contract_op_entry_empty();
  }
  return dialect_table->op_entries[op_index];
}

static inline bool loom_target_contract_op_kind_set_contains(
    uint16_t count, const loom_op_kind_t* values, loom_op_kind_t op_kind) {
  uint16_t lower_bound = 0;
  uint16_t upper_bound = count;
  while (lower_bound < upper_bound) {
    const uint16_t middle = lower_bound + (upper_bound - lower_bound) / 2;
    if (values[middle] < op_kind) {
      lower_bound = middle + 1;
    } else {
      upper_bound = middle;
    }
  }
  return lower_bound < count && values[lower_bound] == op_kind;
}

// Returns true when |op_kind| may root a multi-operation source graph. The
// generated set is exact and sorted; related-node kinds remain in rule rows.
static inline bool loom_target_contract_index_has_source_graph_root_op_kind(
    const loom_target_contract_index_t* index, loom_op_kind_t op_kind) {
  return loom_target_contract_op_kind_set_contains(
      index->source_graph_root_op_kind_count, index->source_graph_root_op_kinds,
      op_kind);
}

// Returns whether |op_kind| can participate as a root or related node in any
// query-visible source graph. A false result proves that a point contract query
// does not need source graph ownership analysis.
static inline bool loom_target_contract_index_has_source_graph_op_kind(
    const loom_target_contract_index_t* index, loom_op_kind_t op_kind) {
  return loom_target_contract_op_kind_set_contains(
      index->source_graph_op_kind_count, index->source_graph_op_kinds, op_kind);
}

// Returns an empty target contract query result.
static inline loom_target_contract_query_result_t
loom_target_contract_query_result_empty(void) {
  return (loom_target_contract_query_result_t){
      /*.outcome=*/LOOM_TARGET_CONTRACT_QUERY_UNHANDLED,
      /*.projection_flags=*/LOOM_TARGET_CONTRACT_PROJECTION_FLAG_NONE,
      /*.binding_index=*/UINT16_MAX,
      /*.case_index=*/UINT16_MAX,
      /*.rule_set_index=*/UINT16_MAX,
      /*.rule_index=*/UINT16_MAX,
      /*.diagnostic_index=*/UINT16_MAX,
      /*.matched_guard_count=*/0,
      /*.selected_descriptor_matrix_transform_flags=*/0,
      /*.selected_descriptor=*/NULL,
      /*.selected_matrix_fragment_layout=*/NULL,
      /*.selected_native_contraction_facts=*/NULL,
      /*.source_rejection_bits=*/0,
      /*.source_rejection_detail=*/0,
      /*.target_rejection_bits=*/0,
      /*.missing_fact_bits=*/0,
      /*.missing_feature_bits=*/0,
      /*.rejection=*/NULL,
  };
}

// Returns true when |result| owns a final structured rejection that must be
// diagnosed without reference legalization changing its source program.
static inline bool loom_target_contract_query_result_is_terminal_rejection(
    const loom_target_contract_query_result_t* result) {
  return result->outcome == LOOM_TARGET_CONTRACT_QUERY_TERMINAL_REJECTION;
}

typedef struct loom_target_contract_function_analysis_callback_t {
  // Acquires complete analyses for the owner's immutable source snapshot.
  iree_status_t (*fn)(void* user_data,
                      loom_local_value_domain_t** out_value_domain,
                      const loom_view_region_table_t** out_view_regions);
  // Owner retaining the analyses until the source snapshot is retired.
  void* user_data;
} loom_target_contract_function_analysis_callback_t;

typedef struct loom_target_contract_query_environment_t {
  // Source module being queried.
  const loom_module_t* module;
  // Source function containing the queried op.
  loom_func_like_t function;
  // Borrowed immutable target facts selected for this query.
  const loom_target_facts_t* target_facts;
  // Low descriptor set selected for this query.
  const loom_low_descriptor_set_t* descriptor_set;
  // Machine schedule model selected with |descriptor_set|.
  const loom_low_schedule_model_t* schedule_model;
  // Source value facts visible to the query.
  const loom_value_fact_table_t* fact_table;
  // Subgroup participation at source operations, when supplied by the caller.
  const struct loom_control_participation_t* subgroup_participation;
  // Shared reference/access scope valid for this immutable source snapshot.
  struct loom_storage_access_scope_t* storage_access;
  // Optional scoped vector lane projection used for candidate planning.
  loom_target_contract_vector_lane_projection_t vector_lane_projection;
  // Optional active value domain extended by ordinal-keyed query analyses.
  loom_local_value_domain_t* value_domain;
  // Optional function-local view-region analysis visible to the query.
  const loom_view_region_table_t* view_regions;
  // Optional lazy owner of the function-local domain and view analysis.
  loom_target_contract_function_analysis_callback_t function_analysis;
  // Scoped arena available for rare query-side auxiliary records.
  iree_arena_allocator_t* arena;
  // Optional scoped storage allocator for target-owned query analyses.
  loom_target_contract_query_state_allocator_t target_state_allocator;
  // Preserves query outcomes and legal selections but permits omitting rejected
  // rule identity, ranking, and diagnostic payloads. Rewrite probes defer this
  // work; final legality queries leave this false to retain exact diagnostics.
  // Authoritative target and descriptor-matrix rejections remain unchanged.
  bool defer_rejection_diagnostics;
} loom_target_contract_query_environment_t;

// Acquires the owner's function analyses when not already borrowed.
// Environments without an owner retain their explicitly supplied, possibly
// absent analyses.
iree_status_t loom_target_contract_query_resolve_function_analysis(
    loom_target_contract_query_environment_t* environment);

// Returns the common target bundle selected for |environment|.
static inline const loom_target_bundle_t*
loom_target_contract_query_environment_bundle(
    const loom_target_contract_query_environment_t* environment) {
  return loom_target_facts_bundle(environment->target_facts);
}

// Returns scoped target-owned query state for |key|, or NULL when the query
// environment has no state allocator.
iree_status_t loom_target_contract_query_get_or_allocate_target_state(
    const loom_target_contract_query_environment_t* environment,
    const void* key, iree_host_size_t data_length, void** out_data);

typedef iree_status_t (*loom_target_contract_query_op_fn_t)(
    void* user_data,
    const loom_target_contract_query_environment_t* environment,
    const loom_op_t* op, loom_target_contract_query_result_t* out_result);

typedef struct loom_target_contract_query_callback_t {
  // Callback invoked to query one source op.
  loom_target_contract_query_op_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_target_contract_query_callback_t;

// Returns an empty target contract query callback.
static inline loom_target_contract_query_callback_t
loom_target_contract_query_callback_empty(void) {
  return (loom_target_contract_query_callback_t){0};
}

// Returns true when |callback| has no query function.
static inline bool loom_target_contract_query_callback_is_empty(
    loom_target_contract_query_callback_t callback) {
  return callback.fn == NULL;
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_CONTRACT_H_
