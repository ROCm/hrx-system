// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_PACKET_PLAN_H_
#define LOOM_TRANSFORMS_VECTOR_PACKET_PLAN_H_

#include "iree/base/api.h"
#include "iree/base/internal/math.h"
#include "loom/ir/scalar_type.h"
#include "loom/ops/vector/memory.h"
#include "loom/target/legalization.h"
#include "loom/util/fact_vector_partition.h"

#ifdef __cplusplus
extern "C" {
#endif

// Maximum packet operations in a single static capture. Larger graphs use
// a loop when possible. Targets without private staging can keep the required
// output snapshot in SSA and retire one bounded group of inputs at a time.
#define LOOM_VECTOR_PACKET_STATIC_OP_LIMIT 64u

// Keep short runs of independent native transfers in one scheduling region.
#define LOOM_VECTOR_PACKET_TRANSFER_GROUP_LIMIT 4u

// Each group may hold two windows of inputs for one window of stores.
#define LOOM_VECTOR_PACKET_INPUT_WINDOWS 2u

// Two groups of reads can overlap. Bound the eager snapshot by their
// combined input span. Subword inputs may expand to one register word per
// lane, borrowing the space of one group of results until it is computed.
static inline bool loom_vector_packet_narrows_large_input(
    const loom_target_vector_packet_policy_t* policy, uint32_t lanes,
    uint32_t input_bits, uint32_t output_bits) {
  const uint32_t input_bytes =
      2u * LOOM_VECTOR_PACKET_INPUT_WINDOWS * policy->row_store_bytes;
  return input_bytes && input_bits > output_bits &&
         ((uint64_t)lanes * input_bits > 8u * input_bytes ||
          lanes > (input_bytes + policy->row_store_bytes) / sizeof(uint32_t));
}

// Dynamic windows also materialize one constant/add pair for every packet
// after the first. The wider bound covers a 64-lane predicate snapshot feeding
// signed and unsigned 64-bit consumers while keeping malformed or enormous
// aggregate types from expanding without limit.
#define LOOM_VECTOR_PACKET_DYNAMIC_WINDOW_OP_LIMIT 384u

// Bounds static expansion of a component, including additional packet origins.
static inline uint32_t loom_vector_component_expansion_op_limit(
    const loom_target_vector_packet_policy_t* policy) {
  return policy->maximum_component_expansion_op_count
             ? policy->maximum_component_expansion_op_count
             : LOOM_VECTOR_PACKET_STATIC_OP_LIMIT;
}

static inline bool loom_vector_packet_retains_compute_width(
    const loom_target_vector_packet_policy_t* policy) {
  return iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_RETAIN_COMPUTE_WIDTH);
}

static inline bool loom_vector_packet_private_staging_allowed(
    const loom_target_vector_packet_policy_t* policy) {
  return !iree_any_bit_set(
      policy->flags, LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_NO_PRIVATE_STAGING);
}

// Without indexed carriers or private storage, a full snapshot must stay
// in SSA as individual register packets.
static inline bool loom_vector_packet_requires_register_snapshot(
    const loom_target_vector_packet_policy_t* policy) {
  return !policy->maximum_indexed_bit_count &&
         !loom_vector_packet_private_staging_allowed(policy);
}

// Count distinct snapshots. A repeated operand shares one and a plain copy
// needs no separate result. Competing snapshots that fill the bank leave
// no scratch registers for the computation.
static inline bool loom_vector_packet_snapshots_fill_registers(
    const loom_target_vector_packet_policy_t* policy, uint32_t packet_count,
    uint32_t snapshot_count) {
  return policy->packet_register_count && snapshot_count > 1u &&
         (uint64_t)packet_count * snapshot_count >=
             policy->packet_register_count;
}

typedef struct loom_vector_packet_shape_t {
  // Number of logical lanes in every vector carried by the producer graph.
  uint32_t lane_count;
  // Number of matching logical lanes materialized per native packet.
  uint32_t chunk_lane_count;
  // Number of chunks needed to cover lane_count.
  uint32_t chunk_count;
} loom_vector_packet_shape_t;

typedef enum loom_vector_packet_partition_reduce_mode_e {
  // The retained partition does not expose a terminal mixed component plan.
  LOOM_VECTOR_PACKET_PARTITION_REDUCE_MODE_NONE = 0,
  // Reduces exact vector components and scalar lanes without rebuilding the
  // aggregate carrier.
  LOOM_VECTOR_PACKET_PARTITION_REDUCE_MODE_HYBRID = 1,
  // Normalizes exact components to one target-native leaf packet before one
  // packed reduction.
  LOOM_VECTOR_PACKET_PARTITION_REDUCE_MODE_PACKED = 2,
} loom_vector_packet_partition_reduce_mode_t;

typedef struct loom_vector_packet_partition_reduce_plan_t {
  // Selected component-consumption strategy.
  loom_vector_packet_partition_reduce_mode_t mode;
  // Common leaf packet shape when |mode| is PACKED.
  loom_vector_packet_shape_t leaf_shape;
  // Number of leaf-width values materialized before the balanced fold.
  uint32_t packed_value_count;
  // Number of scalar components grouped into each idempotent leaf packet.
  // Zero when the plan has no idempotent scalar-component packets.
  uint32_t scalar_pack_lane_count;
  // Whether the target accepts a reduction of one leaf packet.
  bool leaf_reduction_is_native;
} loom_vector_packet_partition_reduce_plan_t;

typedef uint8_t loom_vector_packet_source_action_t;
enum loom_vector_packet_source_action_e {
  // Rebuilds an ordinary memory load at the packet origin.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_MEMORY_LOAD = 0,
  // Rebuilds a vector.from_elements from a static operand range.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_FROM_ELEMENTS = 1,
  // Rebuilds an immediate integer or floating-point splat.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_LITERAL_SPLAT = 2,
  // Rebuilds a typed poison vector.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_POISON = 3,
  // Rebuilds an operand-backed vector splat.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_SPLAT = 4,
  // Forwards the input packet of a shape-only bitcast.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_RESHAPE = 5,
  // Already materialized with the first result of the same operation.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_ADDITIONAL_RESULT = 6,
  // Clones a pure producer with packet operands and result types.
  LOOM_VECTOR_PACKET_SOURCE_ACTION_OPERATION = UINT8_MAX,
};

typedef enum loom_vector_packet_source_mode_e {
  // Rebuilds the authored producer for each packet.
  LOOM_VECTOR_PACKET_SOURCE_MODE_STREAMED = 0,
  // Legalizes a load at its original position before rewriting its consumer.
  LOOM_VECTOR_PACKET_SOURCE_MODE_PRESERVE_LOAD = 1,
  // Reads packets from a retained regular vector partition.
  LOOM_VECTOR_PACKET_SOURCE_MODE_SNAPSHOT = 2,
  // Reads static slices from an existing SSA value owned outside the graph.
  LOOM_VECTOR_PACKET_SOURCE_MODE_CAPTURED = 3,
  // Streams a private snapshot created and consumed by this packet plan.
  LOOM_VECTOR_PACKET_SOURCE_MODE_STAGED = 4,
} loom_vector_packet_source_mode_t;

typedef enum loom_vector_packet_selection_flag_bits_e {
  // Allows block arguments and loop results to terminate a producer graph.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_CAPTURE_EXTERNAL = 1u << 0,
  // Allows an operation owned outside decomposable packetization to terminate
  // a producer graph. The operation retains its authored result and its own
  // legalizer remains responsible for realizing that value.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_CAPTURE_NON_DECOMPOSABLE = 1u << 1,
  // The consumer observes every source lane. Already-native computation can
  // remain whole while narrower packets consume its result. Subset windows
  // omit this flag so their producer graph can compute only observed lanes.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_CONSUME_ALL_LANES = 1u << 2,
  // Keep element-changing bitcasts for stores that can transfer reinterpreted
  // registers directly. Shape-only aliases still forward the producer.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_CAPTURE_BITCASTS = 1u << 3,
  // The whole expression exceeds the indexed register width. Projected
  // operations can use bounded lane loops when they have no native contract.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_BOUNDED_LANES = 1u << 4,
  // Keep a short native prefix together. Clear this when a full packet
  // needs further arithmetic legalization.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_STATIC_PREFIX = 1u << 5,
  // The target groups packets and each full packet computes natively.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_GROUP = 1u << 6,
  // All full-width loads and stores in the group are native transfers.
  LOOM_VECTOR_PACKET_SELECTION_FLAG_NATIVE_TRANSFERS = 1u << 7,
} loom_vector_packet_selection_flag_bits_t;
typedef uint8_t loom_vector_packet_selection_flags_t;

typedef struct loom_vector_packet_value_t {
  // Target-legal vector value for the materialized packet.
  loom_value_id_t vector;
  // Direct scalar value for a one-lane packet, or invalid when unavailable.
  loom_value_id_t scalar;
} loom_vector_packet_value_t;

// Borrowed coordinates of a dense transfer. After selection no layout
// facts or footprint analysis are needed to advance along the final axis.
typedef struct loom_vector_packet_address_t {
  // Full-rank coordinates with INT64_MIN for each dynamic axis.
  const int64_t* static_indices;
  // SSA indices of the dynamic axes, in axis order.
  const loom_value_id_t* dynamic_indices;
  // Typed view being accessed.
  loom_value_id_t view;
  // Number of axes in the view.
  uint16_t rank;
  // Number of dynamic SSA indices.
  uint16_t dynamic_count;
} loom_vector_packet_address_t;

// Information shared by a streamed transfer and an immutable load plan.
typedef struct loom_vector_packet_memory_t {
  // View coordinates at the authored transfer.
  loom_vector_packet_address_t address;
  // Cache hints forwarded to every generated access.
  loom_vector_memory_cache_policy_t cache_policy;
} loom_vector_packet_memory_t;

typedef struct loom_vector_packetized_value_t {
  // Original oversized source value represented by a native packet.
  loom_value_id_t source;
  // One-based child indices for source-ID bits above the root directory bits.
  // Zero denotes an absent branch; indices survive record-array growth.
  uint32_t children[2];
  // Immutable action used to rebuild streamed source packets.
  loom_vector_packet_source_action_t source_action;
  // Original oversized source type.
  loom_type_t source_type;
  // Packet materialization mode for this source value.
  loom_vector_packet_source_mode_t source_mode;
  // Immutable private view owned by this plan when source_mode is STAGED.
  loom_value_id_t staging_view;
  // A load either streams from its authored address or consumes a snapshot.
  union {
    // Borrowed transfer for a MEMORY_LOAD source.
    loom_vector_packet_memory_t memory;
    // Immutable partition for SNAPSHOT and STAGED sources.
    loom_value_fact_vector_partition_t source_partition;
  };
  // Native packet materialized for the current physical loop iteration.
  loom_vector_packet_value_t packet;
} loom_vector_packetized_value_t;
static_assert(sizeof(loom_vector_packetized_value_t) <= 96,
              "packetized values must remain compact");

// A 64-byte directory selects the first four bits without tree traversal.
#define LOOM_VECTOR_PACKET_INDEX_ROOT_BITS 4u

typedef struct loom_vector_packetization_t {
  // Target legalization context that owns the rewrite.
  loom_target_legalization_context_t* context;
  // Target-native packet widths controlling this rewrite.
  const loom_target_vector_packet_policy_t* policy;
  // Captured-value boundaries accepted while selecting the producer graph.
  loom_vector_packet_selection_flags_t selection_flags;
  // Widest memory input lane in the graph, bounding the cost of read-ahead.
  uint16_t maximum_load_element_bit_count;
  // Source location assigned to slices of captured graph leaves.
  loom_location_id_t captured_value_location;
  // One-based roots selected by the low source-ID bits; zero is an empty root.
  uint32_t roots[1u << LOOM_VECTOR_PACKET_INDEX_ROOT_BITS];
  // Arena-backed packetized values materialized for this root rewrite.
  loom_vector_packetized_value_t* values;
  // Number of populated values.
  uint32_t value_count;
  // Number of allocated value entries.
  uint32_t value_capacity;
  // Distinct ordinary loads that can move to the consumer.
  uint32_t streamed_load_count;
  // Zero for transfers alone, one for independent computations, and the
  // largest number of jointly produced results for a streamed tuple.
  uint16_t maximum_result_count;
  // Whether the selected packets reinterpret individual lane payloads.
  bool contains_lane_bitcast;
  // Whether private storage can address every selected snapshot lane.
  bool can_stage_snapshots;
} loom_vector_packetization_t;

int32_t loom_vector_packet_element_bit_count(
    const loom_target_vector_packet_policy_t* policy,
    loom_scalar_type_t element_type);

bool loom_vector_packet_static_lane_count(loom_type_t vector_type,
                                          uint32_t* out_lane_count);

bool loom_vector_packet_maximum_chunk_lane_count(
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    uint32_t* out_chunk_lane_count);

// Whether a scalar lane program can reuse any input as its result carrier.
// Mixed signatures need a contract for the projected operand/result types.
bool loom_vector_packet_has_indexed_lanes(const loom_op_t* op);

bool loom_vector_packet_shape_from_type(
    const loom_target_legalization_context_t* context,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    loom_vector_packet_shape_t* out_shape);

// Returns whether both the regular packets and optional tail have native
// source carriers. The shape is produced by packet selection for vector_type.
bool loom_vector_packet_shape_has_source_carriers(
    const loom_target_legalization_context_t* context, loom_type_t vector_type,
    const loom_vector_packet_shape_t* shape);

// A static component has full packets followed by one exact suffix or one
// smaller packet for each set bit in that suffix.
static inline bool loom_vector_component_splits_tail(
    const loom_target_vector_packet_policy_t* policy) {
  return iree_any_bit_set(
      policy->flags,
      LOOM_TARGET_VECTOR_PACKET_POLICY_FLAG_POWER_OF_TWO_COMPONENTS);
}

// Charges every piece of the suffix against the static expansion budget.
static inline uint32_t loom_vector_component_packet_count(
    const loom_target_vector_packet_policy_t* policy, uint32_t lane_count,
    uint32_t width) {
  const uint32_t tail = lane_count % width;
  return lane_count / width + (loom_vector_component_splits_tail(policy)
                                   ? (uint32_t)iree_math_count_ones_u32(tail)
                                   : (uint32_t)(tail != 0));
}

// Selects the next packet from a nonempty component or load snapshot.
static inline uint32_t loom_vector_component_packet_width(
    const loom_target_vector_packet_policy_t* policy, uint32_t remaining,
    uint32_t width) {
  if (remaining >= width) {
    return width;
  }
  return loom_vector_component_splits_tail(policy)
             ? UINT32_C(1) << iree_math_floor_log2_u64(remaining)
             : remaining;
}

// Returns whether the exact pieces of a component suffix all have carriers.
bool loom_vector_component_tail_has_carriers(
    const loom_target_legalization_context_t* context, loom_type_t type,
    uint32_t lane_count, uint32_t width);

// Returns target-native lane candidates for an operation whose vector operands
// and results share a logical lane count. Scalar operands remain unchanged.
// Complete packets require native contracts. Bounded indexed lane programs
// can implement a same-type suffix. All pieces require source carriers.
// |out_producer_closure_candidate_bits| identifies the subset whose target
// contract requires packet-local producer provenance. The caller owns the
// semantic decomposition (elementwise or adjusted coordinate construction).
iree_status_t loom_vector_packet_component_candidate_bits(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    uint32_t source_lane_count, uint64_t* out_candidate_bits,
    uint64_t* out_producer_closure_candidate_bits);

// How the target can realize a memory packet at the selected lane count.
typedef enum loom_vector_packet_memory_support_e {
  LOOM_VECTOR_PACKET_MEMORY_UNSUPPORTED = 0,
  // Target-specific lowering or scalar transfers can realize this shape.
  LOOM_VECTOR_PACKET_MEMORY_POLICY,
  // The projected source memory operation selected an actual target rule.
  LOOM_VECTOR_PACKET_MEMORY_NATIVE,
} loom_vector_packet_memory_support_t;

// Some elements are wider than a target scalar register. Keep their final
// lane in the same vector representation as an authored one-lane access.
static inline bool loom_vector_packet_keeps_singleton(
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type) {
  return loom_scalar_type_set_contains(policy->singleton_vector_elements,
                                       loom_type_element_type(vector_type));
}

static inline bool loom_vector_packet_is_scalar_lane(
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    uint32_t lane_count) {
  return lane_count == 1 &&
         !loom_vector_packet_keeps_singleton(policy, vector_type);
}

iree_status_t loom_vector_packet_memory_shape_constrain(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    loom_vector_packet_shape_t* inout_shape,
    loom_vector_packet_memory_support_t* out_support);

// Selects the widest target-native memory packet no larger than
// |maximum_lane_count|. The query projects the authored vector width directly
// to each candidate so terminal packet selection does not depend on creating
// and later legalizing an intermediate tail load. Returns zero when the target
// contract handled the candidates but rejected all that fit.
iree_status_t loom_vector_packet_memory_chunk_lane_count_select(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    uint32_t maximum_lane_count, uint32_t* out_lane_count);

// Returns load packet widths over |policy->native_lane_counts|. Full packets
// need a transfer at that width or a legal singleton transfer. A partial
// packet needs a carrier for the exact reads selected by the load plan.
iree_status_t loom_vector_packet_load_candidate_bits(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    uint64_t* out_candidate_bits);

iree_status_t loom_vector_packet_reduce_shape_constrain(
    loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    loom_vector_packet_shape_t* inout_shape, bool* out_supported);

// Constrains a geometric packet shape to widths whose projected lanewise
// combining operation is target-native. This is the packet-fold fallback for
// reductions without a target-native horizontal reduction.
iree_status_t loom_vector_packet_reduce_combine_shape_constrain(
    loom_target_legalization_context_t* context, const loom_op_t* reduce_op,
    const loom_target_vector_packet_policy_t* policy, loom_type_t vector_type,
    loom_vector_packet_shape_t* inout_shape, bool* out_supported);

// Selects a reduction plan for an exact retained component partition. Packed
// plans use the widest legal native lane count that can represent every vector
// component through exact slicing, identity padding, or idempotent repetition.
// Terminal partitions without such a width retain a hybrid plan only when
// every vector component has a native horizontal reduction.
iree_status_t loom_vector_packet_partition_reduce_plan_select(
    loom_target_legalization_context_t* context, const loom_op_t* reduce_op,
    const loom_target_vector_packet_policy_t* policy,
    loom_value_fact_vector_partition_t partition,
    loom_vector_packet_partition_reduce_plan_t* out_plan);

bool loom_vector_packet_table_lookup_shape(
    const loom_target_vector_packet_policy_t* policy, loom_type_t index_type,
    loom_type_t result_type, loom_vector_packet_shape_t* out_shape);

loom_type_t loom_vector_packet_type(loom_type_t vector_type,
                                    uint32_t lane_count);

// Dense transfers have one origin per view axis. INT64_MIN marks an
// index-typed dynamic operand, already ordered by axis in verified IR.
// Every partition starts at a subset of these scalar lane origins.
static inline bool loom_vector_packet_memory_can_build_chunk_origins(
    const loom_vector_memory_footprint_t* footprint, uint32_t lane_count) {
  const loom_attribute_t indices = footprint->static_indices;
  return indices.i64_array[indices.count - 1u] <=
         INT64_MAX - (int64_t)(lane_count - 1u);
}

static inline loom_vector_packet_address_t loom_vector_packet_address(
    const loom_vector_memory_footprint_t* footprint) {
  const loom_vector_packet_address_t address = {
      .static_indices = footprint->static_indices.i64_array,
      .dynamic_indices = footprint->dynamic_indices.values,
      .view = footprint->view,
      .rank = footprint->static_indices.count,
      .dynamic_count = footprint->dynamic_indices.count,
  };
  return address;
}

// Retains the part of an admitted dense transfer needed for every packet.
static inline bool loom_vector_packet_memory_select(
    const loom_module_t* module, const loom_op_t* op,
    const loom_vector_memory_footprint_t* footprint, uint32_t lane_count,
    loom_vector_packet_memory_t* out_memory) {
  if (!loom_vector_packet_memory_can_build_chunk_origins(footprint,
                                                         lane_count) ||
      !loom_vector_memory_cache_policy_from_op(module, op,
                                               &out_memory->cache_policy)) {
    return false;
  }
  out_memory->address = loom_vector_packet_address(footprint);
  return true;
}

// Advances a copy of the selected address by |dynamic_offset|, or by
// |static_offset| when the dynamic value is absent. Changed arrays belong to
// the builder arena. Unchanged arrays still borrow their original storage.
iree_status_t loom_vector_packet_advance_address(
    loom_builder_t* builder, loom_location_id_t location,
    uint32_t static_offset, loom_value_id_t dynamic_offset,
    loom_vector_packet_address_t* address);

const loom_fact_context_t* loom_vector_packet_fact_context(
    const loom_target_legalization_context_t* context);

void loom_vector_packetization_initialize(
    loom_target_legalization_context_t* context,
    const loom_target_vector_packet_policy_t* policy,
    loom_vector_packetization_t* out_packetization);

loom_vector_packetized_value_t* loom_vector_packet_find(
    loom_vector_packetization_t* packetization, loom_value_id_t source);

iree_status_t loom_vector_packet_select_value_shape(
    loom_vector_packetization_t* packetization, loom_value_id_t source,
    loom_vector_packet_shape_t* inout_shape, bool* out_selected);

bool loom_vector_packet_shared_snapshot_requires_staging(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape, const loom_op_t* root_op);

// Proves independence of entire views from their indexed byte intervals,
// storage roots, and restrict associations. Individual transfer coordinates
// cannot justify moving a read across earlier writes to the same destination.
bool loom_vector_packet_views_are_nonconflicting(
    const loom_target_legalization_context_t* context, loom_value_id_t left,
    loom_value_id_t right);

// Tests whether an ordinary vector.load can reach the consumer through the
// indexed barriers, including independent writes to a vector.store's view.
iree_status_t loom_vector_packet_read_can_cross(
    loom_target_legalization_context_t* context, const loom_op_t* read,
    const loom_op_t* consumer, bool* out_can_cross);

// Classifies which exclusive ordinary loads can move from their authored
// observation point to the root using indexed motion analysis.
iree_status_t loom_vector_packet_classify_memory_loads(
    loom_vector_packetization_t* packetization, const loom_op_t* root_op);

// After load classification, proves that a tuple and its consumers can run
// exactly once per interval without retaining another copy of the computation.
bool loom_vector_packet_tuple_is_exclusive(
    loom_vector_packetization_t* packetization, const loom_op_t* store,
    const loom_op_t* sibling_store);

// Maximum number of consecutive results to capture at once. A group of
// more than one fits all its input packets in the static capture budget.
uint32_t loom_vector_packet_capture_group_capacity(
    const loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape);

// Later operands may have narrowed the selected width. Each retained
// snapshot must still supply a whole number of packets at the final width.
bool loom_vector_packet_can_materialize(
    const loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_PACKET_PLAN_H_
