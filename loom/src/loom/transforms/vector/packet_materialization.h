// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_PACKET_MATERIALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_PACKET_MATERIALIZATION_H_

#include "iree/base/api.h"
#include "loom/ops/vector/memory.h"
#include "loom/transforms/vector/packet_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_vector_packet_slice_t {
  // Dynamic logical lane offset, or LOOM_VALUE_ID_INVALID for a static slice.
  loom_value_id_t dynamic_lane_offset;
  // Static logical lane offset when dynamic_lane_offset is invalid.
  uint32_t static_lane_offset;
  // Number of logical lanes in this packet.
  uint32_t lane_count;
} loom_vector_packet_slice_t;

// Select one packet of a regular partition, including a short last packet.
static inline loom_vector_packet_slice_t loom_vector_packet_static_slice(
    const loom_vector_packet_shape_t* shape, uint32_t chunk_index) {
  const uint32_t lane_offset = chunk_index * shape->chunk_lane_count;
  return (loom_vector_packet_slice_t){
      .dynamic_lane_offset = LOOM_VALUE_ID_INVALID,
      .static_lane_offset = lane_offset,
      .lane_count =
          iree_min(shape->lane_count - lane_offset, shape->chunk_lane_count),
  };
}

// Select one native packet from a window starting at a dynamic origin.
// The first packet uses the origin directly and only the last can be short.
iree_status_t loom_vector_packet_build_dynamic_slice(
    loom_builder_t* builder, const loom_vector_packet_shape_t* shape,
    loom_value_id_t origin, uint32_t chunk_index, loom_location_id_t location,
    loom_vector_packet_slice_t* out_slice);

// Fact-bounded possible origins for a dynamic packet within a source vector.
typedef struct loom_vector_packet_dynamic_lane_domain_t {
  // First possible source lane selected by the dynamic offset.
  uint32_t first_lane_offset;
  // Distance between possible source lanes, or zero for a singleton domain.
  uint32_t lane_offset_step;
  // Number of possible source lanes.
  uint32_t lane_offset_count;
} loom_vector_packet_dynamic_lane_domain_t;

// Allocates a packet-sized instance of a decomposable operation, retaining
// its flags, attributes, and location. The caller supplies packet operands
// and finalizes the operation after all their definitions dominate it.
iree_status_t loom_vector_packet_allocate_op(loom_builder_t* builder,
                                             const loom_op_t* source,
                                             loom_type_t result_type,
                                             loom_op_t** out_op);

// Intersects retained dynamic-offset facts with the valid origins for a packet
// of |packet_lane_count| lanes within a |source_lane_count|-lane vector.
bool loom_vector_packet_dynamic_lane_domain(
    uint32_t source_lane_count, uint32_t packet_lane_count,
    loom_value_facts_t offset_facts,
    loom_vector_packet_dynamic_lane_domain_t* out_domain);

iree_status_t loom_vector_packet_preserve_memory_loads(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape, bool* out_rewritten);

// Captures selected loads at their authored positions regardless of whether
// motion to the consumer is possible. A suffix smaller than every legal
// memory packet is published as scalar components.
iree_status_t loom_vector_packet_preserve_memory_load_components(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape, bool* out_rewritten);

// Emits a scalar lane or vector packet at the selected coordinates.
iree_status_t loom_vector_packet_read(loom_builder_t* builder,
                                      const loom_vector_packet_memory_t* memory,
                                      loom_memory_access_flags_t flags,
                                      loom_type_t type,
                                      loom_location_id_t location,
                                      loom_value_id_t* out_value);

// Emits a vector packet at the selected coordinates.
iree_status_t loom_vector_packet_write(
    loom_builder_t* builder, const loom_vector_packet_memory_t* memory,
    loom_memory_access_flags_t flags, loom_value_id_t value,
    loom_location_id_t location);

// Emits a retained group in logical lane order at the selected destination.
iree_status_t loom_vector_packet_write_group(
    loom_target_legalization_context_t* context, const loom_op_t* store_op,
    const loom_vector_packet_memory_t* memory, uint32_t first_lane,
    const loom_value_id_t* packets, uint32_t packet_count);

iree_status_t loom_vector_packet_staging_load(
    loom_vector_packetization_t* packetization, loom_value_id_t staging_view,
    loom_type_t vector_type, const loom_vector_packet_slice_t* slice,
    const loom_op_t* source_op, loom_vector_packet_value_t* out_packet);

iree_status_t loom_vector_packet_materialize(
    loom_vector_packetization_t* packetization, loom_value_id_t source,
    const loom_vector_packet_slice_t* slice,
    loom_vector_packetized_value_t** out_value);

// Reads adjacent packets at the first use of each input. For a streamed group,
// |slices| gives the packet coordinates and |base| is zero. For a snapshot,
// |slices| is NULL and |base| advances through the static partition, so
// full-width splats dominate later groups. The static operation limit bounds
// the total number of input packets held for a multi-packet group.
iree_status_t loom_vector_packet_capture_group(
    loom_vector_packetization_t* packetization,
    const loom_vector_packetized_value_t* root,
    const loom_vector_packet_shape_t* shape, uint32_t base, uint32_t count,
    const loom_vector_packet_slice_t* slices,
    loom_vector_packet_value_t* results);

// Computes the exact number of operations needed to materialize one dynamic
// packet from every selected producer. Returns false when the offset facts do
// not intersect the source domain or the operation count overflows.
bool loom_vector_packet_dynamic_materialization_operation_count(
    const loom_vector_packetization_t* packetization,
    loom_value_facts_t lane_offset_facts, uint32_t lane_count,
    iree_host_size_t* out_operation_count);

iree_status_t loom_vector_packet_store(
    loom_vector_packetization_t* packetization,
    const loom_vector_memory_footprint_t* store_footprint,
    const loom_vector_packet_slice_t* slice, loom_vector_packet_value_t packet,
    loom_vector_memory_cache_policy_t store_cache_policy, loom_op_t* store_op);

bool loom_vector_packet_static_operation_count_is_bounded(
    iree_host_size_t operations_per_chunk,
    const loom_vector_packet_shape_t* shape);

bool loom_vector_packet_static_expansion_is_bounded(
    const loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape);

// Emits the selected static transfers. Interleaving requires that each write
// preserves every remaining read. Otherwise the entire result precedes all
// writes, even when the inputs require multiple capture groups.
iree_status_t loom_vector_packet_static_store(
    loom_vector_packetization_t* packetization,
    const loom_vector_memory_footprint_t* store_footprint,
    const loom_vector_packet_shape_t* shape,
    loom_vector_memory_cache_policy_t store_cache_policy, loom_op_t* store_op,
    bool interleave);

iree_status_t loom_vector_packet_build_staging_view(
    loom_vector_packetization_t* packetization, loom_type_t vector_type,
    const loom_vector_packet_shape_t* shape, const loom_op_t* source_op,
    loom_value_id_t* out_staging_view);

iree_status_t loom_vector_packet_staging_store(
    loom_vector_packetization_t* packetization, loom_value_id_t staging_view,
    const loom_vector_packet_slice_t* slice, loom_vector_packet_value_t packet,
    const loom_op_t* source_op);

// Stages retained snapshots for a dynamic loop in the current plan. The plan
// keeps the resulting private views and materializes native loads directly;
// it never publishes oversized loads for a later rewrite to rediscover.
iree_status_t loom_vector_packet_stage_snapshots(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape);

// Reifies snapshots as shared immutable private storage. When restricted to
// dynamic windows, same-block packets are stored at their definitions and other
// consumers retain the original captured SSA values. The selected chunk width
// divides each regular snapshot packet width.
iree_status_t loom_vector_packet_canonicalize_snapshots(
    loom_vector_packetization_t* packetization,
    const loom_vector_packet_shape_t* shape, bool dynamic_windows_only);

bool loom_vector_packet_has_snapshots(
    const loom_vector_packetization_t* packetization);

bool loom_vector_packet_has_captured_values(
    const loom_vector_packetization_t* packetization);

bool loom_vector_packet_requires_static_slices(
    const loom_vector_packetization_t* packetization);

iree_status_t loom_vector_packet_static_reduce(
    loom_vector_packetization_t* packetization, loom_value_id_t input,
    const loom_vector_packet_shape_t* shape, loom_op_t* reduce_op,
    bool fold_packet_inputs, loom_value_id_t* out_accumulator);

// Reduces an exact scalar/vector component partition without materializing its
// logical aggregate carrier.
iree_status_t loom_vector_packet_partition_reduce(
    loom_target_legalization_context_t* context,
    const loom_vector_packet_partition_reduce_plan_t* plan,
    loom_value_fact_vector_partition_t partition, loom_op_t* reduce_op,
    loom_value_id_t* out_accumulator);

iree_status_t loom_vector_packet_erase_dead_sources(
    loom_vector_packetization_t* packetization, const loom_op_t* excluded_op);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_PACKET_MATERIALIZATION_H_
