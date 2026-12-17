// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Cached projection, byte routing, and assembly of Wasm v128 tuples.

#ifndef LOOM_TARGET_ARCH_WASM_LOWER_VECTOR_PACKET_H_
#define LOOM_TARGET_ARCH_WASM_LOWER_VECTOR_PACKET_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/target/arch/wasm/lower/vector_carrier.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_wasm_packet_byte_source_t {
  // Source vector ordinal for this result byte.
  uint16_t source_index;
  // v128 packet ordinal within the source vector.
  uint16_t source_packet;
  // Byte ordinal within the source v128 packet.
  uint8_t source_byte;
} loom_wasm_packet_byte_source_t;

typedef struct loom_wasm_packet_emitter_t {
  // Active source-to-low lowering context.
  loom_low_lower_context_t* context;
  // Source operation owning emitted Low instructions.
  const loom_op_t* source_op;
  // Low values corresponding to each semantic source value.
  loom_value_id_t* low_sources;
  // Selected source widths and packet counts, borrowed during emission.
  const loom_wasm_vector_carrier_t* source_carriers;
  // First cache entry for each semantic source value.
  uint32_t* source_packet_starts;
  // Lazily projected one-unit packet values.
  loom_value_id_t* source_packets;
  // Number of semantic source values.
  uint16_t source_count;
  // One-unit wasm.v128 Low register type.
  loom_type_t packet_type;
  // Interned i8x16.shuffle immediate names.
  loom_string_id_t lane_names[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT];
  // Whether |lane_names| has been initialized.
  bool has_lane_names;
} loom_wasm_packet_emitter_t;

// Opens a packet cache in the emission arena. |source_carriers| must outlive
// the emitter.
iree_status_t loom_wasm_packet_emitter_initialize(
    loom_low_lower_context_t* context, const loom_op_t* source_op,
    const loom_value_id_t* source_values,
    const loom_wasm_vector_carrier_t* source_carriers, uint16_t source_count,
    loom_wasm_packet_emitter_t* out_emitter);

// Projects a tuple element on first use and shares it across all routes.
iree_status_t loom_wasm_packet_emitter_source_packet(
    loom_wasm_packet_emitter_t* emitter, uint16_t source_index,
    uint16_t packet_index, loom_value_id_t* out_packet);

// Emits a two-input byte shuffle. Lanes 16 through 31 select bytes of |rhs|.
iree_status_t loom_wasm_packet_emitter_shuffle(
    loom_wasm_packet_emitter_t* emitter, loom_value_id_t lhs,
    loom_value_id_t rhs,
    const uint8_t lanes[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT],
    loom_value_id_t* out_result);

// Routes the live bytes of one result packet from any number of sources.
// Bytes past |live_byte_count| are unspecified.
iree_status_t loom_wasm_packet_emitter_route_packet(
    loom_wasm_packet_emitter_t* emitter,
    const loom_wasm_packet_byte_source_t
        byte_sources[LOOM_WASM_VECTOR_CARRIER_PACKET_BYTE_COUNT],
    uint8_t live_byte_count, loom_value_id_t* out_packet);

// Repeats one byte of each source lane across its corresponding result lane.
// The two values have the same number of lanes, possibly of different widths.
iree_status_t loom_wasm_packet_emitter_replicate_lane_byte(
    loom_wasm_packet_emitter_t* emitter, uint16_t source_index,
    uint8_t lane_byte, loom_wasm_vector_carrier_t result_carrier,
    uint16_t result_packet, loom_value_id_t* out_packet);

// Binds the physical packets to the semantic result, forming a tuple only
// when the result occupies more than one register.
iree_status_t loom_wasm_bind_packets(loom_low_lower_context_t* context,
                                     const loom_op_t* source_op,
                                     const loom_value_id_t* packets,
                                     loom_wasm_vector_carrier_t result_carrier,
                                     loom_value_id_t result_value);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_WASM_LOWER_VECTOR_PACKET_H_
