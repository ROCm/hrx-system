// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TRANSFORMS_VECTOR_PACKET_TRANSFER_H_
#define LOOM_TRANSFORMS_VECTOR_PACKET_TRANSFER_H_

#include "loom/target/legalization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Raw integer lane for a one-, two-, four- or eight-byte transfer.
loom_scalar_type_t loom_vector_transfer_integer_type(uint32_t bytes);

// Byte width of a static rank-one vector lane, or zero if the
// payload does not have a fixed, byte-addressable representation.
uint32_t loom_vector_transfer_lane_bytes(loom_type_t vector_type);

// Whether a load or store can move its origin into an exact-sized subview
// and repartition its lanes without losing a logical footprint obligation.
bool loom_vector_transfer_can_project(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    int64_t lane_count);

// Projects a proven dense load or store into its exact accessed window.
iree_status_t loom_vector_transfer_build_window(loom_builder_t* builder,
                                                const loom_op_t* op,
                                                uint64_t lane_count,
                                                loom_value_id_t* out_window);

// Retypes a complete subrange of |window| starting at |lane_offset| in
// original element units. The caller proves any additional |alignment| at
// that position. One retains just the original access precondition.
iree_status_t loom_vector_transfer_build_piece(
    loom_builder_t* builder, loom_value_id_t window, int64_t lane_offset,
    loom_type_t packed_type, uint32_t alignment, loom_location_id_t location,
    loom_value_id_t* out_view);

// Keeps dense copies, bitwise combinations, and explicit bitcasts in wider
// register lanes before scalarization. Transfers up to |word_bytes| require
// the lesser of their width and |required_alignment| bytes of alignment.
iree_status_t loom_vector_packet_widen_transfer(
    loom_target_legalization_context_t* context, loom_op_t* op,
    uint32_t word_bytes, uint32_t required_alignment, bool* out_rewritten);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_PACKET_TRANSFER_H_
