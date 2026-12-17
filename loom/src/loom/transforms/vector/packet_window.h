// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Static windows over retained rank-one vector partitions.

#ifndef LOOM_TRANSFORMS_VECTOR_PACKET_WINDOW_H_
#define LOOM_TRANSFORMS_VECTOR_PACKET_WINDOW_H_

#include "loom/target/legalization.h"
#include "loom/util/fact_vector_partition.h"

#ifdef __cplusplus
extern "C" {
#endif

// Builds a static rank-one window from a regular snapshot or exact leaves.
// The caller supplies a nonempty interval within the partition. Returns an
// invalid value without emitting IR when the window needs more than
// |piece_limit| pieces in its balanced concat tree.
iree_status_t loom_vector_packet_materialize_partition_slice(
    loom_target_legalization_context_t* context,
    loom_value_fact_vector_partition_t partition, uint32_t lane_offset,
    loom_type_t result_type, uint32_t piece_limit, loom_location_id_t location,
    loom_value_id_t* out_result);

// Projects a straddling static window into pieces, each selected from at
// most two adjacent components within the target's indexed carrier limit.
iree_status_t loom_vector_legalize_indexed_slice(
    const loom_target_legalizer_entry_t* entry,
    loom_target_legalization_context_t* context, loom_op_t* op,
    loom_target_legalizer_result_t* out_result);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_PACKET_WINDOW_H_
