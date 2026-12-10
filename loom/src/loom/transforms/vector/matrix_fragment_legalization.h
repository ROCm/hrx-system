// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Common matrix-fragment representation selection for vector legalizers.

#ifndef LOOM_TRANSFORMS_VECTOR_MATRIX_FRAGMENT_LEGALIZATION_H_
#define LOOM_TRANSFORMS_VECTOR_MATRIX_FRAGMENT_LEGALIZATION_H_

#include "loom/target/legalization.h"
#include "loom/transforms/vector/to_scalar_options.h"

#ifdef __cplusplus
extern "C" {
#endif

// Selects one coherent matrix-fragment realization for a common reference
// rewrite. A native contract layout retains first claim. Otherwise a static
// subgroup-distributed layout is derived solely from logical matrix facts,
// physical carrier widths, and the selected subgroup size. Matrix stores
// receive the result projection of the same canonical layout.
iree_status_t loom_vector_matrix_to_scalar_options_initialize(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t* out_options);

// Returns true when the ordinary logical-lane reference lowering cannot
// consume the current vector.mma fragment representation without a selected
// physical layout. Dense logical contractions return false and remain on the
// existing scalar path.
bool loom_vector_matrix_reference_requires_layout(
    const loom_target_legalization_context_t* context, const loom_op_t* op);

// Derives the canonical distributed layout for one vector.mma from its
// logical contraction facts, lane-local carrier types, and selected subgroup
// size. Returns NULL when that semantic shape has no complete common layout.
iree_status_t loom_vector_matrix_distributed_mma_layout_allocate(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    const loom_matrix_fragment_layout_t** out_layout);

// Reports whether one authored fragment load has a complete common
// distributed realization. This is the non-mutating capability predicate for
// the source rewrite below.
iree_status_t loom_vector_fragment_load_distributed_can_rewrite(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    bool* out_supported);

// Replaces a vector.fragment.load with scalar logical loads assembled into the
// canonical subgroup-distributed physical carrier. This realizes the authored
// memory snapshot once at its definition so any number of contractions share
// the same source value. Returns unchanged when static role, shape, carrier,
// or schema facts do not admit the common representation.
iree_status_t loom_vector_fragment_load_distributed_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten);

// Replaces a dense vector.fragment with the canonical subgroup-distributed
// identity when its complete role shape is covered exactly by the selected
// subgroup and lane-local carrier. Native target selection retains first claim;
// callers invoke this only after that contract rejects the source operation.
iree_status_t loom_vector_fragment_distributed_rewrite(
    loom_target_legalization_context_t* context, loom_op_t* op,
    bool* out_rewritten);

// Reports whether one dense fragment alias has a complete common distributed
// realization. This is the non-mutating capability predicate for the alias
// rewrite above.
bool loom_vector_fragment_distributed_can_rewrite(
    const loom_target_legalization_context_t* context, const loom_op_t* op);

// Reports whether one full or clipped fragment store can publish the planned
// distributed result representation. Current producer facts need not have
// selected that representation yet.
iree_status_t loom_vector_fragment_store_distributed_can_rewrite(
    const loom_target_legalization_context_t* context, const loom_op_t* op,
    bool* out_supported);

// Materializes layout-neutral fragment operands into an expression that has
// selected canonical distributed storage. The fragment operation is a value
// alias, so a uniform payload can be consumed directly without inheriting an
// independently selected native representation. Other uses retain the
// original fragment and may select a different family.
iree_status_t loom_vector_fragment_distributed_materialize_neutral_operands(
    loom_target_legalization_context_t* context, loom_region_t* region,
    uint32_t* out_rewritten_op_count);

// Elides canonical distributed-fragment aliases after final target
// legalization has consumed their facts. The ordinary vector payload already
// has the selected lane-local representation, and generic source-to-Low
// lowering would bind the same value identity. Running this only at the final
// phase boundary keeps the facts available to every fragment-aware consumer
// while preventing metadata-only carriers from entering final source
// representation checks.
iree_status_t loom_vector_fragment_distributed_elide_region(
    loom_module_t* module, loom_region_t* region,
    iree_arena_allocator_t* scratch_arena, bool* out_changed);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_MATRIX_FRAGMENT_LEGALIZATION_H_
