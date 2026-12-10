// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Vector-to-scalar reference lowering.
//
// This pass exposes vector lane semantics using scalar ops and scf.for loops
// while preserving function ABI. Whole-vector scf.select uses the same lane
// program as vector.select with an unchanged scalar condition. Vector
// arguments/results/calls/returns remain vector-typed;
// vector.extract/vector.insert/vector.from_elements are the
// aggregate boundary ops used to move between vector values and scalar lane
// programs.

#ifndef LOOM_TRANSFORMS_VECTOR_TO_SCALAR_H_
#define LOOM_TRANSFORMS_VECTOR_TO_SCALAR_H_

#include "iree/base/api.h"
#include "loom/pass/types.h"
#include "loom/rewrite/rewriter.h"
#include "loom/transforms/vector/to_scalar_options.h"

#ifdef __cplusplus
extern "C" {
#endif

const loom_pass_info_t* loom_vector_to_scalar_pass_info(void);

iree_status_t loom_vector_to_scalar_run(loom_pass_t* pass,
                                        loom_module_t* module,
                                        loom_func_like_t function);

const loom_pass_info_t* loom_vector_reduce_axes_to_scalar_pass_info(void);

iree_status_t loom_vector_reduce_axes_to_scalar_run(loom_pass_t* pass,
                                                    loom_module_t* module,
                                                    loom_func_like_t function);

// Rewrites one vector.reduce.axes op using the same scalar reference lowering
// as the standalone pass. Statistics for lane and loop materialization are
// recorded in the current pass when provided; the caller owns op-rewrite
// accounting.
iree_status_t loom_vector_reduce_axes_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    bool* out_rewritten);

// Rewrites one vector.reduce op using scalar reference semantics.
iree_status_t loom_vector_reduce_to_scalar_rewrite_op(loom_pass_t* pass,
                                                      loom_rewriter_t* rewriter,
                                                      loom_op_t* op,
                                                      bool* out_rewritten);

// Rewrites one vector.reduce op while retaining its input as an aggregate SSA
// snapshot. Each reduced lane is represented by a terminal vector.extract so
// target legalization can select the producer and extracts independently.
iree_status_t loom_vector_reduce_captured_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    bool* out_rewritten);

// Rewrites one vector.dotf op using scalar reference semantics.
iree_status_t loom_vector_dotf_to_scalar_rewrite_op(loom_pass_t* pass,
                                                    loom_rewriter_t* rewriter,
                                                    loom_op_t* op,
                                                    bool* out_rewritten);

// Rewrites one vector.transform op using scalar reference semantics.
iree_status_t loom_vector_transform_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    bool* out_rewritten);

// Rewrites one vector op using the same direct and descriptor-backed scalar
// reference lowerers as the standalone pass. Rank-one scalar insertions are
// terminal in this per-op interface so target legalization converges with
// aggregate construction linearization. The standalone pass can still compose
// these insertions into a complete scalar lane program. Elementwise operations
// capture their input aggregates so each producer retains its own
// target selection instead of expanding through the consumer's fallback.
iree_status_t loom_vector_to_scalar_rewrite_op(loom_pass_t* pass,
                                               loom_rewriter_t* rewriter,
                                               loom_op_t* op,
                                               bool* out_rewritten);

// Rewrites one descriptor-backed vector op using scalar reference semantics.
// This is the generic lane-by-lane expansion used by the standalone pass for
// arithmetic, bitwise, structural, and packed vector ops represented in the
// vector-to-scalar descriptor table. Elementwise operands remain captured
// aggregates whose producers are legalized independently. Structural lane
// programs retain their coordinate composition.
iree_status_t loom_vector_descriptor_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    bool* out_rewritten);

// Rewrites one vector atomic op into scalar view atomics. This covers reduce,
// read-modify-write, masked variants, and compare-exchange.
iree_status_t loom_vector_atomic_to_scalar_rewrite_op(loom_pass_t* pass,
                                                      loom_rewriter_t* rewriter,
                                                      loom_op_t* op,
                                                      bool* out_rewritten);

// Rewrites one vector.decode op using scalar reference semantics.
iree_status_t loom_vector_decode_to_scalar_rewrite_op(loom_pass_t* pass,
                                                      loom_rewriter_t* rewriter,
                                                      loom_op_t* op,
                                                      bool* out_rewritten);

// Returns target-independent rejection flags explaining why the scalar
// reference lowering would refuse one vector.decode op.
uint32_t loom_vector_decode_to_scalar_reference_rejection_bits(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op);

// Rewrites one vector.fragment.load into scalar logical loads assembled as the
// canonical subgroup-distributed physical payload. The rewrite occurs at the
// authored load position, preserving one SSA memory snapshot when several
// contractions consume the same fragment. Unsupported schemas, roles, and
// carriers leave the operation unchanged.
iree_status_t loom_vector_fragment_load_to_distributed_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options, bool* out_rewritten);

// Returns true when one vector.fragment.load has all static shape, role,
// schema, and carrier facts required by the distributed source rewrite under
// |options|. This predicate emits no IR or diagnostics.
bool loom_vector_fragment_load_to_distributed_is_supported(
    loom_rewriter_t* rewriter, const loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options);

// Rewrites one vector.mma using reference semantics. Saturation first
// expands to a wrapping matrix operation and a final clamp. For scalar
// evaluation, dense logical fragments lower directly. Distributed fragments
// require a selected layout and permission to emit subgroup communication.
iree_status_t loom_vector_mma_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options, bool* out_rewritten);

// Returns rejection flags explaining why the scalar reference lowering would
// refuse one vector.mma op under |options|. This is a cold reporting predicate
// for target legalization; it does not emit IR or diagnostics.
uint32_t loom_vector_mma_to_scalar_reference_rejection_bits(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options);

// Returns the first role-local rejection detail explaining why the scalar
// reference lowering would refuse one vector.mma op under |options|.
uint32_t loom_vector_mma_to_scalar_reference_rejection_detail(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options);

// Rewrites one vector.store into scalar view.store loops. The source vector is
// consumed lane-by-lane so supported producer trees can disappear through DCE
// without first materializing a dynamic vector aggregate.
iree_status_t loom_vector_store_to_scalar_rewrite_op(loom_pass_t* pass,
                                                     loom_rewriter_t* rewriter,
                                                     loom_op_t* op,
                                                     bool* out_rewritten);

// Rewrites one vector.store into scalar view.store loops while retaining its
// authored value SSA snapshot. Each scalar write consumes a terminal extract
// instead of rebuilding producer operations.
iree_status_t loom_vector_store_captured_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    bool* out_rewritten);

// Rewrites one full or clipped vector fragment store into scalar view.store
// loops over the fragment's logical matrix shape. A clipped store guards each
// logical cell against every destination-view dimension. The source fragment
// is consumed lane-by-lane so target-shaped producers can be erased without
// first materializing a dense vector aggregate.
iree_status_t loom_vector_fragment_store_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options, bool* out_rewritten);

// Returns target-independent rejection flags explaining why the scalar
// reference lowering would refuse one full or clipped fragment store op.
uint32_t loom_vector_fragment_store_to_scalar_reference_rejection_bits(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options);

// Returns true when a full or clipped fragment store can publish a value that
// is planned to acquire canonical distributed storage. This checks the
// boundary semantics without requiring the producer facts to have been
// rewritten yet and emits no IR or diagnostics.
bool loom_vector_fragment_store_planned_distributed_is_supported(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    loom_vector_matrix_to_scalar_options_t options);

// Rewrites one scalar-result vector.extract when its lane can be rematerialized
// from the source producer tree. Fixed dense loads that cannot move to the use
// are expanded at their original position so extracted lanes retain their
// snapshot across intervening writes and calls.
iree_status_t loom_vector_extract_to_scalar_rewrite_op(
    loom_pass_t* pass, loom_rewriter_t* rewriter, loom_op_t* op,
    bool* out_rewritten);

const loom_pass_info_t* loom_vector_memory_to_scalar_pass_info(void);

iree_status_t loom_vector_memory_to_scalar_run(loom_pass_t* pass,
                                               loom_module_t* module,
                                               loom_func_like_t function);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_TO_SCALAR_H_
