// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_VECTOR_CONSTRUCTION_H_
#define LOOM_OPS_VECTOR_CONSTRUCTION_H_

#include "loom/ir/module.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/pattern_registry.h"
#include "loom/rewrite/rewriter.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns true for a literal integer or floating-point vector splat. Operand
// vector.splat is deliberately excluded: it has an SSA source, not an
// immediate payload.
static inline bool loom_vector_literal_splat_isa(const loom_op_t* op) {
  return loom_vector_splati_isa(op) || loom_vector_splatf_isa(op);
}

// Projects an in-bounds row-major lane of vector.constanti or vector.constantf
// in the declared element type, without building a per-lane fact table.
loom_value_facts_t loom_vector_dense_literal_lane(const loom_op_t* literal,
                                                  loom_scalar_type_t element,
                                                  iree_host_size_t lane);

// Preserving the original pieces lets a target fill a matrix operand
// incrementally. All other users require an ordinary vector payload.
static inline bool loom_vector_concat_constructs_rhs(
    const loom_module_t* module, const loom_op_t* op) {
  if (op->operand_count <= 2) {
    return false;
  }
  const loom_value_id_t payload = loom_vector_concat_result(op);
  const loom_use_t* use =
      loom_value_single_use(loom_module_value(module, payload));
  const loom_op_t* user = use ? loom_use_user_op(*use) : NULL;
  return user && loom_vector_fragment_isa(user) &&
         loom_vector_fragment_data(user) == payload &&
         loom_vector_fragment_role(user) == LOOM_VECTOR_ROLE_RHS;
}

// Normalizes empty and singleton partitions, then pairs adjacent inputs
// when their extents are static. This includes matrix operands preserved
// during canonicalization for targets with direct incremental writes.
iree_status_t loom_vector_balance_concat(loom_op_t* op,
                                         loom_rewriter_t* rewriter,
                                         bool* out_changed);

// Plain vector payloads can be reinterpreted in row-major lane order.
// Address elements have target-dependent widths and cannot be operands of
// scalar.bitcast.
static inline bool loom_vector_bitcast_has_plain_payloads(
    loom_type_t input_type, loom_type_t result_type) {
  return !input_type.encoding_id && !result_type.encoding_id &&
         !loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_ADDRESS,
                                        loom_type_element_type(input_type)) &&
         !loom_scalar_type_set_contains(LOOM_SCALAR_TYPE_SET_ADDRESS,
                                        loom_type_element_type(result_type));
}

// Identical shapes also preserve the coordinates of each payload.
static inline bool loom_vector_lane_bitcast_isa(const loom_module_t* module,
                                                const loom_op_t* op,
                                                loom_type_t result_type) {
  if (!loom_vector_bitcast_isa(op)) {
    return false;
  }
  const loom_type_t input_type =
      loom_module_value_type(module, loom_vector_bitcast_input(op));
  return loom_vector_bitcast_has_plain_payloads(input_type, result_type) &&
         loom_type_shape_equals(input_type, result_type);
}

// Plans in-bounds constant coordinate conversion for extract, insert, or slice.
// Only exact coordinates are retained; dynamic operand IDs are read when
// applied.
iree_status_t loom_vector_prepare_coordinates(
    const loom_module_t* module, const loom_value_fact_table_t* facts,
    const loom_op_t* op, iree_arena_allocator_t* arena,
    loom_rewrite_action_t** out_action);

// Resolves newly exposed coordinates during ordinary observing rewrites. Shares
// the same proof and application code as batch preparation; no-match allocates
// nothing. The caller provides coherent facts.
iree_status_t loom_vector_normalize_coordinates(loom_op_t* op,
                                                loom_rewriter_t* rewriter,
                                                bool* out_changed);

// Composes a full-rank static extract or slice with its input |slice|.
// Target legalization can bypass even a shared window it cannot represent.
iree_status_t loom_vector_project_from_slice(loom_op_t* op,
                                             loom_rewriter_t* rewriter,
                                             loom_op_t* slice,
                                             loom_type_t result_type,
                                             bool* out_changed);

// Folds extract/insert/slice and flattening bitcasts through their direct
// structural producers without querying facts. Suitable both for observing
// rewrites and unpublished batches.
iree_status_t loom_vector_project_structure(loom_op_t* op,
                                            loom_rewriter_t* rewriter,
                                            bool* out_changed);

// Projects a static rank-one slice or scalar extraction into one retained
// regular vector component. The indexed partition preserves the component's
// SSA value instead of rematerializing its producer. Spanning or dynamic
// projections and sources without a regular partition remain unchanged.
iree_status_t loom_vector_project_regular_partition(loom_op_t* op,
                                                    loom_rewriter_t* rewriter,
                                                    bool* out_changed);

// Folds a pure single-vector-result operation to a typed vector literal when
// retained small-static-lane facts provide an exact constant for every lane.
// Coordinate element types retain scalar construction because typed vector
// literals deliberately represent only fixed-width numeric elements. The
// caller selects operations whose constant construction is canonical; unknown
// lanes and NaN facts without retained payloads remain unchanged.
iree_status_t loom_vector_fold_constant_lanes(loom_op_t* op,
                                              loom_rewriter_t* rewriter,
                                              bool* out_changed);

// Folds a vector.from_elements of every unmodified source lane, in order, to
// that source. This identity introduces no operation and is valid at any phase.
// Nonmatching constructions remain unchanged and allocate no scratch storage.
iree_status_t loom_vector_from_elements_fold_source(loom_op_t* op,
                                                    loom_rewriter_t* rewriter,
                                                    bool* out_changed);

// Combines identical scalar rounding/conversion chains on ordered source lanes
// into elementwise vector operations. Only run before target legalization:
// scalarization deliberately decomposes these operations into the same chains.
// The bounded matcher borrows verified IR and allocates only on a match.
iree_status_t loom_vector_from_elements_combine_lanes(loom_op_t* op,
                                                      loom_rewriter_t* rewriter,
                                                      bool* out_changed);

// Combines a complete rank-one chain of static scalar vector.insert operations
// into vector.from_elements. The outermost write to each lane wins; lanes not
// written by the chain can be retained from vector.splat or
// vector.from_elements bases. Only run before target legalization, which may
// deliberately linearize vector.from_elements back into scalar insertions.
iree_status_t loom_vector_insert_combine_elements(loom_op_t* op,
                                                  loom_rewriter_t* rewriter,
                                                  bool* out_changed);

// Rewrites the maximal single-consumer chain of static scalar inserts rooted
// at a typed vector literal as one vector.from_elements containing the final
// ordered lanes. |construction_op| may be the literal or any insert in its
// chain. The caller owns the target cost decision; this helper is not
// registered for target-independent canonicalization. Shared bases, dynamic
// coordinates, and subvector inserts remain unchanged.
iree_status_t loom_vector_literal_insert_chain_to_elements_rewrite_op(
    loom_op_t* construction_op, loom_rewriter_t* rewriter, bool* out_rewritten);

// Returns the most frequent SSA value in nonempty |elements|. Splatting it
// minimizes the number of lane replacements needed to build the vector.
// Ties favor lane zero, then the lowest value ID. |scratch| holds at least
// elements.count IDs and need not be initialized.
loom_value_id_t loom_vector_from_elements_splat_seed(
    loom_value_slice_t elements, loom_value_id_t* scratch);

// Forwards the sole result to an existing value and erases the construction.
iree_status_t loom_vector_replace_single_result_with_value(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t replacement);

// Builds a splat, transfers the result name, and replaces the construction.
iree_status_t loom_vector_replace_single_result_with_splat(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_value_id_t scalar,
    loom_type_t result_type);

// Transfers the result name only onto newly built values, then replaces the
// old construction with the sole result of the replacement operation.
iree_status_t loom_vector_replace_single_result_with_new_op(
    loom_op_t* op, loom_rewriter_t* rewriter, loom_op_t* new_op,
    loom_value_id_t value_checkpoint);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_OPS_VECTOR_CONSTRUCTION_H_
