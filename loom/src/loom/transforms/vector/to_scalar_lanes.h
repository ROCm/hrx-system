// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared lane materialization and scalar helper emission.

#ifndef LOOM_TRANSFORMS_VECTOR_TO_SCALAR_LANES_H_
#define LOOM_TRANSFORMS_VECTOR_TO_SCALAR_LANES_H_

#include "loom/transforms/vector/to_scalar_descriptors.h"
#include "loom/transforms/vector/to_scalar_terms.h"

#ifdef __cplusplus
extern "C" {
#endif

loom_type_t loom_vector_to_scalar_lane_type(loom_type_t vector_type);

iree_status_t loom_vector_to_scalar_build_scalar_constant(
    loom_builder_t* builder, loom_type_t result_type,
    loom_location_id_t location, int64_t integer_value,
    loom_value_id_t* out_value_id);

// Builds a scalar or index constant using |value| exactly as the constant
// attribute, preserving non-integer floating-point constants such as transform
// normalization scales.
iree_status_t loom_vector_to_scalar_build_scalar_attr_constant(
    loom_builder_t* builder, loom_type_t result_type,
    loom_location_id_t location, loom_attribute_t value,
    loom_value_id_t* out_value_id);

iree_status_t loom_vector_to_scalar_build_vector_zero(
    loom_vector_to_scalar_state_t* state, loom_type_t result_type,
    loom_value_id_t* out_value_id);

iree_status_t loom_vector_to_scalar_build_generic_lane_op(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    uint8_t instance_flags, const loom_value_id_t* operands,
    uint16_t operand_count, const loom_attribute_t* attrs, uint8_t attr_count,
    loom_type_t result_type, loom_value_id_t* out_result);

// Builds a mechanical scalar lane operation with all of its fixed results.
iree_status_t loom_vector_to_scalar_build_generic_lane_op_results(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    uint8_t instance_flags, const loom_value_id_t* operands,
    uint16_t operand_count, const loom_attribute_t* attrs, uint8_t attr_count,
    const loom_type_t* result_types, uint16_t result_count,
    loom_value_id_t* out_results);

iree_status_t loom_vector_to_scalar_build_scalar_binary(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    loom_value_id_t lhs, loom_value_id_t rhs, loom_type_t result_type,
    loom_value_id_t* out_result);

int64_t loom_vector_to_scalar_integer_mask_value(int32_t bit_width,
                                                 int64_t used_bits);

int64_t loom_vector_to_scalar_shifted_integer_mask_value(int32_t bit_width,
                                                         int64_t offset,
                                                         int64_t used_bits);

iree_status_t loom_vector_to_scalar_build_integer_mask(
    loom_vector_to_scalar_state_t* state, loom_type_t type, int64_t used_bits,
    loom_value_id_t* out_mask);

iree_status_t loom_vector_to_scalar_cast_integer_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type, bool signed_extend,
    loom_value_id_t* out_result);

iree_status_t loom_vector_to_scalar_cast_numeric_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t input,
    loom_type_t input_type, loom_type_t result_type, bool unsigned_input,
    loom_value_id_t* out_result);

typedef enum loom_vector_to_scalar_integer_extension_e {
  LOOM_VECTOR_TO_SCALAR_INTEGER_EXTENSION_ZERO = 0,
  LOOM_VECTOR_TO_SCALAR_INTEGER_EXTENSION_SIGN = 1,
} loom_vector_to_scalar_integer_extension_t;

// Materializes and integer-casts a static linear vector lane, reusing an
// existing materialization from the current scalarization state when available.
iree_status_t loom_vector_to_scalar_materialize_cached_static_integer_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    loom_type_t vector_type, int64_t ordinal, loom_type_t result_type,
    loom_vector_to_scalar_integer_extension_t extension,
    loom_value_id_t* out_lane);

iree_status_t loom_vector_to_scalar_build_scalar_shift(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    loom_value_id_t input, loom_type_t type, int64_t amount,
    loom_value_id_t* out_result);

iree_status_t loom_vector_to_scalar_build_index_term_as_scalar(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t term, loom_type_t result_type,
    loom_value_id_t* out_value);

iree_status_t loom_vector_to_scalar_build_scalar_shift_term(
    loom_vector_to_scalar_state_t* state, loom_op_kind_t kind,
    loom_value_id_t input, loom_type_t type,
    loom_vector_to_scalar_index_term_t amount, loom_value_id_t* out_result);

iree_status_t loom_vector_to_scalar_build_bitstream_base_term(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_term_t lane_ordinal, int64_t lane_bit_width,
    loom_vector_to_scalar_index_term_t* out_position);

iree_status_t loom_vector_to_scalar_build_single_bit_extract(
    loom_vector_to_scalar_state_t* state, loom_value_id_t lane,
    loom_type_t lane_type, loom_vector_to_scalar_index_term_t bit_shift,
    loom_value_id_t one_mask, loom_value_id_t* out_bit);

// Builds a terminal vector.extract without attempting producer
// rematerialization.
iree_status_t loom_vector_to_scalar_build_terminal_extract(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane);

iree_status_t loom_vector_to_scalar_build_lane(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane);

// Builds all scalar results of one mechanical vector lane program. Operand
// lanes are materialized once and shared by every result.
iree_status_t loom_vector_to_scalar_build_generic_lanes(
    loom_vector_to_scalar_state_t* state,
    loom_vector_to_scalar_index_list_t indices, uint16_t result_count,
    loom_value_id_t* out_lanes);

// Materializes one logical lane, reusing scalar operands for constructed
// vectors and selecting between them when the lane indices are dynamic.
// Indices have the source access's in-bounds precondition; this does not insert
// runtime bounds checks. Dense loads remain aggregate SSA values until their
// own memory legalization, and other reads cannot cross ordering barriers.
iree_status_t loom_vector_to_scalar_materialize_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t value,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_lane);

// Returns true when |value| has a root producer that can materialize a lane for
// |indices| without extracting |value| itself.
bool loom_vector_to_scalar_can_materialize_def_lane(
    const loom_module_t* module, loom_value_id_t value,
    const loom_matrix_fragment_layout_t* matrix_fragment_layout,
    loom_vector_to_scalar_index_list_t indices);

// Materializes one lane-local element of a physical vector.fragment.load
// payload according to |state->matrix_fragment_layout|. This emits the scalar
// logical load at the builder insertion point and does not apply read-motion
// checks; callers rewriting the load itself therefore preserve its authored
// memory snapshot. Returns false through |out_materialized| when the fragment
// role, carrier, or selected layout do not define the requested payload.
iree_status_t loom_vector_to_scalar_try_materialize_physical_fragment_load_lane(
    loom_vector_to_scalar_state_t* state, loom_op_t* load_op,
    loom_type_t vector_type, loom_vector_to_scalar_index_list_t indices,
    bool* out_materialized, loom_value_id_t* out_lane);

// Returns true when scalar lanes of |read_op| may be rebuilt immediately
// before |consumer_op| without crossing a source ordering boundary.
bool loom_vector_to_scalar_read_can_rematerialize_at(
    const loom_module_t* module, const loom_op_t* read_op,
    const loom_op_t* consumer_op);

iree_status_t loom_vector_to_scalar_materialize_linear_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t vector_value,
    loom_type_t vector_type, loom_vector_to_scalar_index_term_t ordinal,
    loom_value_id_t* out_lane);

iree_status_t loom_vector_to_scalar_insert_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t lane,
    loom_value_id_t aggregate, loom_type_t aggregate_type,
    loom_vector_to_scalar_index_list_t indices, loom_value_id_t* out_aggregate);

iree_status_t loom_vector_to_scalar_dim_bound(
    loom_vector_to_scalar_state_t* state, loom_type_t vector_type, uint8_t axis,
    loom_value_id_t* out_bound);

iree_status_t loom_vector_to_scalar_build_i1_and(
    loom_vector_to_scalar_state_t* state, loom_value_id_t lhs,
    loom_value_id_t rhs, loom_value_id_t* out_result);

iree_status_t loom_vector_to_scalar_build_select_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t condition,
    loom_value_id_t true_lane, loom_value_id_t false_lane,
    loom_value_id_t* out_lane);

// Resolves structural identities/inserts and materializes the selected lane
// when its producer can be rematerialized here. Updates |inout_value| to the
// resolved producer value even when not materialized, so a consumer can expand
// a retained memory snapshot at its definition without rediscovering the path.
iree_status_t loom_vector_to_scalar_try_materialize_def_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* inout_value,
    loom_vector_to_scalar_index_list_t indices, bool* out_materialized,
    loom_value_id_t* out_lane);

iree_status_t loom_vector_to_scalar_build_literal_splat_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_lane);

iree_status_t loom_vector_to_scalar_build_poison_lane(
    loom_vector_to_scalar_state_t* state, loom_value_id_t* out_lane);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_TRANSFORMS_VECTOR_TO_SCALAR_LANES_H_
