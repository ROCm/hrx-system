// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-neutral representations used to evaluate semantic math recipes.

#ifndef LOOM_TRANSFORMS_MATH_EVALUATION_H_
#define LOOM_TRANSFORMS_MATH_EVALUATION_H_

#include "iree/base/api.h"
#include "loom/ir/module.h"
#include "loom/ops/vector/fragment.h"
#include "loom/ops/vector/ops.h"
#include "loom/rewrite/rewriter.h"
#include "loom/target/math_policy.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_math_evaluation_lane_ops_t loom_math_evaluation_lane_ops_t;

// Fixed-width evaluations import and export one physical packet, even
// for a scalar source or a one-lane suffix.
static inline bool loom_math_evaluation_has_fixed_width(
    loom_target_math_evaluation_kind_t kind) {
  return kind == LOOM_TARGET_MATH_EVALUATION_GROUPED_PRODUCT ||
         kind == LOOM_TARGET_MATH_EVALUATION_CALLABLE_PACKET;
}

typedef enum loom_math_evaluation_unary_op_e {
  LOOM_MATH_EVALUATION_UNARY_ABSF = 0,
  LOOM_MATH_EVALUATION_UNARY_EXP2F = 1,
  LOOM_MATH_EVALUATION_UNARY_LOG2F = 2,
  LOOM_MATH_EVALUATION_UNARY_SINTURNSF = 3,
  LOOM_MATH_EVALUATION_UNARY_COSTURNSF = 4,
  LOOM_MATH_EVALUATION_UNARY_LOGISTICF = 5,
  LOOM_MATH_EVALUATION_UNARY_TANHF = 6,
  LOOM_MATH_EVALUATION_UNARY_SQRTF = 7,
  LOOM_MATH_EVALUATION_UNARY_RSQRTF = 8,
  LOOM_MATH_EVALUATION_UNARY_SINF = 9,
  LOOM_MATH_EVALUATION_UNARY_COSF = 10,
  LOOM_MATH_EVALUATION_UNARY_ROUNDEVENF = 11,
  LOOM_MATH_EVALUATION_UNARY_NEGF = 12,
} loom_math_evaluation_unary_op_t;

typedef enum loom_math_evaluation_binary_op_e {
  LOOM_MATH_EVALUATION_BINARY_ADDF = 0,
  LOOM_MATH_EVALUATION_BINARY_SUBF = 1,
  LOOM_MATH_EVALUATION_BINARY_MULF = 2,
  LOOM_MATH_EVALUATION_BINARY_DIVF = 3,
  LOOM_MATH_EVALUATION_BINARY_COPYSIGNF = 4,
} loom_math_evaluation_binary_op_t;

// Changes the lane scalar type and preserves the complete evaluation shape.
static inline loom_type_t loom_math_evaluation_type_with_element(
    loom_type_t source_type, loom_scalar_type_t element_type) {
  loom_type_t result_type = source_type;
  result_type.header = loom_type_make_header(
      loom_type_kind(source_type), element_type, loom_type_rank(source_type),
      loom_type_flags(source_type));
  return result_type;
}

typedef struct loom_math_evaluation_value_t {
  // Value represented in the evaluation accumulator domain.
  loom_value_id_t accumulator;
  // Lazily materialized grouped-product operand, or invalid when absent.
  loom_value_id_t product;
} loom_math_evaluation_value_t;

typedef struct loom_math_scalar_arithmetic_t {
  // Correctly rounded binary addition.
  loom_symbol_ref_t add;
  // Correctly rounded binary multiplication.
  loom_symbol_ref_t multiply;
  // Single-rounding ternary multiply-add.
  loom_symbol_ref_t fused_multiply_add;
} loom_math_scalar_arithmetic_t;

typedef struct loom_math_evaluation_t {
  // Authored primary operand retained for source-fact queries.
  loom_value_id_t source_input;
  // Imported primary source operand.
  loom_math_evaluation_value_t input;
  // Imported secondary source operand for binary recipes.
  loom_math_evaluation_value_t secondary_input;
  // Authored source result type restored after recipe evaluation.
  loom_type_t source_result_type;
  // Type shared by evaluation constants and accumulator values.
  loom_type_t value_type;
  // Narrow operand type before grouped-product pairing.
  loom_type_t product_type;
  // Interleaved grouped-product operand type consumed by vector.dot2f.
  loom_type_t paired_product_type;
  // Number of logical elements represented by the source value.
  uint64_t source_element_count;
  // Matrix interpretation shared by source-shaped recipe constants. An invalid
  // row value denotes an ordinary scalar/vector evaluation.
  struct {
    // Optional leading block extent, or invalid for a rank-two matrix.
    loom_value_id_t blocks;
    // Logical matrix row extent retained from the input's fragment facts.
    loom_value_id_t rows;
    // Logical matrix column extent retained from the input's fragment facts.
    loom_value_id_t columns;
    // Operand or accumulator interpretation of the logical matrix.
    loom_vector_role_t role;
  } matrix;
  // Source fast-math flags forwarded to replacement floating-point ops.
  uint8_t fastmath_flags;
  // Target-authorized flags used only by recipe-internal operations.
  uint8_t recipe_fastmath_flags;
  // Source location copied to replacement operations.
  loom_location_id_t location;
  // Policy-selected representation descriptor.
  loom_target_math_evaluation_t descriptor;
  // Scalar or vector operation table for the selected representation.
  const loom_math_evaluation_lane_ops_t* lane_ops;
  // Optional out-of-line scalar operations for instruction-store-limited
  // targets.
  const loom_math_scalar_arithmetic_t* scalar_arithmetic;
  // Rewriter owning emitted operations and value facts.
  loom_rewriter_t* rewriter;
  // Lazily materialized zero in the accumulator domain.
  loom_value_id_t zero_accumulator;
  // Lazily materialized zero in the narrow product domain.
  loom_value_id_t zero_product;
} loom_math_evaluation_t;

// Changes the axes of a vector while preserving element type and lane order.
iree_status_t loom_math_evaluation_reshape(loom_builder_t* builder,
                                           loom_value_id_t input,
                                           loom_type_t input_type,
                                           loom_type_t result_type,
                                           loom_location_id_t location,
                                           loom_value_id_t* out_value);

// Count full packets and either a short vector or one packet per set bit of
// the tail length.
uint32_t loom_math_packet_count(uint32_t count, uint32_t width,
                                bool power_of_two);

// Number of lanes covered by the next packet of a nonempty interval.
uint32_t loom_math_packet_size(uint32_t remaining, uint32_t width,
                               bool power_of_two);

// Extracts the same interval from all operands. A scalar type requests
// scalar lanes directly, including for an isolated one-lane tail.
iree_status_t loom_math_packet_operands(loom_builder_t* builder,
                                        const loom_op_t* op,
                                        const loom_value_id_t* operands,
                                        loom_type_t type, int64_t offset,
                                        loom_value_id_t* out_inputs);

// Reassembles contiguous vector packets in logical lane order.
iree_status_t loom_math_packet_concat(loom_builder_t* builder,
                                      const loom_op_t* op, loom_type_t type,
                                      uint32_t packet_count,
                                      const loom_value_id_t* packets,
                                      loom_value_id_t* out_result);

// Fills the inactive lanes of each floating-point input with a shared zero
// suffix. Replaces each input with a packet of evaluation->value_type.
iree_status_t loom_math_evaluation_pad_packet(
    const loom_math_evaluation_t* evaluation, uint64_t inactive_lanes,
    uint16_t input_count, loom_value_id_t* inputs);

// Begins a scalar binary recipe in a private function with software arithmetic.
void loom_math_evaluation_initialize_scalar_function(
    loom_rewriter_t* rewriter, loom_type_t type, loom_value_id_t lhs,
    loom_value_id_t rhs, const loom_math_scalar_arithmetic_t* arithmetic,
    loom_location_id_t location, loom_math_evaluation_t* out_evaluation);

// Copies the first operand's matrix interpretation into |storage| for policy
// selection and evaluation. Returns NULL for ordinary scalar and vector lanes.
const loom_vector_fragment_fact_t* loom_math_evaluation_query_matrix(
    const loom_rewriter_t* rewriter, loom_target_math_lane_domain_t lane_domain,
    const loom_op_t* op, loom_vector_fragment_fact_t* storage);

// Imports one scalar, vector, or packet of |op|'s operands into the selected
// representation. The source op supplies arity and location. The packet
// supplies values and the type to restore when exporting the result.
iree_status_t loom_math_evaluation_initialize(
    loom_rewriter_t* rewriter, const loom_op_t* op,
    const loom_value_id_t* operands, loom_type_t source_result_type,
    uint8_t fastmath_flags, const loom_target_math_policy_decision_t* decision,
    const loom_vector_fragment_fact_t* matrix,
    loom_math_evaluation_t* out_evaluation);

// Calls a private arithmetic definition in the evaluation's lane domain.
iree_status_t loom_math_evaluation_call(
    loom_math_evaluation_t* evaluation, loom_symbol_ref_t callee,
    const loom_value_id_t* operands, uint16_t operand_count,
    loom_math_evaluation_value_t* out_value);

// Restores |value| to the authored source result type and shape.
iree_status_t loom_math_evaluation_export(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* value, loom_value_id_t* out_value);

// Builds an integer parameter with the same lane shape as the floating input.
iree_status_t loom_math_evaluation_build_i32_constant(
    loom_math_evaluation_t* evaluation, int32_t value,
    loom_value_id_t* out_value);

// Builds a uniform constant in the evaluation accumulator representation.
iree_status_t loom_math_evaluation_build_constant(
    loom_math_evaluation_t* evaluation, double value,
    loom_math_evaluation_value_t* out_value);

// Builds one scalar or lane-wise unary operation in the evaluation domain.
iree_status_t loom_math_evaluation_build_unary(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_unary_op_t unary_op,
    const loom_math_evaluation_value_t* input,
    loom_math_evaluation_value_t* out_value);

// Builds a square root where the caller relies on a NaN for negative inputs.
// Known nonnegative arguments can use the unary SQRTF primitive directly.
iree_status_t loom_math_evaluation_build_sqrt_or_nan(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input,
    loom_math_evaluation_value_t* out_value);

// Builds one scalar or lane-wise binary operation. Grouped-product evaluation
// routes multiplication through its narrow product representation.
iree_status_t loom_math_evaluation_build_binary(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_binary_op_t binary_op,
    loom_math_evaluation_value_t* lhs, loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* out_value);

// Divides directly or uses the packet reciprocal and product. Packet
// recipes keep the denominator and its inverse positive and normal and
// admit separate rounding of the reciprocal and product.
iree_status_t loom_math_evaluation_build_bounded_ratio(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t numerator,
    loom_math_evaluation_value_t denominator,
    loom_math_evaluation_value_t* out_value);

// Builds a product and sum permitting target-aware contraction. Recipes using
// this builder must admit both fused and separately rounded evaluation.
iree_status_t loom_math_evaluation_build_multiply_add(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* lhs,
    loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* accumulator,
    loom_math_evaluation_value_t* out_value);

// Evaluates a polynomial with coefficients in ascending power order.
// A stride of two evaluates the even or odd terms at the squared argument.
iree_status_t loom_math_evaluation_build_strided_polynomial(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* argument,
    const double* coefficients, int coefficient_count, int stride,
    loom_math_evaluation_value_t* out_value);

// Each Horner step permits the target to contract its multiply and add.
static inline iree_status_t loom_math_evaluation_build_polynomial(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* argument,
    const double* coefficients, int coefficient_count,
    loom_math_evaluation_value_t* out_value) {
  return loom_math_evaluation_build_strided_polynomial(
      evaluation, argument, coefficients, coefficient_count, 1, out_value);
}

// Builds a fused product and sum in the selected evaluation representation.
iree_status_t loom_math_evaluation_build_fma(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* lhs,
    loom_math_evaluation_value_t* rhs,
    const loom_math_evaluation_value_t* accumulator,
    loom_math_evaluation_value_t* out_value);

// Clamps |value| to uniform floating-point bounds.
iree_status_t loom_math_evaluation_build_clamp(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* value,
    double lower, double upper, loom_math_evaluation_value_t* out_value);

// Returns significand * 2^exponent, where the floating exponent is a
// representable i32 integer. Scaling includes gradual underflow.
iree_status_t loom_math_evaluation_build_integral_scale(
    loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t significand,
    loom_math_evaluation_value_t exponent,
    loom_math_evaluation_value_t* out_value);

// Compares two values with ordered-greater-or-equal semantics.
iree_status_t loom_math_evaluation_build_ordered_greater_equal(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value);

// Compares two values with ordered-greater semantics.
iree_status_t loom_math_evaluation_build_ordered_greater(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value);

// Compares two values with ordered-equal semantics.
iree_status_t loom_math_evaluation_build_ordered_equal(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, loom_value_id_t* out_value);

// Splits a value into a signed fraction and a shape-matched i32 exponent.
iree_status_t loom_math_evaluation_build_frexp(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* input,
    loom_math_evaluation_value_t* out_fraction, loom_value_id_t* out_exponent);

// Clears the low half of the significand. Two such heads multiply exactly.
iree_status_t loom_math_evaluation_build_product_head(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* value,
    loom_math_evaluation_value_t* out_value);

// Constructs 2^exponent for an integral exponent in the normal binary32 or
// binary64 range, directly in the destination encoding.
iree_status_t loom_math_evaluation_build_normal_power_of_two(
    loom_math_evaluation_t* evaluation, loom_math_evaluation_value_t* exponent,
    loom_math_evaluation_value_t* out_value);

// Shifts an IEEE encoding left by the specified bit count.
iree_status_t loom_math_evaluation_build_shifted_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, uint8_t count,
    loom_math_evaluation_value_t* out_value);

// Subtracts two IEEE encodings as integers and returns the resulting bits.
iree_status_t loom_math_evaluation_build_subtract_encodings(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs,
    loom_math_evaluation_value_t* out_value);

// Rounds |magnitude| times |slope| in minimum-subnormal units. The input
// and result must both be below twice the minimum normal in selected lanes.
// The slope is positive and less than two.
iree_status_t loom_math_evaluation_build_tiny_product(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* magnitude, double slope,
    loom_math_evaluation_value_t* out_value);

// Returns the smaller IEEE encoding in signed or unsigned integer order.
// This preserves sign bits and subnormals without floating-point comparison.
iree_status_t loom_math_evaluation_build_minimum_encoding(
    loom_math_evaluation_t* evaluation, const loom_math_evaluation_value_t* lhs,
    const loom_math_evaluation_value_t* rhs, bool is_signed,
    loom_math_evaluation_value_t* out_value);

// Caps a nonnegative magnitude in unsigned encoding order. Unordered magnitudes
// select the limit, so callers propagate NaNs from their original input.
iree_status_t loom_math_evaluation_build_capped_magnitude(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* magnitude, double limit,
    loom_math_evaluation_value_t* out_value);

// Applies an integer mask to each binary32 or binary64 encoding.
iree_status_t loom_math_evaluation_build_masked_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, int64_t mask,
    loom_math_evaluation_value_t* out_value);

// Clamps signed IEEE encodings between positive finite bounds. NaNs of either
// sign map to an endpoint, so every result is in the stated interval.
iree_status_t loom_math_evaluation_build_clamped_encoding(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, int64_t lower, int64_t upper,
    loom_math_evaluation_value_t* out_value);

// Replaces either zero encoding with |signed_zero| in the integer bit domain.
// Other encodings pass through unchanged, including subnormals and NaNs.
iree_status_t loom_math_evaluation_build_preserved_zero(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input,
    const loom_math_evaluation_value_t* signed_zero,
    loom_math_evaluation_value_t* out_value);

// Returns |finite_result| for a finite input and the canonical quiet NaN
// encoding otherwise. Classification observes the original arithmetic operand.
iree_status_t loom_math_evaluation_build_finite_result(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* finite_result,
    loom_math_evaluation_value_t* out_value);

// Tests the inclusive IEEE encoding interval between nonnegative bounds.
// Negative inputs, including -0, and unordered inputs are outside it.
iree_status_t loom_math_evaluation_build_magnitude_interval(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, double minimum, double maximum,
    loom_value_id_t* out_condition);

// Tests the same interval up to the largest finite value.
iree_status_t loom_math_evaluation_build_finite_interval(
    loom_math_evaluation_t* evaluation,
    const loom_math_evaluation_value_t* input, double minimum,
    loom_value_id_t* out_condition);

// Selects between two values using a scalar or lane-wise condition.
iree_status_t loom_math_evaluation_build_select(
    loom_math_evaluation_t* evaluation, loom_value_id_t condition,
    const loom_math_evaluation_value_t* true_value,
    const loom_math_evaluation_value_t* false_value,
    loom_math_evaluation_value_t* out_value);

static inline loom_value_id_t loom_math_evaluation_value_id(
    const loom_math_evaluation_value_t* value) {
  return value->accumulator;
}

static inline loom_math_evaluation_value_t loom_math_evaluation_value_from_id(
    loom_value_id_t value) {
  return (loom_math_evaluation_value_t){
      .accumulator = value,
      .product = LOOM_VALUE_ID_INVALID,
  };
}

static inline loom_math_evaluation_value_t loom_math_evaluation_value_invalid(
    void) {
  return loom_math_evaluation_value_from_id(LOOM_VALUE_ID_INVALID);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TRANSFORMS_MATH_EVALUATION_H_
