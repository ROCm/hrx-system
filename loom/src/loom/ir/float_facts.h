// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Width-aware floating-point value fact construction and transfer.

#ifndef LOOM_IR_FLOAT_FACTS_H_
#define LOOM_IR_FLOAT_FACTS_H_

#include "loom/ir/facts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef float (*loom_float_unary_f32_fn_t)(float input);
typedef double (*loom_float_unary_f64_fn_t)(double input);
typedef float (*loom_float_unary_data_f32_fn_t)(float input,
                                                const void* user_data);
typedef double (*loom_float_unary_data_f64_fn_t)(double input,
                                                 const void* user_data);
typedef float (*loom_float_binary_f32_fn_t)(float lhs, float rhs);
typedef double (*loom_float_binary_f64_fn_t)(double lhs, double rhs);

typedef enum loom_float_sign_e {
  LOOM_FLOAT_SIGN_POSITIVE,
  LOOM_FLOAT_SIGN_NEGATIVE,
  LOOM_FLOAT_SIGN_EITHER,
} loom_float_sign_t;

// Classifies the sign bit of numeric values, including signed zeros. A
// numeric range alone makes no claim about the sign of a possible NaN.
loom_float_sign_t loom_float_sign_from_facts(loom_scalar_type_t type,
                                             const loom_value_facts_t* input);

typedef enum loom_float_minmax_kind_e {
  LOOM_FLOAT_MINMAX_MINIMUM = 0,
  LOOM_FLOAT_MINMAX_MAXIMUM = 1,
  LOOM_FLOAT_MINMAX_MINNUM = 2,
  LOOM_FLOAT_MINMAX_MAXNUM = 3,
} loom_float_minmax_kind_t;

typedef enum loom_float_clamp_kind_e {
  LOOM_FLOAT_CLAMP_ORDERED = 0,
  LOOM_FLOAT_CLAMP_NUMBER = 1,
  LOOM_FLOAT_CLAMP_IEEE = 2,
} loom_float_clamp_kind_t;

typedef enum loom_float_turns_kind_e {
  LOOM_FLOAT_TURNS_SIN = 0,
  LOOM_FLOAT_TURNS_COS = 1,
  LOOM_FLOAT_HALF_TURNS_SIN = 2,
  LOOM_FLOAT_HALF_TURNS_COS = 3,
} loom_float_turns_kind_t;

typedef enum loom_float_integer_conversion_kind_e {
  // Interpret the integer side of a conversion as signed.
  LOOM_FLOAT_INTEGER_CONVERSION_SIGNED = 0,
  // Interpret the integer side of a conversion as unsigned raw bits.
  LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED = 1,
} loom_float_integer_conversion_kind_t;

// Subnormal-handling permissions carried by a floating-point conversion.
typedef struct loom_float_conversion_policy_t {
  // Whether a subnormal input may be replaced by its corresponding signed zero.
  bool may_flush_input_subnormal;
  // Whether a subnormal rounded result may be replaced by its signed zero.
  bool may_flush_result_subnormal;
} loom_float_conversion_policy_t;

// Returns exact floating-point facts after rounding |value| to |scalar_type|.
// The compact fact payload stores the rounded value as a host double; callers
// must continue to provide the declared scalar type when interpreting it.
loom_value_facts_t loom_value_facts_exact_float(loom_scalar_type_t scalar_type,
                                                double value);

typedef struct loom_float_interval_t {
  // Inclusive lower binary64 encoding among numeric alternatives.
  int64_t lower;
  // Inclusive upper binary64 encoding among numeric alternatives.
  int64_t upper;
} loom_float_interval_t;

// Returns the inclusive binary64 endpoints of the numeric alternatives, even
// when NaN is also possible. Floating classification identifies the NaN case.
loom_float_interval_t loom_value_facts_float_interval(
    loom_scalar_type_t type, const loom_value_facts_t* facts);

// Intersects a floating alias with a numeric literal in its source precision.
void loom_value_facts_refine_float_bound(loom_scalar_type_t type,
                                         loom_predicate_kind_t relation,
                                         loom_predicate_arg_tag_t tag,
                                         int64_t literal,
                                         loom_value_facts_t* facts);

// Intersects a floating alias with the possible numeric values of its peer.
void loom_value_facts_refine_float_relation(loom_scalar_type_t type,
                                            loom_predicate_kind_t relation,
                                            const loom_value_facts_t* other,
                                            loom_value_facts_t* facts);

// Returns facts bounding every result obtained by rounding a finite interval
// to |scalar_type|. Rounded endpoints are retained in the compact fact
// payload. An overflow in a format with infinities retains an infinite
// endpoint.
loom_value_facts_t loom_value_facts_make_float_range(
    loom_scalar_type_t scalar_type, double lo, double hi);

// Returns facts for the raw bit pattern of |scalar_type|, ignoring bits above
// its declared width. Non-NaN values are represented exactly. NaN payloads
// produce known-NaN facts because the compact fact representation intentionally
// does not retain NaN payload bits.
bool loom_value_facts_from_float_bits(loom_scalar_type_t scalar_type,
                                      uint64_t bits,
                                      loom_value_facts_t* out_facts);

// Returns a non-materializable fact proving that a floating-point value is NaN.
// This represents raw NaN payloads that cannot be retained in the compact fact
// payload, such as signaling NaNs discovered through integer bitcasts.
loom_value_facts_t loom_value_facts_known_nan(void);

// Adds authored non-NaN/non-infinite result promises to floating-point facts.
// The two promises are independent; together they imply FINITE but say nothing
// about exact destination formats, signed zeros, or subnormals. Existing
// numeric payloads and execution distribution remain unchanged. Known
// nonfinite answers retain their ordinary classification even if a promise
// is violated, so the fact lattice never contains conflicting class bits.
void loom_value_facts_assume_float_class(loom_value_facts_t* facts,
                                         bool not_nan, bool not_inf);

// Evaluates a floating-width conversion under |policy|. Each policy field adds
// the flushed value to the permitted result set; it does not require flushing.
// All other rounding and special-value behavior remains exact.
void loom_value_facts_eval_float_conversion(
    loom_scalar_type_t source_type, loom_scalar_type_t result_type,
    loom_float_conversion_policy_t policy,
    const loom_value_facts_t* input_facts,
    loom_value_facts_t* out_result_facts);

// Upper bound on significant bits in a finite value, including the implicit
// leading bit. An exactly representable narrower format tightens the bound.
uint8_t loom_value_facts_float_precision(loom_scalar_type_t type,
                                         loom_value_facts_t facts);

// Extracts an exact floating-point value interpreted as |scalar_type|.
bool loom_value_facts_as_exact_float(loom_scalar_type_t scalar_type,
                                     loom_value_facts_t facts,
                                     double* out_value);

// Extracts the mathematical base-two exponent of an exact finite nonzero
// floating-point value whose magnitude is a power of two. Both positive and
// negative values are accepted; the sign does not affect |out_exponent|.
bool loom_value_facts_as_exact_power_of_two_float(
    loom_scalar_type_t scalar_type, loom_value_facts_t facts,
    int32_t* out_exponent);

// Returns inclusive bounds when every possible value is finite. Retained
// endpoints take precedence over the finite domain of the declared type and
// any formats known to represent the value exactly.
bool loom_value_facts_as_float_range(loom_scalar_type_t scalar_type,
                                     const loom_value_facts_t* facts,
                                     double* out_lo, double* out_hi);

// Returns whether the retained classes or numerical interval establish that
// the element is in a native logarithm's positive normal finite domain.
bool loom_value_facts_prove_positive_normal_finite(
    loom_scalar_type_t element_type, loom_value_facts_t facts);

// Returns true when the proven finite interval lies wholly within
// [minimum_value, maximum_value].
bool loom_value_facts_float_range_within(loom_scalar_type_t scalar_type,
                                         loom_value_facts_t facts,
                                         double minimum_value,
                                         double maximum_value);

// Projects the common numeric bounds and classes of floating elements onto an
// aggregate. The layout and execution distribution remain aggregate properties.
void loom_value_facts_project_float_elements(const loom_value_facts_t* elements,
                                             iree_host_size_t count,
                                             loom_value_facts_t* aggregate);

// Floating-point arm of the descending value-fact solver. Each open endpoint
// can become bounded once before an exact result terminates refinement.
loom_value_facts_t loom_value_facts_narrow_float(loom_scalar_type_t type,
                                                 loom_value_facts_t previous,
                                                 loom_value_facts_t next);

// Drops a retained numeric interval while preserving float-class and execution
// distribution facts. Used by widening when bounds continue to grow.
void loom_value_facts_drop_float_range(loom_value_facts_t* facts);

// Returns the exact floating-point value encoded in its declared scalar
// format. NaN facts without a retained payload are not exact bit patterns.
bool loom_value_facts_as_exact_float_bits(loom_scalar_type_t scalar_type,
                                          loom_value_facts_t facts,
                                          uint64_t* out_bits);

// Applies a width-specific operation and rounds once to |scalar_type|.
void loom_value_facts_eval_float_unary(loom_scalar_type_t scalar_type,
                                       const loom_value_facts_t* input,
                                       loom_float_unary_f32_fn_t f32_fn,
                                       loom_float_unary_f64_fn_t f64_fn,
                                       loom_value_facts_t* out_facts);
void loom_value_facts_eval_float_unary_data(
    loom_scalar_type_t scalar_type, const loom_value_facts_t* input,
    loom_float_unary_data_f32_fn_t f32_fn,
    loom_float_unary_data_f64_fn_t f64_fn, const void* user_data,
    loom_value_facts_t* out_facts);
void loom_value_facts_eval_float_binary(loom_scalar_type_t scalar_type,
                                        const loom_value_facts_t* lhs,
                                        const loom_value_facts_t* rhs,
                                        loom_float_binary_f32_fn_t f32_fn,
                                        loom_float_binary_f64_fn_t f64_fn,
                                        loom_value_facts_t* out_facts);

// Decomposes an input into its same-format fraction and signed i32 exponent.
// The fraction is never subnormal and retains the input's exact formats and
// special-value classes. Special values have exponent zero.
void loom_value_facts_eval_float_frexp(loom_scalar_type_t scalar_type,
                                       const loom_value_facts_t* input,
                                       loom_value_facts_t* out_fraction,
                                       loom_value_facts_t* out_exponent);

// Scales an exact floating input by an exact signed i32 exponent and rounds
// once to the source format. Requires the caller-owned nearest-even arithmetic
// environment with input and output subnormals preserved.
void loom_value_facts_eval_float_ldexp(loom_scalar_type_t scalar_type,
                                       const loom_value_facts_t* input,
                                       const loom_value_facts_t* exponent,
                                       loom_value_facts_t* out_facts);

// Evaluates a fused multiply-add with one rounding to |scalar_type|. Narrow
// results retain the contribution of addends lost in F32/F64 intermediates.
// Exact operand payloads have already been rounded to their declared type.
// Requires non-trapping round-to-nearest-even host arithmetic with subnormals
// preserved. The pass interpreter establishes this environment for compiler
// evaluation, including the host F32/F64 arithmetic evaluators.
void loom_value_facts_eval_float_fma(loom_scalar_type_t scalar_type,
                                     const loom_value_facts_t* a,
                                     const loom_value_facts_t* b,
                                     const loom_value_facts_t* c,
                                     loom_value_facts_t* out_facts);

// Evaluates sine or cosine over turns with exact quarter-turn range reduction.
// Finite inputs preserve periodicity and produce exact cardinal values with
// OpenCL-compatible signed zeros. NaN and infinity produce arithmetic NaN. The
// caller must establish non-trapping round-to-nearest-even arithmetic with
// input and output subnormals preserved.
void loom_value_facts_eval_float_turns(loom_scalar_type_t scalar_type,
                                       loom_float_turns_kind_t kind,
                                       const loom_value_facts_t* input,
                                       loom_value_facts_t* out_facts);

// Transforms floating intervals and exact values by changing only their sign.
// An unknown sign admits either result sign. The compact facts retain no NaN
// payload identity.
void loom_value_facts_eval_float_negate(loom_scalar_type_t scalar_type,
                                        const loom_value_facts_t* input,
                                        loom_value_facts_t* out_facts);
void loom_value_facts_eval_float_abs(loom_scalar_type_t scalar_type,
                                     const loom_value_facts_t* input,
                                     loom_value_facts_t* out_facts);
void loom_value_facts_eval_float_copysign(loom_scalar_type_t scalar_type,
                                          const loom_value_facts_t* magnitude,
                                          const loom_value_facts_t* sign,
                                          loom_value_facts_t* out_facts);

// Applies structural IEEE minimum/maximum semantics without relying on host
// fmin/fmax behavior for signaling NaNs or opposite signed zeros.
void loom_value_facts_eval_float_minmax(loom_scalar_type_t scalar_type,
                                        loom_float_minmax_kind_t kind,
                                        const loom_value_facts_t* lhs,
                                        const loom_value_facts_t* rhs,
                                        loom_value_facts_t* out_facts);

// Applies one of Loom's three explicit clamp compositions. Finite bounds
// bound the result whenever the selected mode excludes a NaN result.
void loom_value_facts_eval_float_clamp(loom_scalar_type_t scalar_type,
                                       loom_float_clamp_kind_t kind,
                                       const loom_value_facts_t* value,
                                       const loom_value_facts_t* lower,
                                       const loom_value_facts_t* upper,
                                       loom_value_facts_t* out_facts);

// Truncates an exact floating-point value toward zero and, when representable
// under |kind|, returns its canonical |result_type| fact representation. I1
// results use 0/1; wider integers use their sign-extended bit pattern. NaN,
// infinity, and out-of-range values produce unknown facts without executing an
// undefined host floating-point-to-integer conversion.
void loom_value_facts_eval_float_to_integer(
    loom_scalar_type_t source_type, loom_scalar_type_t result_type,
    loom_float_integer_conversion_kind_t kind,
    const loom_value_facts_t* source_facts,
    loom_value_facts_t* out_result_facts);

// Returns the float formats that represent every integer in |source_facts|
// exactly, using the declared source width and signed/unsigned interpretation.
// Unlike exact-format facts on a rounded float result, this proves that the
// integer conversion itself loses no information. Integer ranges and known
// divisibility apply equally to scalar values and vector element envelopes.
loom_scalar_type_set_t loom_value_facts_integer_exact_float_types(
    loom_scalar_type_t source_type, loom_float_integer_conversion_kind_t kind,
    loom_value_facts_t source_facts);

// Converts an integer fact interval to a floating-point interval. The source
// interval is first constrained to its declared bit width. Unsigned conversion
// interprets negative integer facts as raw two's-complement payloads and falls
// back to the full unsigned domain only when an interval crosses zero. All
// finite results are integral, including when rounding changes parity.
void loom_value_facts_eval_integer_to_float(
    loom_scalar_type_t source_type, loom_scalar_type_t result_type,
    loom_float_integer_conversion_kind_t kind,
    const loom_value_facts_t* source_facts,
    loom_value_facts_t* out_result_facts);

// Reinterprets equal-width scalar encodings. Exact NaN bits retain their NaN
// classification without promising a particular payload. An integer interval
// confined to one sign and finite float encodings retains its numeric bounds.
void loom_value_facts_eval_scalar_bitcast(
    loom_scalar_type_t source_type, loom_scalar_type_t result_type,
    const loom_value_facts_t* source_facts,
    loom_value_facts_t* out_result_facts);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_IR_FLOAT_FACTS_H_
