// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Value facts: per-value dataflow analysis properties.
//
// A loom_value_facts_t is a 32-byte summary of what is known about an
// SSA value: integer or floating-point interval [lo, hi], largest known
// integer divisor, and cached predicate flags (non-negative, non-zero,
// power-of-two, floating-point classes, etc.).
//
// Facts are the building blocks of loom's always-on value analysis.
// They are maintained incrementally by the rewriter during
// canonicalization and propagated through arithmetic via transfer
// functions. Constants produce exact facts (lo == hi). Assume
// predicates tighten facts. Arithmetic transfer functions compute
// output facts from input facts.
//
// Transfer functions take facts by pointer and write the result into
// an output parameter. The output MAY alias one input for in-place
// accumulation (e.g., computing element counts by chaining muli):
//
//   loom_value_facts_t accumulator = loom_value_facts_exact_i64(1);
//   for (uint8_t i = 0; i < rank; ++i) {
//     loom_value_facts_t dim_facts = facts[dim_value_id];
//     loom_value_facts_muli(&accumulator, &dim_facts, &accumulator);
//   }

#ifndef LOOM_IR_FACTS_H_
#define LOOM_IR_FACTS_H_

#include <stdlib.h>
#include <string.h>

#include "iree/base/api.h"
#include "iree/base/internal/math.h"
#include "loom/ir/attribute.h"
#include "loom/ir/types.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Flags
//===----------------------------------------------------------------------===//

// Storage for cached predicate flags.
typedef uint32_t loom_value_fact_flags_t;

// Cached predicate flag bits derived from range, divisor, floating-point
// predicates, or target-independent execution distribution. Range flags are
// always consistent with the scalar range/divisor fields. Distribution flags
// describe the widest execution scope over which invocations observe the same
// SSA value, including observations after different iterations of a divergent
// loop. An op's per-execution distribution transfer alone does not establish
// uniformity at those observations; the fact owner also carries control
// context.
enum loom_value_fact_flag_bits_e {
  // The signed range lower bound is >= 0.
  LOOM_VALUE_FACT_NON_NEGATIVE = 1u << 0,
  // The value cannot be zero. This may be range-derived or asserted by a
  // nonzero predicate.
  LOOM_VALUE_FACT_NON_ZERO = 1u << 1,
  // The signed range lower bound is > 0. Implies NON_NEGATIVE and
  // NON_ZERO.
  LOOM_VALUE_FACT_POSITIVE = 1u << 2,
  // The value is known to be a power of two. Set by power_of_two() predicates
  // or when an exact value is a power of two. Preserved across
  // recompute_flags since it may come from predicates rather than
  // range analysis.
  LOOM_VALUE_FACT_POWER_OF_TWO = 1u << 3,
  // The range is a single point (range_lo == range_hi). The value is
  // a known compile-time constant. For integer types, range_lo is the
  // constant value. For float types, range_lo contains a host double carrying
  // the value rounded to its declared scalar type (see FLOAT flag).
  LOOM_VALUE_FACT_EXACT = 1u << 4,
  // The range is [0, 1]. Typical for i1 comparison results.
  LOOM_VALUE_FACT_BOOLEAN = 1u << 5,
  // The value has a floating-point type. A retained interval bounds its non-NaN
  // alternatives, including infinities. range_lo/range_hi encode binary64
  // endpoints rounded to the declared type. NOT_NAN rules out a separate NaN
  // alternative. An exact NaN uses both slots for its canonical payload.
  // EXACT identifies a single retained bit pattern. The declared type is
  // external to this compact summary and must accompany payload access. Float
  // class facts may exist without a retained interval.
  LOOM_VALUE_FACT_FLOAT = 1u << 6,
  // The value cannot be NaN. This may come from an exact float value or a
  // checked predicate; it is meaningful only for floating-point typed values.
  LOOM_VALUE_FACT_NOT_NAN = 1u << 11,
  // The value cannot be positive or negative infinity. This may come from an
  // exact float value or a checked predicate; it is meaningful only for
  // floating-point typed values.
  LOOM_VALUE_FACT_NOT_INF = 1u << 12,
  // The value cannot be NaN or infinity. This may come from an exact float
  // value or a checked predicate and implies NOT_NAN and NOT_INF.
  LOOM_VALUE_FACT_FINITE = 1u << 13,
  // The value cannot be a positive or negative subnormal number. This may come
  // from an exact float value or a storage contract that flushes subnormal
  // payloads to zero; it is meaningful only for floating-point typed values.
  LOOM_VALUE_FACT_NOT_SUBNORMAL = 1u << 23,
  // The value is known to be identical for every active lane in a subgroup.
  LOOM_VALUE_FACT_SUBGROUP_UNIFORM = 1u << 7,
  // The value may differ between active lanes observing it.
  LOOM_VALUE_FACT_LANE_VARYING = 1u << 8,
  // The i1 value is a lane mask/predicate rather than a scalar condition code.
  LOOM_VALUE_FACT_LANE_PREDICATE = 1u << 9,
  // The integer value encodes subgroup lane membership as one bit per lane.
  // This is independent of whether each lane observes the same mask value.
  LOOM_VALUE_FACT_SUBGROUP_LANE_MASK = 1u << 10,
  // The value is the full x-dimension workitem id domain for a kernel launch.
  // For floating-point facts, bits 14 through 19 instead encode the exact
  // destination float-type set queried through
  // loom_value_facts_exact_float_types(). Callers must not inspect these
  // physical bits directly.
  LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_X = 1u << 14,
  // The value is the full y-dimension workitem id domain for a kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_Y = 1u << 15,
  // The value is the full z-dimension workitem id domain for a kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_Z = 1u << 16,
  // The value is the full subgroup lane id domain for a kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_SUBGROUP_LANE = 1u << 17,
  // The value is the full x-dimension workgroup id domain for a kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_X = 1u << 18,
  // The value is the full y-dimension workgroup id domain for a kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_Y = 1u << 19,
  // The value is the full z-dimension workgroup id domain for a kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_Z = 1u << 20,
  // The float encoding has a clear sign bit, including at zero. Shares the
  // integer topology bit above; FLOAT distinguishes the two interpretations.
  LOOM_VALUE_FACT_FLOAT_SIGN_CLEAR = 1u << 20,
  // The floating-point value is known to be NaN. This does not imply EXACT:
  // facts derived from a raw signaling-NaN bit pattern intentionally preserve
  // the producing operation because the compact fact payload does not retain
  // NaN payload bits.
  LOOM_VALUE_FACT_NAN = 1u << 21,
  // The floating-point value is known to be positive or negative infinity.
  LOOM_VALUE_FACT_INF = 1u << 22,
  // The value is known to be identical for every invocation in a workgroup.
  // This implies SUBGROUP_UNIFORM and both bits are set together.
  LOOM_VALUE_FACT_WORKGROUP_UNIFORM = 1u << 24,
  // The value is the full x-dimension workgroup-cluster id domain for a
  // kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_X = 1u << 25,
  // Every finite floating alternative is an integer. NaN and infinity have
  // independent class facts. FLOAT distinguishes this bit from cluster X.
  LOOM_VALUE_FACT_FLOAT_INTEGRAL = 1u << 25,
  // The value is the full y-dimension workgroup-cluster id domain for a
  // kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_Y = 1u << 26,
  // The value is the full z-dimension workgroup-cluster id domain for a
  // kernel launch.
  LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_Z = 1u << 27,
  // The value is the full x-dimension within-cluster workgroup id domain.
  LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_X = 1u << 28,
  // The value is the full y-dimension within-cluster workgroup id domain.
  LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_Y = 1u << 29,
  // The value is the full z-dimension within-cluster workgroup id domain.
  LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_Z = 1u << 30,
};

// The value is known to be identical for every invocation in every workgroup
// of a workgroup cluster. This implies WORKGROUP_UNIFORM and SUBGROUP_UNIFORM,
// and all three bits are set together. Bit 31 is an unsigned integer constant
// instead of an enumerator because C requires enumerator values to fit in int.
#define LOOM_VALUE_FACT_CLUSTER_UNIFORM UINT32_C(0x80000000)

#define LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK                                \
  (LOOM_VALUE_FACT_SUBGROUP_UNIFORM | LOOM_VALUE_FACT_WORKGROUP_UNIFORM | \
   LOOM_VALUE_FACT_CLUSTER_UNIFORM)

#define LOOM_VALUE_FACT_DISTRIBUTION_MASK \
  (LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK | LOOM_VALUE_FACT_LANE_VARYING)

// Execution scope over which a value is proven identical. Larger values are
// stronger facts and satisfy queries for every smaller scope.
typedef enum loom_value_fact_uniform_scope_e {
  LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE = 0,
  LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP = 1,
  LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP = 2,
  LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER = 3,
} loom_value_fact_uniform_scope_t;

#define LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK                                   \
  (LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_X | LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_Y | \
   LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_Z |                                       \
   LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_X |                                      \
   LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_Y |                                      \
   LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_Z | LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_X | \
   LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_Y | LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_Z |   \
   LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_X |                              \
   LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_Y |                              \
   LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_Z |                              \
   LOOM_VALUE_FACT_TOPOLOGY_SUBGROUP_LANE)

// Floating-point semantic predicate facts. These may describe scalar values or
// shaped floating values when the predicate is known for every lane.
#define LOOM_VALUE_FACT_FLOAT_PREDICATE_MASK                           \
  (LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_NAN | LOOM_VALUE_FACT_INF | \
   LOOM_VALUE_FACT_NOT_NAN | LOOM_VALUE_FACT_NOT_INF |                 \
   LOOM_VALUE_FACT_FINITE | LOOM_VALUE_FACT_NOT_SUBNORMAL)

// Context-local extension payload ID. Zero means the fact has no extension.
typedef uint32_t loom_value_fact_extension_id_t;
#define LOOM_VALUE_FACT_EXTENSION_ID_NONE ((loom_value_fact_extension_id_t)0)

// Target-independent topology value family.
typedef enum loom_value_fact_topology_value_kind_e {
  // No topology value family is known.
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_NONE = 0,
  // Per-workitem coordinate within the current workgroup.
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID = 1,
  // Per-workgroup coordinate within the current dispatch grid.
  // For clustered launches and a selected axis, this is reconstructed as
  // cluster.id * cluster.size + cluster.workgroup.id.
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID = 2,
  // Per-subgroup-lane coordinate within the current subgroup.
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_SUBGROUP_LANE_ID = 3,
  // Per-cluster coordinate within the dispatch cluster grid. Together with a
  // same-axis CLUSTER_WORKGROUP_ID, this decomposes WORKGROUP_ID according to
  // the selected static cluster size.
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID = 4,
  // Per-workgroup coordinate within the current workgroup cluster. Together
  // with a same-axis CLUSTER_ID, this decomposes WORKGROUP_ID according to the
  // selected static cluster size.
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_WORKGROUP_ID = 5,
  LOOM_VALUE_FACT_TOPOLOGY_VALUE_COUNT_ = 6,
} loom_value_fact_topology_value_kind_t;

// Target-independent topology coordinate axis.
typedef enum loom_value_fact_topology_axis_e {
  LOOM_VALUE_FACT_TOPOLOGY_AXIS_X = 0,
  LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y = 1,
  LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z = 2,
  LOOM_VALUE_FACT_TOPOLOGY_AXIS_LANE = 3,
  LOOM_VALUE_FACT_TOPOLOGY_AXIS_COUNT_ = 4,
} loom_value_fact_topology_axis_t;

// Decoded topology fact domain.
typedef struct loom_value_fact_topology_domain_t {
  // Fact flag that uniquely identifies the topology domain.
  loom_value_fact_flags_t fact_flag;
  // Value family represented by the domain.
  loom_value_fact_topology_value_kind_t value_kind;
  // Coordinate axis represented by the domain.
  loom_value_fact_topology_axis_t axis;
  // Stable value-family spelling for structured diagnostics.
  iree_string_view_t value_kind_name;
  // Stable axis spelling for structured diagnostics.
  iree_string_view_t axis_name;
} loom_value_fact_topology_domain_t;

//===----------------------------------------------------------------------===//
// Struct
//===----------------------------------------------------------------------===//

// Per-value analysis facts. 32 bytes, cache-friendly for dense arrays.
typedef struct loom_value_facts_t {
  // Signed integer range [lo, hi], inclusive. Default (unknown):
  // [INT64_MIN, INT64_MAX]. For float types with a retained interval,
  // this contains the encoded host-double lower endpoint. The sentinel pair
  // [INT64_MIN, INT64_MAX] means no retained float interval. The declared type
  // is stored in the IR.
  int64_t range_lo;
  // Inclusive integer upper bound or encoded host-double float upper endpoint.
  // INT64_MAX represents an unbounded integer endpoint; paired with an
  // INT64_MIN lower payload it means no retained float interval.
  int64_t range_hi;

  // Known divisor (>= 1). Joining alternative values takes the GCD; applying
  // another multiple predicate takes the LCM when representable. Exact integer
  // constructors use |value| (or 1 for zero and INT64_MIN); predicate
  // refinement may retain a weaker divisor. Default (unknown): 1.
  int64_t known_divisor;

  // Cached predicate bitflags. Derived from range/divisor but cheaper
  // to test (single bit check vs. integer comparison).
  uint32_t flags;

  // One-based ID into the current fact context extension table. Zero means no
  // extension. Extension IDs are context-local and must only be interpreted by
  // APIs that receive the context that produced the facts.
  loom_value_fact_extension_id_t extension_id;
} loom_value_facts_t;

static_assert(sizeof(loom_value_facts_t) == 32,
              "loom_value_facts_t must be 32 bytes");

//===----------------------------------------------------------------------===//
// Constructors
//===----------------------------------------------------------------------===//

// Unknown facts: the conservative default. No information about the
// value beyond its type.
static inline loom_value_facts_t loom_value_facts_unknown(void) {
  loom_value_facts_t facts = {0};
  facts.range_lo = INT64_MIN;
  facts.range_hi = INT64_MAX;
  facts.known_divisor = 1;
  return facts;
}

// Exact integer value. Computes all flags from the value.
loom_value_facts_t loom_value_facts_exact_i64(int64_t value);

// Interprets a numeric predicate literal without rounding it to its subject.
loom_value_facts_t loom_value_facts_predicate_literal(
    loom_predicate_arg_tag_t tag, int64_t payload);

// General constructor: range with divisor. Computes flags from the
// range and divisor values.
loom_value_facts_t loom_value_facts_make(int64_t lo, int64_t hi,
                                         int64_t known_divisor);

// Narrows two sound overapproximations of the same value with finite descending
// height. Each integer endpoint may leave its type-domain extreme and cross
// each sign boundary once. Finite endpoints within the same sign class and
// nontrivial divisors are retained. Each floating endpoint can leave its open
// bound once. An exact value may replace a bounded interval; this is a terminal
// refinement. Independent predicates and uniformity may strengthen. Extension
// payloads are handled by the owning fact table, not this scalar transfer.
loom_value_facts_t loom_value_facts_narrow(loom_scalar_type_t scalar_type,
                                           loom_value_facts_t previous,
                                           loom_value_facts_t next);

// Returns the target-independent signed integer range represented by a scalar
// integer or address type. Returns false for floating-point scalar types.
bool loom_value_facts_scalar_type_domain(loom_scalar_type_t scalar_type,
                                         int64_t* out_lo, int64_t* out_hi);

// Clamps facts to an integer domain range, preserving independent predicates,
// divisibility, distribution, and extension facts. If the current facts are
// incompatible with the domain or describe a float, returns the domain as the
// conservative fact set for the value.
loom_value_facts_t loom_value_facts_clamp_domain(loom_value_facts_t facts,
                                                 int64_t lo, int64_t hi);

// Returns the topology domain encoded by |flags|. Exactly one topology domain
// bit must be present.
const loom_value_fact_topology_domain_t*
loom_value_fact_topology_domain_from_flags(loom_value_fact_flags_t flags);

// Returns the topology domain encoded by |facts|, if any.
const loom_value_fact_topology_domain_t* loom_value_facts_topology_domain(
    loom_value_facts_t facts);

// Returns the topology domain matching |value_kind| and |axis|, if any.
const loom_value_fact_topology_domain_t* loom_value_fact_topology_domain_lookup(
    loom_value_fact_topology_value_kind_t value_kind,
    loom_value_fact_topology_axis_t axis);

// Marks |facts| with the topology domain matching |value_kind| and |axis|.
// Returns false if the requested domain does not exist.
bool loom_value_facts_mark_topology_domain(
    loom_value_facts_t* facts, loom_value_fact_topology_value_kind_t value_kind,
    loom_value_fact_topology_axis_t axis);

// Returns the float types that can represent every finite value described by
// |facts| without changing its numerical value. Returns an empty set for
// integer facts. Float class predicates remain independent; consumers that
// require finite values must also query FINITE. Known nonfinite values satisfy
// every destination format because they introduce no finite value.
loom_scalar_type_set_t loom_value_facts_exact_float_types(
    loom_value_facts_t facts);

// Replaces the exact destination float-type set carried by |facts|. |facts|
// must describe a floating-point value. Non-float type bits in |types| are
// ignored.
void loom_value_facts_set_exact_float_types(loom_value_facts_t* facts,
                                            loom_scalar_type_set_t types);

// Returns true when every finite value described by |facts| is exactly
// representable in |type|.
static inline bool loom_value_facts_is_exact_float_type(
    loom_value_facts_t facts, loom_scalar_type_t type) {
  return loom_scalar_type_set_contains(
      loom_value_facts_exact_float_types(facts), type);
}

// Tightens facts to the dynamic extent domain. Extents are non-negative
// integer sizes; incompatible float or negative-only facts degrade to the
// conservative non-negative extent range.
loom_value_facts_t loom_value_facts_non_negative_extent(
    loom_value_facts_t facts);

// Returns the exact integer value masked to |bit_count| raw bits. This is
// useful for transfer functions whose semantics operate on two's-complement
// bit patterns instead of signed fact ranges.
bool loom_value_facts_as_exact_raw_bits(loom_value_facts_t facts,
                                        int32_t bit_count, uint64_t* out_bits);

// Returns exact facts for a zero-extended raw bit pattern. Returns false when
// the unsigned value cannot be represented in the signed i64 fact domain.
bool loom_value_facts_make_unsigned_raw_bits(uint64_t raw_bits,
                                             int32_t bit_count,
                                             loom_value_facts_t* out_facts);

// Returns exact facts for a sign-extended raw bit pattern.
loom_value_facts_t loom_value_facts_make_signed_raw_bits(uint64_t raw_bits,
                                                         int32_t bit_count);

// Returns facts for a signed extension from |source_bit_count|. Fixed-width
// integer facts already use their signed numeric domain except for logical i1
// facts, whose 0/1 domain is mapped to 0/-1. The source bit count comes from a
// verified fixed-width integer type.
loom_value_facts_t loom_value_facts_sign_extend(loom_value_facts_t source_facts,
                                                int32_t source_bit_count);

// Returns facts for an unsigned extension from |source_bit_count|. Fixed-width
// integer facts use a signed numeric domain, so ranges crossing zero
// conservatively become the complete unsigned source domain. The source bit
// count comes from a verified fixed-width integer type narrower than 63 bits.
loom_value_facts_t loom_value_facts_zero_extend(loom_value_facts_t source_facts,
                                                int32_t source_bit_count);

// Interprets a mathematical integer result modulo 2^bit_count, where bit_count
// is a fixed-width integer width in [1, 64]. One-bit results use [0, 1]; wider
// results use the signed domain. Retains exact values and non-crossing ranges,
// and reduces divisibility to the factors preserved by modular arithmetic.
loom_value_facts_t loom_value_facts_wrap_integer(
    loom_value_facts_t source_facts, int32_t bit_count);

// Interprets a mathematical integer result modulo 2^bit_count and returns its
// unsigned numeric facts. Widths through 63 retain exact unsigned values and
// bounded ranges. The fact lattice cannot represent the upper half of an
// unsigned 64-bit domain, so any result reaching that half conservatively
// becomes the complete nonnegative i64 envelope. |bit_count| is in [1, 64].
loom_value_facts_t loom_value_facts_wrap_unsigned_integer(
    loom_value_facts_t source_facts, int32_t bit_count);

// Returns conservative unsigned range facts for a value with |bit_count|
// meaningful bits.
loom_value_facts_t loom_value_facts_make_unsigned_bit_count_range(
    int64_t bit_count);

// Returns conservative signed range facts for a value with |bit_count|
// meaningful bits.
loom_value_facts_t loom_value_facts_make_signed_bit_count_range(
    int64_t bit_count);

// Extracts a fixed unsigned bitfield from an integer fact summary. Returns
// false for invalid transfer parameters or an exact unsigned result outside
// the signed i64 fact domain. Retains bounded ranges and divisibility through
// the shift and field truncation; unknown facts produce the width envelope.
bool loom_value_facts_extract_unsigned_bitfield(loom_value_facts_t source,
                                                int32_t source_bit_count,
                                                int64_t offset, int64_t width,
                                                loom_value_facts_t* out_facts);

// Extracts a fixed signed bitfield from an integer fact summary. Returns false
// only for invalid transfer parameters. Retains bounded ranges and divisibility
// through the shift and field truncation; unknown facts produce the width
// envelope. Signed one-bit fields extend to [-1, 0].
bool loom_value_facts_extract_signed_bitfield(loom_value_facts_t source,
                                              int32_t source_bit_count,
                                              int64_t offset, int64_t width,
                                              loom_value_facts_t* out_facts);

//===----------------------------------------------------------------------===//
// Predicates
//===----------------------------------------------------------------------===//

static inline bool loom_value_facts_is_exact(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_EXACT) != 0;
}

static inline bool loom_value_facts_is_non_negative(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_NON_NEGATIVE) != 0;
}

static inline bool loom_value_facts_is_non_zero(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_NON_ZERO) != 0;
}

static inline bool loom_value_facts_is_positive(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_POSITIVE) != 0;
}

static inline bool loom_value_facts_is_power_of_two(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_POWER_OF_TWO) != 0;
}

static inline bool loom_value_facts_is_boolean(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_BOOLEAN) != 0;
}

static inline bool loom_value_facts_is_float(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_FLOAT) != 0;
}

// Returns whether floating facts store explicit binary64 endpoints.
static inline bool loom_value_facts_has_float_endpoints(
    loom_value_facts_t facts) {
  return facts.range_lo != INT64_MIN || facts.range_hi != INT64_MAX;
}

static inline bool loom_value_facts_float_sign_clear(loom_value_facts_t facts) {
  return iree_all_bits_set(
      facts.flags, LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_FLOAT_SIGN_CLEAR);
}

static inline bool loom_value_facts_float_integral_when_finite(
    loom_value_facts_t facts) {
  return iree_all_bits_set(
      facts.flags, LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_FLOAT_INTEGRAL);
}

static inline bool loom_value_facts_is_nan(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_NAN) != 0;
}

static inline bool loom_value_facts_is_inf(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_INF) != 0;
}

static inline bool loom_value_facts_is_not_nan(loom_value_facts_t facts) {
  return (facts.flags & (LOOM_VALUE_FACT_NOT_NAN | LOOM_VALUE_FACT_FINITE)) !=
         0;
}

static inline bool loom_value_facts_is_not_inf(loom_value_facts_t facts) {
  return (facts.flags & (LOOM_VALUE_FACT_NOT_INF | LOOM_VALUE_FACT_FINITE)) !=
         0;
}

static inline bool loom_value_facts_is_finite(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_FINITE) != 0;
}

static inline bool loom_value_facts_is_not_subnormal(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_NOT_SUBNORMAL) != 0;
}

static inline loom_value_fact_uniform_scope_t loom_value_facts_uniform_scope(
    loom_value_facts_t facts) {
  if (iree_all_bits_set(facts.flags, LOOM_VALUE_FACT_CLUSTER_UNIFORM)) {
    return LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER;
  }
  if (iree_all_bits_set(facts.flags, LOOM_VALUE_FACT_WORKGROUP_UNIFORM)) {
    return LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP;
  }
  if (iree_all_bits_set(facts.flags, LOOM_VALUE_FACT_SUBGROUP_UNIFORM)) {
    return LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP;
  }
  return LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE;
}

static inline bool loom_value_facts_is_uniform_at_scope(
    loom_value_facts_t facts, loom_value_fact_uniform_scope_t scope) {
  return loom_value_facts_uniform_scope(facts) >= scope;
}

static inline bool loom_value_facts_is_subgroup_uniform(
    loom_value_facts_t facts) {
  return loom_value_facts_is_uniform_at_scope(
      facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP);
}

static inline bool loom_value_facts_is_workgroup_uniform(
    loom_value_facts_t facts) {
  return loom_value_facts_is_uniform_at_scope(
      facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP);
}

static inline bool loom_value_facts_is_cluster_uniform(
    loom_value_facts_t facts) {
  return loom_value_facts_is_uniform_at_scope(
      facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER);
}

static inline bool loom_value_facts_is_lane_varying(loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_LANE_VARYING) != 0;
}

static inline bool loom_value_facts_is_lane_predicate(
    loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_LANE_PREDICATE) != 0;
}

static inline bool loom_value_facts_is_subgroup_lane_mask(
    loom_value_facts_t facts) {
  return (facts.flags & LOOM_VALUE_FACT_SUBGROUP_LANE_MASK) != 0;
}

static inline void loom_value_facts_mark_uniform_at_scope(
    loom_value_facts_t* facts, loom_value_fact_uniform_scope_t scope) {
  facts->flags &=
      ~(LOOM_VALUE_FACT_DISTRIBUTION_MASK | LOOM_VALUE_FACT_LANE_PREDICATE);
  if (scope >= LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP) {
    facts->flags |= LOOM_VALUE_FACT_SUBGROUP_UNIFORM;
  }
  if (scope >= LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP) {
    facts->flags |= LOOM_VALUE_FACT_WORKGROUP_UNIFORM;
  }
  if (scope >= LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER) {
    facts->flags |= LOOM_VALUE_FACT_CLUSTER_UNIFORM;
  }
}

static inline void loom_value_facts_mark_subgroup_uniform(
    loom_value_facts_t* facts) {
  loom_value_facts_mark_uniform_at_scope(
      facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_SUBGROUP);
}

static inline void loom_value_facts_mark_workgroup_uniform(
    loom_value_facts_t* facts) {
  loom_value_facts_mark_uniform_at_scope(
      facts, LOOM_VALUE_FACT_UNIFORM_SCOPE_WORKGROUP);
}

static inline void loom_value_facts_mark_cluster_uniform(
    loom_value_facts_t* facts) {
  loom_value_facts_mark_uniform_at_scope(facts,
                                         LOOM_VALUE_FACT_UNIFORM_SCOPE_CLUSTER);
}

static inline void loom_value_facts_mark_lane_varying(
    loom_value_facts_t* facts) {
  facts->flags &=
      ~(LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK | LOOM_VALUE_FACT_LANE_PREDICATE);
  facts->flags |= LOOM_VALUE_FACT_LANE_VARYING;
}

static inline void loom_value_facts_mark_lane_predicate(
    loom_value_facts_t* facts) {
  facts->flags &= ~(LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK |
                    LOOM_VALUE_FACT_SUBGROUP_LANE_MASK);
  facts->flags |= LOOM_VALUE_FACT_LANE_VARYING |
                  LOOM_VALUE_FACT_LANE_PREDICATE | LOOM_VALUE_FACT_BOOLEAN;
}

// Marks scalar predicates as lane predicates and other values as lane-varying.
static inline void loom_value_facts_mark_lane_distribution_for_type(
    loom_type_t type, loom_value_facts_t* facts) {
  if (loom_type_is_scalar(type) &&
      loom_type_element_type(type) == LOOM_SCALAR_TYPE_I1) {
    loom_value_facts_mark_lane_predicate(facts);
  } else {
    loom_value_facts_mark_lane_varying(facts);
  }
}

static inline void loom_value_facts_mark_subgroup_lane_mask(
    loom_value_facts_t* facts) {
  facts->flags &= ~LOOM_VALUE_FACT_LANE_PREDICATE;
  facts->flags |= LOOM_VALUE_FACT_SUBGROUP_LANE_MASK;
}

// Applies the conservative execution-distribution transfer for a unary op. An
// exact result is cluster-uniform; otherwise lane-varying inputs produce
// lane-varying results and uniform inputs preserve their uniform scope.
void loom_value_facts_propagate_unary_distribution(loom_value_facts_t input,
                                                   loom_value_facts_t* out);

// Applies the conservative execution-distribution transfer for a binary op.
void loom_value_facts_propagate_binary_distribution(loom_value_facts_t lhs,
                                                    loom_value_facts_t rhs,
                                                    loom_value_facts_t* out);

// Applies the conservative execution-distribution transfer for a ternary op.
void loom_value_facts_propagate_ternary_distribution(loom_value_facts_t a,
                                                     loom_value_facts_t b,
                                                     loom_value_facts_t c,
                                                     loom_value_facts_t* out);

// Returns true when the integer fact domain proves the value is exactly zero.
static inline bool loom_value_facts_is_zero(loom_value_facts_t facts) {
  return !loom_value_facts_is_float(facts) && facts.range_lo == 0 &&
         facts.range_hi == 0;
}

// Returns true when the integer fact domain proves the value is false.
static inline bool loom_value_facts_is_false(loom_value_facts_t facts) {
  return loom_value_facts_is_zero(facts);
}

// Returns true when the integer fact domain proves the value is true.
static inline bool loom_value_facts_is_true(loom_value_facts_t facts) {
  return loom_value_facts_is_non_zero(facts);
}

static inline bool loom_value_facts_as_exact_i64(loom_value_facts_t facts,
                                                 int64_t* out_value) {
  if (!loom_value_facts_is_exact(facts) || loom_value_facts_is_float(facts)) {
    return false;
  }
  *out_value = facts.range_lo;
  return true;
}

// Returns the reservable maximum of a proven non-negative integer range.
// INT64_MAX denotes an unbounded range and is not a reservable maximum.
static inline bool loom_value_facts_as_non_negative_i64_maximum(
    loom_value_facts_t facts, int64_t* out_maximum) {
  if (loom_value_facts_is_float(facts) || facts.range_lo < 0 ||
      facts.range_hi == INT64_MAX) {
    return false;
  }
  *out_maximum = facts.range_hi;
  return true;
}

static inline bool loom_value_facts_as_exact_bool(loom_value_facts_t facts,
                                                  bool* out_value) {
  int64_t value = 0;
  if (!loom_value_facts_as_exact_i64(facts, &value)) {
    return false;
  }
  *out_value = value != 0;
  return true;
}

// Returns whether every represented integer is divisible by positive |divisor|.
static inline bool loom_value_facts_divisible_by(loom_value_facts_t facts,
                                                 int64_t divisor) {
  // Exact values carry more information than a retained divisor summary,
  // including zero and INT64_MIN whose canonical divisor is one.
  int64_t multiple = facts.known_divisor;
  loom_value_facts_as_exact_i64(facts, &multiple);
  return multiple % divisor == 0;
}

// Returns true if all values described by |facts| fit in a signed integer with
// |bit_count| bits. Unknown facts never fit sub-64-bit domains because that
// would permit silent narrowing.
static inline bool loom_value_facts_fit_signed_bit_count(
    loom_value_facts_t facts, uint8_t bit_count) {
  if (bit_count == 0 || loom_value_facts_is_float(facts)) {
    return false;
  }
  if (bit_count >= 64) {
    return true;
  }
  const int64_t minimum_value = -(INT64_C(1) << (bit_count - 1));
  const int64_t maximum_value = (INT64_C(1) << (bit_count - 1)) - 1;
  return facts.range_lo >= minimum_value && facts.range_hi <= maximum_value;
}

// Returns true if all values described by |facts| fit in an unsigned integer
// with |bit_count| bits. Facts use signed ranges, so any negative lower bound
// rejects the unsigned domain.
static inline bool loom_value_facts_fit_unsigned_bit_count(
    loom_value_facts_t facts, uint8_t bit_count) {
  if (bit_count == 0 || loom_value_facts_is_float(facts) ||
      facts.range_lo < 0) {
    return false;
  }
  if (bit_count >= 63) {
    return true;
  }
  const uint64_t maximum_value = (UINT64_C(1) << bit_count) - 1;
  return (uint64_t)facts.range_hi <= maximum_value;
}

// Returns true when reducing |facts| modulo the unsigned |bit_count| domain
// cannot change them. A nonexact range ending at the signed fact lattice's
// maximum may be a saturated mathematical result, so it cannot prove identity
// at the 63- or 64-bit boundary.
static inline bool loom_value_facts_unsigned_wrap_is_identity(
    loom_value_facts_t facts, uint8_t bit_count) {
  return loom_value_facts_fit_unsigned_bit_count(facts, bit_count) &&
         (bit_count < 63 || loom_value_facts_is_exact(facts) ||
          facts.range_hi != INT64_MAX);
}

// Returns true if the facts carry no information (full range, unit
// divisor, no flags).
static inline bool loom_value_facts_is_unknown(loom_value_facts_t facts) {
  return facts.range_lo == INT64_MIN && facts.range_hi == INT64_MAX &&
         facts.known_divisor == 1 && facts.flags == 0 &&
         facts.extension_id == LOOM_VALUE_FACT_EXTENSION_ID_NONE;
}

//===----------------------------------------------------------------------===//
// Comparison
//===----------------------------------------------------------------------===//

// Proves an unsigned ordered comparison (ULT, ULE, UGT, or UGE) from integer
// intervals in a common |bit_count| carrier (1..64). Each interval fits either
// the signed or unsigned carrier domain; the two operands may use different
// representations. Intervals crossing zero cover both unsigned extrema.
// Returns false when both Boolean outcomes remain possible.
bool loom_value_facts_unsigned_comparison_result(uint8_t predicate_kind,
                                                 uint8_t bit_count,
                                                 const loom_value_facts_t* lhs,
                                                 const loom_value_facts_t* rhs,
                                                 bool* out_result);

// Equality check for propagation damping. 32-byte memcmp.
static inline bool loom_value_facts_equal(loom_value_facts_t a,
                                          loom_value_facts_t b) {
  return memcmp(&a, &b, sizeof(loom_value_facts_t)) == 0;
}

//===----------------------------------------------------------------------===//
// Meet
//===----------------------------------------------------------------------===//

// Out-of-line floating-point arm of loom_value_facts_meet. Keeping this path
// out of the header avoids replicating interval decoding at integer-only join
// sites.
void loom_value_facts_meet_float(const loom_value_facts_t* a,
                                 const loom_value_facts_t* b,
                                 loom_value_facts_t* out);

// Predicates retained when an integer result is one of two input values. These
// can describe noncontiguous alternatives that their interval hull cannot.
// Zero is also a valid subgroup mask, independently of the active lane count.
static inline loom_value_fact_flags_t
loom_value_facts_common_integer_predicates(const loom_value_facts_t* a,
                                           const loom_value_facts_t* b) {
  loom_value_fact_flags_t flags =
      a->flags & b->flags &
      (LOOM_VALUE_FACT_NON_ZERO | LOOM_VALUE_FACT_POWER_OF_TWO |
       LOOM_VALUE_FACT_SUBGROUP_LANE_MASK);
  if ((loom_value_facts_is_subgroup_lane_mask(*a) &&
       loom_value_facts_is_zero(*b)) ||
      (loom_value_facts_is_zero(*a) &&
       loom_value_facts_is_subgroup_lane_mask(*b))) {
    flags |= LOOM_VALUE_FACT_SUBGROUP_LANE_MASK;
  }
  return flags;
}

// Exact zero is divisible by every positive divisor. Its stored divisor is one
// because the fact representation requires a positive value.
static inline int64_t loom_value_facts_common_divisor(
    const loom_value_facts_t* a, const loom_value_facts_t* b) {
  return loom_value_facts_is_zero(*a) ? b->known_divisor
         : loom_value_facts_is_zero(*b)
             ? a->known_divisor
             : iree_math_gcd_i64(a->known_divisor, b->known_divisor);
}

// Conservative join: widens range to the outer bounds, weakens divisor to the
// GCD, and retains predicates true for both inputs. Used at join points
// (scf.if yields, block arguments). The output may alias either input.
static inline void loom_value_facts_meet(const loom_value_facts_t* a,
                                         const loom_value_facts_t* b,
                                         loom_value_facts_t* out) {
  if (loom_value_facts_is_float(*a) || loom_value_facts_is_float(*b)) {
    loom_value_facts_meet_float(a, b, out);
    return;
  }

  loom_value_facts_t result = loom_value_facts_make(
      a->range_lo < b->range_lo ? a->range_lo : b->range_lo,
      a->range_hi > b->range_hi ? a->range_hi : b->range_hi,
      loom_value_facts_common_divisor(a, b));
  result.flags |= loom_value_facts_common_integer_predicates(a, b);
  if (loom_value_facts_is_lane_predicate(*a) ||
      loom_value_facts_is_lane_predicate(*b)) {
    loom_value_facts_mark_lane_predicate(&result);
  } else if (loom_value_facts_is_lane_varying(*a) ||
             loom_value_facts_is_lane_varying(*b)) {
    loom_value_facts_mark_lane_varying(&result);
  } else {
    const loom_value_fact_uniform_scope_t uniform_scope = iree_min(
        loom_value_facts_uniform_scope(*a), loom_value_facts_uniform_scope(*b));
    loom_value_facts_mark_uniform_at_scope(&result, uniform_scope);
  }
  *out = result;
}

//===----------------------------------------------------------------------===//
// Predicate application
//===----------------------------------------------------------------------===//

typedef enum loom_value_fact_predicate_conflict_kind_e {
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_NONE = 0,
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_RANGE = 1,
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_EXACT_I64 = 2,
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS = 3,
} loom_value_fact_predicate_conflict_kind_t;

typedef enum loom_value_fact_predicate_conflict_float_class_e {
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_NONE = 0,
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_NAN = 1,
  LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_INFINITY = 2,
} loom_value_fact_predicate_conflict_float_class_t;

typedef struct loom_value_fact_predicate_conflict_t {
  // Kind of contradiction proven by the fact lattice.
  loom_value_fact_predicate_conflict_kind_t kind;

  // Minimum known value from the incoming fact range.
  int64_t known_minimum;

  // Maximum known value from the incoming fact range.
  int64_t known_maximum;

  // Minimum value required by the predicate range.
  int64_t required_minimum;

  // Maximum value required by the predicate range.
  int64_t required_maximum;

  // Exact integer value proven by incoming facts.
  int64_t known_value;

  // Integer predicate parameter that conflicts with |known_value|.
  int64_t predicate_value;

  // Exact floating-point class that conflicts with a float predicate.
  loom_value_fact_predicate_conflict_float_class_t known_float_class;
} loom_value_fact_predicate_conflict_t;

// Recomputes the cached flags from range_lo, range_hi, and known_divisor.
// Preserves facts that are not derived from the integer range, such as
// predicate, floating-point type, and execution distribution flags.
void loom_value_facts_recompute_flags(loom_value_facts_t* facts);

// Tightens finite integer bounds to multiples of the known divisor and
// updates cached flags, preserving independent predicates and distribution.
// Floating-point facts and unbounded endpoints remain unchanged. Intervals
// containing no representable multiple stay conservative because the lattice
// has no empty set. A refinement cannot collapse an unbounded interval into
// an exact value by rounding its finite endpoint to the opposite sentinel.
void loom_value_facts_refine_divisible_range(loom_value_facts_t* facts);

// Intersects integer bounds with proven nonzero, positive-power-of-two, and
// divisibility predicates. Preserves independent facts and leaves floating
// facts unchanged. Unbounded upper endpoints remain unbounded, including for
// powers beyond the signed payload. Empty intersections retain the incoming
// summary because the numeric lattice has no bottom element.
void loom_value_facts_refine_predicate_range(loom_value_facts_t* facts);

// Returns true when |predicate| is statically impossible for |facts|. This is a
// validation query, not a transfer function: callers that accept user assumes
// should diagnose true results before applying the predicate to avoid turning
// provably empty facts into ordinary unknown facts.
bool loom_value_facts_predicate_conflict(
    loom_value_facts_t facts, const loom_predicate_t* predicate,
    loom_value_fact_predicate_conflict_t* out_conflict);

// Refines a scalar using a verified predicate. A floating literal endpoint
// is projected into the subject's representable domain before intersection.
void loom_value_facts_apply_predicate(loom_scalar_type_t type,
                                      loom_value_facts_t* facts,
                                      const loom_predicate_t* predicate);

// Refines integer bounds, divisibility, and flags from an integer predicate.
void loom_value_facts_apply_integer_predicate(
    loom_value_facts_t* facts, const loom_predicate_t* predicate);

// Refines either side of an integer equality or ordered relation. Equality
// combines bounds, divisibility, and numeric predicates; ordered relations
// tighten bounds using the counterpart's interval. Each destination retains its
// execution distribution, topology, and context-local extension identity.
// NULL result pointers leave that side read-only. Input facts are snapshots,
// allowing result pointers to alias their sources or each other.
// Returns false for predicate kinds that do not refine a pair of intervals.
bool loom_value_facts_refine_relation(uint8_t predicate_kind,
                                      loom_value_facts_t lhs_facts,
                                      loom_value_facts_t rhs_facts,
                                      loom_value_facts_t* lhs_result,
                                      loom_value_facts_t* rhs_result);

//===----------------------------------------------------------------------===//
// Transfer functions
//===----------------------------------------------------------------------===//
//
// Compute output facts from input facts for each arithmetic operation.
// The output pointer MAY alias one input for in-place accumulation
// (e.g., loom_value_facts_muli(&acc, &dim, &acc)). Do not alias both
// inputs with the output simultaneously.
//
// For exact inputs, these produce exact outputs (constant folding).
// For range inputs, they compute range bounds with checked arithmetic
// and fall back to unknown on overflow.

// Binary arithmetic.
void loom_value_facts_addi(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out);
void loom_value_facts_subi(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out);
void loom_value_facts_muli(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out);
// Unsigned division in a verified integer width in [1, 64]. Inputs and results
// use the declared signed fact representation, except i1 uses Boolean [0, 1]
// facts; arithmetic interprets their raw bits as unsigned.
void loom_value_facts_divui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);
// Signed division rounding toward zero in a verified width in [1, 64].
// Inputs are already in their signed carrier, except i1 uses Boolean [0, 1].
// Exact zero divisors and unrepresentable quotients produce unknown facts.
void loom_value_facts_divsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);
// Unsigned remainder with the same width and representation contract as
// divui.
void loom_value_facts_remui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);
// Proves that unsigned remainder returns the dividend unchanged. The same
// width and signed fact representation as divui apply; the proof excludes
// zero divisors and requires every dividend to be smaller than every divisor.
bool loom_value_facts_remui_is_identity(loom_value_facts_t lhs,
                                        loom_value_facts_t rhs,
                                        int32_t bit_count);
void loom_value_facts_remsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs,
                            loom_value_facts_t* out);

// Quotient semantics for inverse interval inference. Right shifts are floor
// division by a positive power of two, including arithmetic shifts of negative
// dividends. The scale operand is a divisor or a shift amount, respectively.
typedef enum loom_value_facts_quotient_kind_e {
  LOOM_VALUE_FACTS_QUOTIENT_DIVUI,
  LOOM_VALUE_FACTS_QUOTIENT_DIVSI,
  LOOM_VALUE_FACTS_QUOTIENT_CEILDIVUI,
  LOOM_VALUE_FACTS_QUOTIENT_CEILDIVSI,
  LOOM_VALUE_FACTS_QUOTIENT_FLOORDIVSI,
  LOOM_VALUE_FACTS_QUOTIENT_SHRUI,
  LOOM_VALUE_FACTS_QUOTIENT_SHRSI,
} loom_value_facts_quotient_kind_t;

// Returns an interval containing every dividend that can produce |quotient|
// for any |scale| in a verified integer width in [1, 64]. Inputs and results
// use signed fact representation, except i1 uses Boolean [0, 1]. Scale may be
// an interval; no assumption that it is constant or positive is implicit.
//
// This is a preimage, not multiplication of the quotient's endpoints: rounding
// residues, signed zero quotients, raw unsigned bits and wide products matter.
// Bounds saturate to the carrier; split intervals are conservatively widened.
// This lattice does not encode unreachable inputs. A possible zero divisor,
// invalid shift or signed quotient overflow yields the carrier domain, without
// assuming undefined behavior eliminates the corresponding input. The result
// carries no distribution or divisibility from the quotient.
loom_value_facts_t loom_value_facts_quotient_preimage(
    loom_value_facts_quotient_kind_t kind, int32_t bit_count,
    loom_value_facts_t quotient, loom_value_facts_t scale);

// Shifts retain interval and divisibility facts for bounded amounts in [0, 63].
// Left-shift ranges widen when the mathematical product may overflow; the
// modular wrapper then applies the destination carrier. Amounts outside the
// fact carrier yield unknown facts without assuming unreachable execution.
// A power-of-two source retains that guarantee when the result stays positive.
void loom_value_facts_shli(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out);
// Logical right shift in a verified integer width in [1, 64]. Interprets
// source facts as raw bits at that width; a nonzero shift clears the sign bit.
// Bounded amounts use endpoint ranges; out-of-domain amounts yield unknown.
void loom_value_facts_shrui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);
void loom_value_facts_shrsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs,
                            loom_value_facts_t* out);

// Fixed-width rotates are total: the signed amount is reduced modulo the
// verified integer width in [1, 64]. Exact operands produce exact raw-bit
// results; otherwise only execution distribution is retained.
void loom_value_facts_rotli(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);
void loom_value_facts_rotri(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);

// Bitwise AND retains the strongest power-of-two divisor from either input
// and rounds its upper bound down to that divisor.
void loom_value_facts_andi(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out);

// Bitwise OR retains the common power-of-two divisor and, for nonnegative
// operands, the maximum lower bound and a bit-width upper bound rounded down
// to that divisor. Either operand's nonzero proof survives, including
// predicate-derived proofs whose ranges span zero.
void loom_value_facts_ori(const loom_value_facts_t* lhs,
                          const loom_value_facts_t* rhs,
                          loom_value_facts_t* out);
// Bitwise XOR retains the common power-of-two divisor and, for nonnegative
// operands, a bit-width upper bound rounded down to that divisor.
void loom_value_facts_xori(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out);

// Signed minimum in the declared integer width (1 <= bit_count <= 64).
// Inputs and results use the declared signed fact domain, except i1 uses
// Boolean [0,1] facts with true ordered below false.
void loom_value_facts_minsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);

// Signed maximum with the same width and representation contract as minsi.
void loom_value_facts_maxsi(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs, int32_t bit_count,
                            loom_value_facts_t* out);

// Unsigned minimum of integer facts in their declared signed representation.
// Inputs and results use signed fact representation (Boolean [0,1] for i1),
// while comparison interprets their raw bits as unsigned.
void loom_value_facts_minui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs,
                            loom_value_facts_t* out);

// Unsigned maximum with the same representation contract as minui.
void loom_value_facts_maxui(const loom_value_facts_t* lhs,
                            const loom_value_facts_t* rhs,
                            loom_value_facts_t* out);

// Unary.
void loom_value_facts_negi(const loom_value_facts_t* input,
                           loom_value_facts_t* out);
void loom_value_facts_absi(const loom_value_facts_t* input,
                           loom_value_facts_t* out);
// Sign maps integer inputs to -1, 0, or 1 (Boolean inputs remain [0,1]).
void loom_value_facts_signi(const loom_value_facts_t* input,
                            loom_value_facts_t* out);

// Ternary: fused multiply-add (a*b + c).
void loom_value_facts_fmai(const loom_value_facts_t* a,
                           const loom_value_facts_t* b,
                           const loom_value_facts_t* c,
                           loom_value_facts_t* out);

//===----------------------------------------------------------------------===//
// Fixed-width modular transfer functions
//===----------------------------------------------------------------------===//
//
// These apply the corresponding integer operation modulo 2^bit_count. Unlike
// applying loom_value_facts_wrap_integer after a mathematical transfer, exact
// 64-bit overflow remains exact because raw-bit arithmetic happens before the
// mathematical fact domain can saturate. |bit_count| is a verified integer
// width in [1, 64]. Output may alias one input.

void loom_value_facts_addi_modular(const loom_value_facts_t* lhs,
                                   const loom_value_facts_t* rhs,
                                   int32_t bit_count, loom_value_facts_t* out);
void loom_value_facts_subi_modular(const loom_value_facts_t* lhs,
                                   const loom_value_facts_t* rhs,
                                   int32_t bit_count, loom_value_facts_t* out);
// Unsigned addition modulo 2^bit_count with an i1 carry result. The wrapped
// value uses the declared signed fact representation; carry is exactly one
// when the mathematical unsigned sum exceeds the declared width.
void loom_value_facts_addcarryui(const loom_value_facts_t* lhs,
                                 const loom_value_facts_t* rhs,
                                 int32_t bit_count, loom_value_facts_t* out_sum,
                                 loom_value_facts_t* out_carry);
// Unsigned subtraction modulo 2^bit_count with an i1 borrow result. Borrow is
// exactly one when the unsigned lhs is less than the unsigned rhs.
void loom_value_facts_subborrowui(const loom_value_facts_t* lhs,
                                  const loom_value_facts_t* rhs,
                                  int32_t bit_count,
                                  loom_value_facts_t* out_difference,
                                  loom_value_facts_t* out_borrow);
void loom_value_facts_muli_modular(const loom_value_facts_t* lhs,
                                   const loom_value_facts_t* rhs,
                                   int32_t bit_count, loom_value_facts_t* out);
void loom_value_facts_shli_modular(const loom_value_facts_t* lhs,
                                   const loom_value_facts_t* rhs,
                                   int32_t bit_count, loom_value_facts_t* out);
void loom_value_facts_negi_modular(const loom_value_facts_t* input,
                                   int32_t bit_count, loom_value_facts_t* out);
void loom_value_facts_absi_modular(const loom_value_facts_t* input,
                                   int32_t bit_count, loom_value_facts_t* out);
void loom_value_facts_fmai_modular(const loom_value_facts_t* a,
                                   const loom_value_facts_t* b,
                                   const loom_value_facts_t* c,
                                   int32_t bit_count, loom_value_facts_t* out);

//===----------------------------------------------------------------------===//
// Shaped type helpers
//===----------------------------------------------------------------------===//

// Computes facts for the element count of a shaped type.
//
// Static dimensions contribute exact factors. Dynamic dimensions are looked up
// in |value_facts| by their SSA value ID and intersected with the structural
// extent domain [0, INT64_MAX] before multiplication. Missing or malformed
// dynamic-dimension facts degrade to an unknown non-negative extent.
void loom_value_facts_element_count(loom_type_t type,
                                    const loom_value_facts_t* value_facts,
                                    iree_host_size_t value_fact_count,
                                    loom_value_facts_t* out_count);

// Returns the largest known divisor of the shaped type element count.
int64_t loom_value_facts_element_count_divisor(
    loom_type_t type, const loom_value_facts_t* value_facts,
    iree_host_size_t value_fact_count);

// Returns true when two shaped types are proven to have equal element counts.
//
// This is intentionally proof-oriented rather than similarity-oriented:
// structurally identical dimension lists are equal, and independently computed
// exact element counts with the same value are equal. Matching non-exact fact
// ranges are not enough to prove equality. Structural equality assumes both
// types use the same SSA value-id namespace; cross-module comparisons should
// rely on exact-count proof or a remap-aware caller.
bool loom_value_facts_element_counts_equal(
    loom_type_t lhs_type, const loom_value_facts_t* lhs_value_facts,
    iree_host_size_t lhs_value_fact_count, loom_type_t rhs_type,
    const loom_value_facts_t* rhs_value_facts,
    iree_host_size_t rhs_value_fact_count);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_IR_FACTS_H_
