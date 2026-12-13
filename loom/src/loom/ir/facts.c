// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/facts.h"

#include <math.h>

#include "iree/base/internal/math.h"

// Float type ordinals 8 through 13 are encoded in fact flag bits 14 through
// 19. Integer facts use the same physical bits for mutually exclusive topology
// domains; LOOM_VALUE_FACT_FLOAT selects the interpretation.
#define LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_SHIFT 6
#define LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_MASK          \
  ((loom_value_fact_flags_t)LOOM_SCALAR_TYPE_SET_FLOAT \
   << LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_SHIFT)

static_assert((LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_MASK &
               ~LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK) == 0,
              "exact float type set must share topology-only flag bits");

// Computes flags from integer range facts. Does not set floating-point, float
// predicate, or execution distribution flags; those are preserved by the caller
// when appropriate.
static uint32_t loom_value_facts_compute_flags(int64_t lo, int64_t hi) {
  uint32_t flags = 0;
  if (lo == hi) {
    flags |= LOOM_VALUE_FACT_EXACT;
  }
  if (lo >= 0) {
    flags |= LOOM_VALUE_FACT_NON_NEGATIVE;
  }
  if (lo > 0 || hi < 0) {
    flags |= LOOM_VALUE_FACT_NON_ZERO;
  }
  if (lo > 0) {
    flags |= LOOM_VALUE_FACT_POSITIVE;
  }
  if (lo >= 0 && hi <= 1) {
    flags |= LOOM_VALUE_FACT_BOOLEAN;
  }
  // Power-of-two only provable for exact values from range alone.
  if (lo == hi && lo > 0 && (lo & (lo - 1)) == 0) {
    flags |= LOOM_VALUE_FACT_POWER_OF_TWO;
  }
  return flags;
}

static int64_t loom_value_facts_exact_i64_divisor(int64_t value) {
  // llabs(INT64_MIN) is undefined behavior. Use 1 as the conservative
  // divisor for the INT64_MIN and zero cases.
  return (value != 0 && value != INT64_MIN) ? llabs(value) : 1;
}

loom_value_facts_t loom_value_facts_narrow(loom_scalar_type_t scalar_type,
                                           loom_value_facts_t previous,
                                           loom_value_facts_t next) {
  loom_value_facts_t result;
  if (loom_value_facts_is_float(previous) || loom_value_facts_is_float(next)) {
    const bool keep_interval = loom_value_facts_has_float_endpoints(previous) &&
                               !loom_value_facts_is_exact(next);
    result = keep_interval ? previous : next;
    result.flags |=
        (previous.flags | next.flags) & LOOM_VALUE_FACT_FLOAT_PREDICATE_MASK;
    if (loom_value_facts_float_sign_clear(previous) ||
        loom_value_facts_float_sign_clear(next)) {
      result.flags |= LOOM_VALUE_FACT_FLOAT_SIGN_CLEAR;
    }
  } else {
    int64_t lower = INT64_MIN;
    int64_t upper = INT64_MAX;
    loom_value_facts_scalar_type_domain(scalar_type, &lower, &upper);
    const bool exact = loom_value_facts_is_exact(next);
    // Sign information can arrive after a finite bound, such as a view extent
    // becoming positive after its nonnegative domain was already established.
    // Each endpoint can cross zero and leave zero only once, preserving finite
    // descending height without freezing these independent predicates.
    const bool narrow_lower = exact || previous.range_lo <= lower ||
                              (previous.range_lo < 0 && next.range_lo >= 0) ||
                              (previous.range_lo == 0 && next.range_lo > 0);
    const bool narrow_upper = exact || previous.range_hi >= upper ||
                              (previous.range_hi > 0 && next.range_hi <= 0) ||
                              (previous.range_hi == 0 && next.range_hi < 0);
    result = loom_value_facts_make(
        narrow_lower ? iree_max(previous.range_lo, next.range_lo)
                     : previous.range_lo,
        narrow_upper ? iree_min(previous.range_hi, next.range_hi)
                     : previous.range_hi,
        exact || previous.known_divisor == 1 ? next.known_divisor
                                             : previous.known_divisor);
    result.flags |= (previous.flags | next.flags) &
                    (LOOM_VALUE_FACT_NON_ZERO | LOOM_VALUE_FACT_POWER_OF_TWO |
                     LOOM_VALUE_FACT_SUBGROUP_LANE_MASK);
    const uint32_t topology =
        previous.flags & LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK;
    result.flags |=
        topology ? topology : next.flags & LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK;
  }
  const loom_value_fact_uniform_scope_t uniform =
      iree_max(loom_value_facts_uniform_scope(previous),
               loom_value_facts_uniform_scope(next));
  if (uniform != LOOM_VALUE_FACT_UNIFORM_SCOPE_NONE) {
    loom_value_facts_mark_uniform_at_scope(&result, uniform);
  } else if (loom_value_facts_is_lane_predicate(previous) ||
             loom_value_facts_is_lane_predicate(next)) {
    loom_value_facts_mark_lane_predicate(&result);
  } else if (loom_value_facts_is_lane_varying(previous) ||
             loom_value_facts_is_lane_varying(next)) {
    loom_value_facts_mark_lane_varying(&result);
  }
  result.extension_id = LOOM_VALUE_FACT_EXTENSION_ID_NONE;
  return result;
}

void loom_value_facts_propagate_unary_distribution(loom_value_facts_t input,
                                                   loom_value_facts_t* out) {
  if (loom_value_facts_is_exact(*out)) {
    loom_value_facts_mark_cluster_uniform(out);
  } else if (loom_value_facts_is_lane_predicate(input) ||
             loom_value_facts_is_lane_varying(input)) {
    loom_value_facts_mark_lane_varying(out);
  } else {
    loom_value_facts_mark_uniform_at_scope(
        out, loom_value_facts_uniform_scope(input));
  }
}

void loom_value_facts_propagate_binary_distribution(loom_value_facts_t lhs,
                                                    loom_value_facts_t rhs,
                                                    loom_value_facts_t* out) {
  if (loom_value_facts_is_exact(*out)) {
    loom_value_facts_mark_cluster_uniform(out);
  } else if (loom_value_facts_is_lane_predicate(lhs) ||
             loom_value_facts_is_lane_predicate(rhs) ||
             loom_value_facts_is_lane_varying(lhs) ||
             loom_value_facts_is_lane_varying(rhs)) {
    loom_value_facts_mark_lane_varying(out);
  } else {
    const loom_value_fact_uniform_scope_t uniform_scope =
        iree_min(loom_value_facts_uniform_scope(lhs),
                 loom_value_facts_uniform_scope(rhs));
    loom_value_facts_mark_uniform_at_scope(out, uniform_scope);
  }
}

void loom_value_facts_propagate_ternary_distribution(loom_value_facts_t a,
                                                     loom_value_facts_t b,
                                                     loom_value_facts_t c,
                                                     loom_value_facts_t* out) {
  if (loom_value_facts_is_exact(*out)) {
    loom_value_facts_mark_cluster_uniform(out);
  } else if (loom_value_facts_is_lane_predicate(a) ||
             loom_value_facts_is_lane_predicate(b) ||
             loom_value_facts_is_lane_predicate(c) ||
             loom_value_facts_is_lane_varying(a) ||
             loom_value_facts_is_lane_varying(b) ||
             loom_value_facts_is_lane_varying(c)) {
    loom_value_facts_mark_lane_varying(out);
  } else {
    const loom_value_fact_uniform_scope_t uniform_scope =
        iree_min(loom_value_facts_uniform_scope(a),
                 iree_min(loom_value_facts_uniform_scope(b),
                          loom_value_facts_uniform_scope(c)));
    loom_value_facts_mark_uniform_at_scope(out, uniform_scope);
  }
}

// Finite binary64 endpoints order by magnitude within each sign, reversed for
// negatives. Ordering the encodings keeps -0 below +0 and distinguishes
// subnormals regardless of the host's floating-point mode.
static bool loom_float_endpoint_less(int64_t lhs, int64_t rhs) {
  return lhs < 0 && rhs < 0 ? lhs > rhs : lhs < rhs;
}

void loom_value_facts_meet_float(const loom_value_facts_t* a,
                                 const loom_value_facts_t* b,
                                 loom_value_facts_t* out) {
  // Preserve inputs before writing because meet permits an aliased output.
  const loom_value_facts_t lhs = *a;
  const loom_value_facts_t rhs = *b;
  *out = loom_value_facts_unknown();
  if (loom_value_facts_is_float(lhs) && loom_value_facts_is_float(rhs)) {
    out->flags = LOOM_VALUE_FACT_FLOAT |
                 (lhs.flags & rhs.flags &
                  (LOOM_VALUE_FACT_FLOAT_SIGN_CLEAR | LOOM_VALUE_FACT_NAN |
                   LOOM_VALUE_FACT_INF | LOOM_VALUE_FACT_NOT_NAN |
                   LOOM_VALUE_FACT_NOT_INF | LOOM_VALUE_FACT_FINITE |
                   LOOM_VALUE_FACT_NOT_SUBNORMAL |
                   LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_MASK));

    if (loom_value_facts_is_finite(*out) &&
        loom_value_facts_has_float_endpoints(lhs) &&
        loom_value_facts_has_float_endpoints(rhs)) {
      out->range_lo = loom_float_endpoint_less(lhs.range_lo, rhs.range_lo)
                          ? lhs.range_lo
                          : rhs.range_lo;
      out->range_hi = loom_float_endpoint_less(lhs.range_hi, rhs.range_hi)
                          ? rhs.range_hi
                          : lhs.range_hi;
    }
    if (loom_value_facts_is_exact(lhs) && loom_value_facts_is_exact(rhs) &&
        lhs.range_lo == rhs.range_lo && lhs.range_hi == rhs.range_hi) {
      out->range_lo = lhs.range_lo;
      out->range_hi = lhs.range_hi;
      out->flags |= LOOM_VALUE_FACT_EXACT;
    }
  }

  if (loom_value_facts_is_exact(*out)) {
    loom_value_facts_mark_cluster_uniform(out);
  } else if (loom_value_facts_is_lane_varying(lhs) ||
             loom_value_facts_is_lane_varying(rhs)) {
    loom_value_facts_mark_lane_varying(out);
  } else {
    const loom_value_fact_uniform_scope_t uniform_scope =
        iree_min(loom_value_facts_uniform_scope(lhs),
                 loom_value_facts_uniform_scope(rhs));
    loom_value_facts_mark_uniform_at_scope(out, uniform_scope);
  }
}

//===----------------------------------------------------------------------===//
// Constructors
//===----------------------------------------------------------------------===//

loom_value_facts_t loom_value_facts_exact_i64(int64_t value) {
  loom_value_facts_t facts = {0};
  facts.range_lo = value;
  facts.range_hi = value;
  facts.known_divisor = loom_value_facts_exact_i64_divisor(value);
  facts.flags = loom_value_facts_compute_flags(value, value);
  loom_value_facts_mark_cluster_uniform(&facts);
  return facts;
}

loom_value_facts_t loom_value_facts_make(int64_t lo, int64_t hi,
                                         int64_t known_divisor) {
  if (known_divisor < 1) {
    known_divisor = 1;
  }
  // Invalid range: fall back to unknown.
  if (lo > hi) {
    return loom_value_facts_unknown();
  }
  if (lo == hi) {
    known_divisor = loom_value_facts_exact_i64_divisor(lo);
  }
  loom_value_facts_t facts = {0};
  facts.range_lo = lo;
  facts.range_hi = hi;
  facts.known_divisor = known_divisor;
  facts.flags = loom_value_facts_compute_flags(lo, hi);
  return facts;
}

bool loom_value_facts_scalar_type_domain(loom_scalar_type_t scalar_type,
                                         int64_t* out_lo, int64_t* out_hi) {
  return loom_scalar_type_integer_domain(scalar_type, out_lo, out_hi);
}

static const loom_value_fact_topology_domain_t kValueFactTopologyDomains[] = {
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_X,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_X,
        .value_kind_name = IREE_SVL("workitem.id"),
        .axis_name = IREE_SVL("x"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_Y,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y,
        .value_kind_name = IREE_SVL("workitem.id"),
        .axis_name = IREE_SVL("y"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_WORKITEM_Z,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z,
        .value_kind_name = IREE_SVL("workitem.id"),
        .axis_name = IREE_SVL("z"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_X,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_X,
        .value_kind_name = IREE_SVL("workgroup.id"),
        .axis_name = IREE_SVL("x"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_Y,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y,
        .value_kind_name = IREE_SVL("workgroup.id"),
        .axis_name = IREE_SVL("y"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_WORKGROUP_Z,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKGROUP_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z,
        .value_kind_name = IREE_SVL("workgroup.id"),
        .axis_name = IREE_SVL("z"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_X,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_X,
        .value_kind_name = IREE_SVL("cluster.id"),
        .axis_name = IREE_SVL("x"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_Y,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y,
        .value_kind_name = IREE_SVL("cluster.id"),
        .axis_name = IREE_SVL("y"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_Z,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z,
        .value_kind_name = IREE_SVL("cluster.id"),
        .axis_name = IREE_SVL("z"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_X,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_WORKGROUP_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_X,
        .value_kind_name = IREE_SVL("cluster.workgroup.id"),
        .axis_name = IREE_SVL("x"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_Y,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_WORKGROUP_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Y,
        .value_kind_name = IREE_SVL("cluster.workgroup.id"),
        .axis_name = IREE_SVL("y"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_CLUSTER_WORKGROUP_Z,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_WORKGROUP_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_Z,
        .value_kind_name = IREE_SVL("cluster.workgroup.id"),
        .axis_name = IREE_SVL("z"),
    },
    {
        .fact_flag = LOOM_VALUE_FACT_TOPOLOGY_SUBGROUP_LANE,
        .value_kind = LOOM_VALUE_FACT_TOPOLOGY_VALUE_SUBGROUP_LANE_ID,
        .axis = LOOM_VALUE_FACT_TOPOLOGY_AXIS_LANE,
        .value_kind_name = IREE_SVL("subgroup.lane.id"),
        .axis_name = IREE_SVL("lane"),
    },
};

const loom_value_fact_topology_domain_t*
loom_value_fact_topology_domain_from_flags(loom_value_fact_flags_t flags) {
  if (iree_any_bit_set(flags, LOOM_VALUE_FACT_FLOAT)) {
    return NULL;
  }
  flags &= LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK;
  if (flags == 0 || (flags & (flags - 1)) != 0) {
    return NULL;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kValueFactTopologyDomains);
       ++i) {
    if (kValueFactTopologyDomains[i].fact_flag == flags) {
      return &kValueFactTopologyDomains[i];
    }
  }
  return NULL;
}

const loom_value_fact_topology_domain_t* loom_value_facts_topology_domain(
    loom_value_facts_t facts) {
  return loom_value_fact_topology_domain_from_flags(facts.flags);
}

const loom_value_fact_topology_domain_t* loom_value_fact_topology_domain_lookup(
    loom_value_fact_topology_value_kind_t value_kind,
    loom_value_fact_topology_axis_t axis) {
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kValueFactTopologyDomains);
       ++i) {
    const loom_value_fact_topology_domain_t* domain =
        &kValueFactTopologyDomains[i];
    if (domain->value_kind == value_kind && domain->axis == axis) {
      return domain;
    }
  }
  return NULL;
}

bool loom_value_facts_mark_topology_domain(
    loom_value_facts_t* facts, loom_value_fact_topology_value_kind_t value_kind,
    loom_value_fact_topology_axis_t axis) {
  IREE_ASSERT_ARGUMENT(facts);
  if (loom_value_facts_is_float(*facts)) {
    return false;
  }
  const loom_value_fact_topology_domain_t* domain =
      loom_value_fact_topology_domain_lookup(value_kind, axis);
  if (!domain) {
    return false;
  }
  facts->flags &= ~LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK;
  facts->flags |= domain->fact_flag;
  return true;
}

loom_scalar_type_set_t loom_value_facts_exact_float_types(
    loom_value_facts_t facts) {
  if (!loom_value_facts_is_float(facts)) {
    return LOOM_SCALAR_TYPE_SET_NONE;
  }
  return (loom_scalar_type_set_t)((facts.flags &
                                   LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_MASK) >>
                                  LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_SHIFT);
}

void loom_value_facts_set_exact_float_types(loom_value_facts_t* facts,
                                            loom_scalar_type_set_t types) {
  IREE_ASSERT_ARGUMENT(facts);
  IREE_ASSERT(loom_value_facts_is_float(*facts),
              "exact float types require a floating-point fact");
  facts->flags &= ~LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_MASK;
  facts->flags |= ((loom_value_fact_flags_t)(types & LOOM_SCALAR_TYPE_SET_FLOAT)
                   << LOOM_VALUE_FACT_EXACT_FLOAT_TYPE_SHIFT);
}

loom_value_facts_t loom_value_facts_clamp_domain(loom_value_facts_t facts,
                                                 int64_t lo, int64_t hi) {
  if (loom_value_facts_is_float(facts)) {
    return loom_value_facts_make(lo, hi, 1);
  }
  int64_t range_lo = iree_max(facts.range_lo, lo);
  int64_t range_hi = iree_min(facts.range_hi, hi);
  if (range_lo > range_hi) {
    return loom_value_facts_make(lo, hi, 1);
  }
  loom_value_facts_t result =
      loom_value_facts_make(range_lo, range_hi, facts.known_divisor);
  if (iree_any_bit_set(facts.flags, LOOM_VALUE_FACT_POWER_OF_TWO) &&
      range_hi > 0) {
    result.flags |= LOOM_VALUE_FACT_POWER_OF_TWO;
  }
  const uint32_t preserved_topology_flags =
      range_lo == facts.range_lo && range_hi == facts.range_hi
          ? facts.flags & LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK
          : 0;
  result.flags |=
      (facts.flags &
       (LOOM_VALUE_FACT_NON_ZERO | LOOM_VALUE_FACT_DISTRIBUTION_MASK |
        LOOM_VALUE_FACT_LANE_PREDICATE | LOOM_VALUE_FACT_SUBGROUP_LANE_MASK)) |
      preserved_topology_flags;
  result.extension_id = facts.extension_id;
  loom_value_facts_refine_predicate_range(&result);
  return result;
}

//===----------------------------------------------------------------------===//
// Raw integer bit helpers
//===----------------------------------------------------------------------===//

bool loom_value_facts_as_exact_raw_bits(loom_value_facts_t facts,
                                        int32_t bit_count, uint64_t* out_bits) {
  int64_t value = 0;
  if (bit_count <= 0 || bit_count > 64 ||
      !loom_value_facts_as_exact_i64(facts, &value)) {
    return false;
  }
  *out_bits = iree_math_mask_low_bits_u64((uint64_t)value, bit_count);
  return true;
}

bool loom_value_facts_make_unsigned_raw_bits(uint64_t raw_bits,
                                             int32_t bit_count,
                                             loom_value_facts_t* out_facts) {
  if (bit_count <= 0 || bit_count > 64) {
    return false;
  }
  uint64_t masked = iree_math_mask_low_bits_u64(raw_bits, bit_count);
  if (masked > (uint64_t)INT64_MAX) {
    return false;
  }
  *out_facts = loom_value_facts_exact_i64((int64_t)masked);
  return true;
}

static int64_t loom_value_facts_sign_extend_raw_bits(uint64_t raw_bits,
                                                     int32_t bit_count) {
  if (bit_count <= 0) {
    return 0;
  }
  const uint64_t masked = iree_math_mask_low_bits_u64(raw_bits, bit_count);
  const uint64_t sign_bit = UINT64_C(1) << (bit_count - 1);
  if ((masked & sign_bit) == 0) {
    return (int64_t)masked;
  }
  const int64_t signed_sign_bit =
      bit_count == 64 ? INT64_MIN : -(int64_t)sign_bit;
  return signed_sign_bit + (int64_t)(masked & (sign_bit - 1));
}

loom_value_facts_t loom_value_facts_make_signed_raw_bits(uint64_t raw_bits,
                                                         int32_t bit_count) {
  if (bit_count <= 0 || bit_count > 64) {
    return loom_value_facts_unknown();
  }
  return loom_value_facts_exact_i64(
      loom_value_facts_sign_extend_raw_bits(raw_bits, bit_count));
}

loom_value_facts_t loom_value_facts_sign_extend(loom_value_facts_t source_facts,
                                                int32_t source_bit_count) {
  if (source_bit_count != 1) {
    return source_facts;
  }

  uint64_t raw_bits = 0;
  loom_value_facts_t result_facts =
      loom_value_facts_as_exact_raw_bits(source_facts, 1, &raw_bits)
          ? loom_value_facts_make_signed_raw_bits(raw_bits, 1)
          : loom_value_facts_make(-1, 0, 1);
  result_facts.flags |= source_facts.flags & LOOM_VALUE_FACT_NON_ZERO;
  loom_value_facts_propagate_unary_distribution(source_facts, &result_facts);
  return result_facts;
}

loom_value_facts_t loom_value_facts_zero_extend(loom_value_facts_t source_facts,
                                                int32_t source_bit_count) {
  if (source_bit_count <= 0 || source_bit_count >= 63 ||
      loom_value_facts_is_float(source_facts)) {
    return loom_value_facts_unknown();
  }

  uint64_t raw_bits = 0;
  loom_value_facts_t result_facts = loom_value_facts_unknown();
  if (loom_value_facts_as_exact_raw_bits(source_facts, source_bit_count,
                                         &raw_bits)) {
    if (!loom_value_facts_make_unsigned_raw_bits(raw_bits, source_bit_count,
                                                 &result_facts)) {
      return loom_value_facts_unknown();
    }
    loom_value_facts_propagate_unary_distribution(source_facts, &result_facts);
    return result_facts;
  }

  const loom_value_facts_t source_domain =
      source_bit_count == 1
          ? loom_value_facts_make(0, 1, 1)
          : loom_value_facts_make_signed_bit_count_range(source_bit_count);
  const loom_value_facts_t clamped = loom_value_facts_clamp_domain(
      source_facts, source_domain.range_lo, source_domain.range_hi);
  if (clamped.range_lo >= 0) {
    return clamped;
  }

  const int64_t unsigned_extent = INT64_C(1) << source_bit_count;
  if (clamped.range_hi < 0) {
    result_facts = loom_value_facts_make(
        clamped.range_lo + unsigned_extent, clamped.range_hi + unsigned_extent,
        iree_math_gcd_i64(clamped.known_divisor, unsigned_extent));
  } else {
    // Zero extension cannot turn a nonzero source bit pattern into zero.
    result_facts = loom_value_facts_make(
        loom_value_facts_is_non_zero(clamped) ? 1 : 0, unsigned_extent - 1,
        iree_math_gcd_i64(clamped.known_divisor, unsigned_extent));
  }
  loom_value_facts_propagate_unary_distribution(source_facts, &result_facts);
  return result_facts;
}

loom_value_facts_t loom_value_facts_wrap_integer(
    loom_value_facts_t source_facts, int32_t bit_count) {
  const int64_t signed_maximum =
      bit_count == 64 ? INT64_MAX : (INT64_C(1) << (bit_count - 1)) - 1;
  const int64_t domain_lo = bit_count == 1 ? 0 : -signed_maximum - 1;
  const int64_t domain_hi = bit_count == 1 ? 1 : signed_maximum;
  // Unbounded endpoints may have come from overflow in the mathematical
  // transfer itself. Their odd divisor factors are not preserved by wrapping.
  if (source_facts.range_lo >= domain_lo &&
      source_facts.range_hi <= domain_hi &&
      !(bit_count == 64 && !loom_value_facts_is_exact(source_facts) &&
        (source_facts.range_lo == INT64_MIN ||
         source_facts.range_hi == INT64_MAX))) {
    return source_facts;
  }

  const int64_t wrapped_lo =
      bit_count == 1 ? (int64_t)((uint64_t)source_facts.range_lo & 1)
                     : loom_value_facts_sign_extend_raw_bits(
                           (uint64_t)source_facts.range_lo, bit_count);
  const int64_t wrapped_hi =
      bit_count == 1 ? (int64_t)((uint64_t)source_facts.range_hi & 1)
                     : loom_value_facts_sign_extend_raw_bits(
                           (uint64_t)source_facts.range_hi, bit_count);
  loom_value_facts_t result_facts;
  if (loom_value_facts_is_exact(source_facts)) {
    result_facts = loom_value_facts_exact_i64(wrapped_lo);
  } else {
    // gcd(divisor, 2^bit_count) is its bounded power-of-two factor.
    int64_t divisor = source_facts.known_divisor & -source_facts.known_divisor;
    if (bit_count < 63) {
      divisor = iree_min(divisor, INT64_C(1) << bit_count);
    }
    const uint64_t span =
        (uint64_t)source_facts.range_hi - (uint64_t)source_facts.range_lo;
    if (bit_count < 64 && span < (UINT64_C(1) << bit_count) &&
        wrapped_lo <= wrapped_hi) {
      result_facts = loom_value_facts_make(wrapped_lo, wrapped_hi, divisor);
    } else {
      result_facts = loom_value_facts_make(domain_lo, domain_hi, divisor);
    }
  }
  loom_value_facts_propagate_unary_distribution(source_facts, &result_facts);
  return result_facts;
}

loom_value_facts_t loom_value_facts_wrap_unsigned_integer(
    loom_value_facts_t source_facts, int32_t bit_count) {
  const int64_t domain_hi =
      bit_count >= 63 ? INT64_MAX : (INT64_C(1) << bit_count) - 1;
  const bool saturated_endpoint = bit_count >= 63 &&
                                  !loom_value_facts_is_exact(source_facts) &&
                                  (source_facts.range_lo == INT64_MIN ||
                                   source_facts.range_hi == INT64_MAX);
  if (loom_value_facts_unsigned_wrap_is_identity(source_facts,
                                                 (uint8_t)bit_count)) {
    return source_facts;
  }

  // Adding a multiple of 2^bit_count preserves only the source divisor's
  // bounded power-of-two factor.
  int64_t divisor = source_facts.known_divisor & -source_facts.known_divisor;
  if (bit_count < 63) {
    divisor = iree_min(divisor, INT64_C(1) << bit_count);
  }

  loom_value_facts_t result_facts;
  if (saturated_endpoint) {
    // A saturated bound may extend past the signed fact lattice endpoint. At
    // any unsigned width that can represent that endpoint, the hidden extent
    // may cross the modular boundary.
    result_facts = loom_value_facts_make(0, domain_hi, divisor);
  } else if (bit_count == 64) {
    // The upper half of U64 is outside the signed fact lattice. Any negative
    // value or interval crossing zero may reach it.
    result_facts = loom_value_facts_make(0, INT64_MAX, divisor);
  } else {
    const uint64_t extent = UINT64_C(1) << bit_count;
    const uint64_t mask = extent - 1;
    const uint64_t wrapped_lo = (uint64_t)source_facts.range_lo & mask;
    const uint64_t wrapped_hi = (uint64_t)source_facts.range_hi & mask;
    const uint64_t span =
        (uint64_t)source_facts.range_hi - (uint64_t)source_facts.range_lo;
    if (loom_value_facts_is_exact(source_facts)) {
      result_facts = loom_value_facts_exact_i64((int64_t)wrapped_lo);
    } else if (span < extent && wrapped_lo <= wrapped_hi) {
      result_facts = loom_value_facts_make((int64_t)wrapped_lo,
                                           (int64_t)wrapped_hi, divisor);
    } else {
      result_facts = loom_value_facts_make(0, domain_hi, divisor);
    }
  }
  loom_value_facts_propagate_unary_distribution(source_facts, &result_facts);
  return result_facts;
}

loom_value_facts_t loom_value_facts_make_unsigned_bit_count_range(
    int64_t bit_count) {
  if (bit_count <= 0 || bit_count > 63) {
    return loom_value_facts_unknown();
  }
  const int64_t maximum_value =
      bit_count == 63 ? INT64_MAX : (int64_t)((UINT64_C(1) << bit_count) - 1);
  return loom_value_facts_make(0, maximum_value, 1);
}

loom_value_facts_t loom_value_facts_make_signed_bit_count_range(
    int64_t bit_count) {
  if (bit_count <= 0 || bit_count > 64) {
    return loom_value_facts_unknown();
  }
  if (bit_count == 64) {
    return loom_value_facts_make(INT64_MIN, INT64_MAX, 1);
  }
  const int64_t minimum_value = -(INT64_C(1) << (bit_count - 1));
  const int64_t maximum_value = (INT64_C(1) << (bit_count - 1)) - 1;
  return loom_value_facts_make(minimum_value, maximum_value, 1);
}

static bool loom_value_facts_extract_bitfield(loom_value_facts_t source,
                                              int32_t source_bit_count,
                                              int64_t offset, int64_t width,
                                              bool signed_extract,
                                              loom_value_facts_t* out_facts) {
  if (offset < 0 || width <= 0 || source_bit_count <= 0 ||
      source_bit_count > 64 || offset > source_bit_count ||
      width > source_bit_count - offset || width > 64) {
    return false;
  }
  uint64_t source_bits = 0;
  if (!loom_value_facts_as_exact_raw_bits(source, source_bit_count,
                                          &source_bits)) {
    if (loom_value_facts_is_float(source) || (!signed_extract && width == 64)) {
      *out_facts = signed_extract
                       ? loom_value_facts_make_signed_bit_count_range(width)
                       : loom_value_facts_make_unsigned_bit_count_range(width);
      return true;
    }
    // Arithmetic shifting preserves signed interval order. Wrapping to the
    // field width then discards the sign fill, which lies above the field.
    // Reuse the modular transfer to retain ranges and divisibility without
    // claiming a narrow interval across a field's wrap or sign boundary.
    const loom_value_facts_t shift = loom_value_facts_exact_i64(offset);
    loom_value_facts_t shifted;
    loom_value_facts_shrsi(&source, &shift, &shifted);
    *out_facts =
        signed_extract
            ? loom_value_facts_wrap_integer(shifted, (int32_t)width)
            : loom_value_facts_wrap_unsigned_integer(shifted, (int32_t)width);
    if (signed_extract && width == 1) {
      // A signed one-bit field extends to -1 or 0, unlike the i1 fact domain.
      *out_facts = loom_value_facts_sign_extend(*out_facts, 1);
    }
    return true;
  }
  uint64_t field_bits =
      iree_math_mask_low_bits_u64(source_bits >> offset, (int32_t)width);
  if (signed_extract) {
    *out_facts =
        loom_value_facts_make_signed_raw_bits(field_bits, (int32_t)width);
    return true;
  }
  return loom_value_facts_make_unsigned_raw_bits(field_bits, (int32_t)width,
                                                 out_facts);
}

bool loom_value_facts_extract_unsigned_bitfield(loom_value_facts_t source,
                                                int32_t source_bit_count,
                                                int64_t offset, int64_t width,
                                                loom_value_facts_t* out_facts) {
  return loom_value_facts_extract_bitfield(source, source_bit_count, offset,
                                           width, false, out_facts);
}

bool loom_value_facts_extract_signed_bitfield(loom_value_facts_t source,
                                              int32_t source_bit_count,
                                              int64_t offset, int64_t width,
                                              loom_value_facts_t* out_facts) {
  return loom_value_facts_extract_bitfield(source, source_bit_count, offset,
                                           width, true, out_facts);
}

//===----------------------------------------------------------------------===//
// Flag recomputation
//===----------------------------------------------------------------------===//

void loom_value_facts_recompute_flags(loom_value_facts_t* facts) {
  // Preserve flags that come from external sources (predicates, not
  // range analysis).
  uint32_t preserved =
      facts->flags &
      (LOOM_VALUE_FACT_POWER_OF_TWO | LOOM_VALUE_FACT_FLOAT_PREDICATE_MASK |
       LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK | LOOM_VALUE_FACT_LANE_VARYING |
       LOOM_VALUE_FACT_LANE_PREDICATE | LOOM_VALUE_FACT_SUBGROUP_LANE_MASK |
       LOOM_VALUE_FACT_TOPOLOGY_DOMAIN_MASK);
  facts->flags =
      loom_value_facts_compute_flags(facts->range_lo, facts->range_hi) |
      preserved;
}

// A literal bound and a known divisor describe the same value. Tighten finite
// endpoints to possible multiples so consumers need not rediscover this fact.
void loom_value_facts_refine_divisible_range(loom_value_facts_t* facts) {
  const int64_t divisor = facts->known_divisor;
  if (divisor <= 1 || loom_value_facts_is_float(*facts)) {
    return;
  }
  int64_t lower = facts->range_lo;
  int64_t upper = facts->range_hi;
  if (lower != INT64_MIN) {
    const int64_t remainder = lower % divisor;
    const int64_t adjustment = remainder > 0 ? divisor - remainder : -remainder;
    if (!iree_checked_add_i64(lower, adjustment, &lower)) {
      return;
    }
  }
  if (upper != INT64_MAX) {
    const int64_t remainder = upper % divisor;
    const int64_t adjustment = remainder < 0 ? divisor + remainder : remainder;
    if (!iree_checked_sub_i64(upper, adjustment, &upper)) {
      return;
    }
  }
  // The lattice has no empty set. A rounded endpoint also cannot collide with
  // the opposite unbounded sentinel: [INT64_MAX, +inf] would look exact.
  if (lower > upper || lower == INT64_MAX || upper == INT64_MIN) {
    return;
  }
  facts->range_lo = lower;
  facts->range_hi = upper;
  facts->flags |= loom_value_facts_compute_flags(lower, upper);
}

void loom_value_facts_refine_predicate_range(loom_value_facts_t* facts) {
  if (loom_value_facts_is_float(*facts)) {
    return;
  }
  if (facts->flags & LOOM_VALUE_FACT_POWER_OF_TWO) {
    const uint64_t divisor = (uint64_t)facts->known_divisor;
    if ((divisor & (divisor - 1)) || facts->range_hi < 1) {
      return;
    }
    // A positive power of two is divisible by another positive integer only
    // when that divisor is a power of two no larger than the value.
    const uint64_t lower = iree_math_round_up_to_pow2_u64((uint64_t)iree_max(
        facts->known_divisor, iree_max(facts->range_lo, INT64_C(1))));
    int64_t upper = facts->range_hi;
    // The unbounded sentinel also covers the upper half of unsigned offsets.
    // Without a finite bound, the signed payload cannot cap their powers.
    if (upper != INT64_MAX) {
      upper = INT64_C(1) << (63 - iree_math_count_leading_zeros_u64(
                                      (uint64_t)upper));
    }
    if (lower > (uint64_t)upper) {
      return;
    }
    facts->range_lo = (int64_t)lower;
    facts->range_hi = upper;
    facts->flags |=
        loom_value_facts_compute_flags(facts->range_lo, facts->range_hi);
    return;
  }
  const int64_t previous_lower = facts->range_lo;
  const int64_t previous_upper = facts->range_hi;
  const uint32_t previous_flags = facts->flags;
  loom_value_facts_refine_divisible_range(facts);
  if (!(facts->flags & LOOM_VALUE_FACT_NON_ZERO)) {
    return;
  }
  if (facts->range_lo == 0 && facts->range_hi == 0) {
    // Divisibility may leave only zero, which an independent predicate
    // excludes.
    facts->range_lo = previous_lower;
    facts->range_hi = previous_upper;
    facts->flags = previous_flags;
    return;
  }
  if (facts->range_lo == 0 && facts->range_hi >= facts->known_divisor &&
      facts->known_divisor < INT64_MAX) {
    facts->range_lo = facts->known_divisor;
  } else if (facts->range_hi == 0 && facts->range_lo <= -facts->known_divisor) {
    facts->range_hi = -facts->known_divisor;
  }
  facts->flags |=
      loom_value_facts_compute_flags(facts->range_lo, facts->range_hi);
}

//===----------------------------------------------------------------------===//
// Comparison and predicate application
//===----------------------------------------------------------------------===//

bool loom_value_facts_unsigned_comparison_result(uint8_t predicate_kind,
                                                 uint8_t bit_count,
                                                 const loom_value_facts_t* lhs,
                                                 const loom_value_facts_t* rhs,
                                                 bool* out_result) {
  if (loom_value_facts_is_float(*lhs) || loom_value_facts_is_float(*rhs)) {
    return false;
  }
  switch ((loom_predicate_kind_t)predicate_kind) {
    case LOOM_PREDICATE_UGT:
    case LOOM_PREDICATE_UGE: {
      const loom_value_facts_t* temporary = lhs;
      lhs = rhs;
      rhs = temporary;
      break;
    }
    case LOOM_PREDICATE_ULT:
    case LOOM_PREDICATE_ULE:
      break;
    default:
      return false;
  }
  // Interpret both signed and unsigned fact ranges in the carrier's bit
  // pattern order. A signed interval crossing zero includes both extrema.
  const uint64_t mask =
      bit_count == 64 ? UINT64_MAX : (UINT64_C(1) << bit_count) - 1;
  const bool lhs_crosses_zero = lhs->range_lo < 0 && lhs->range_hi >= 0;
  const bool rhs_crosses_zero = rhs->range_lo < 0 && rhs->range_hi >= 0;
  const uint64_t lhs_lo = lhs_crosses_zero ? 0 : (uint64_t)lhs->range_lo & mask;
  const uint64_t lhs_hi =
      lhs_crosses_zero ? mask : (uint64_t)lhs->range_hi & mask;
  const uint64_t rhs_lo = rhs_crosses_zero ? 0 : (uint64_t)rhs->range_lo & mask;
  const uint64_t rhs_hi =
      rhs_crosses_zero ? mask : (uint64_t)rhs->range_hi & mask;
  const bool strict = predicate_kind == LOOM_PREDICATE_ULT ||
                      predicate_kind == LOOM_PREDICATE_UGT;
  const bool always_true = strict ? lhs_hi < rhs_lo : lhs_hi <= rhs_lo;
  const bool always_false = strict ? lhs_lo >= rhs_hi : lhs_lo > rhs_hi;
  if (!always_true && !always_false) {
    return false;
  }
  *out_result = always_true;
  return true;
}

static bool loom_value_facts_predicate_const_arg(
    const loom_predicate_t* predicate, uint8_t index, int64_t* out_value) {
  if (predicate->arg_count <= index ||
      predicate->arg_tags[index] != LOOM_PRED_ARG_CONST) {
    return false;
  }
  *out_value = predicate->args[index];
  return true;
}

static bool loom_value_facts_predicate_value_first_arg(
    const loom_predicate_t* predicate) {
  return predicate->arg_count >= 1 &&
         predicate->arg_tags[0] == LOOM_PRED_ARG_VALUE;
}

static bool loom_value_facts_unsigned_relation_holds(loom_predicate_kind_t kind,
                                                     int64_t lhs, int64_t rhs) {
  const uint64_t unsigned_lhs = (uint64_t)lhs;
  const uint64_t unsigned_rhs = (uint64_t)rhs;
  switch (kind) {
    case LOOM_PREDICATE_ULT:
      return unsigned_lhs < unsigned_rhs;
    case LOOM_PREDICATE_ULE:
      return unsigned_lhs <= unsigned_rhs;
    case LOOM_PREDICATE_UGT:
      return unsigned_lhs > unsigned_rhs;
    case LOOM_PREDICATE_UGE:
      return unsigned_lhs >= unsigned_rhs;
    default:
      return false;
  }
}

static bool loom_value_facts_predicate_required_range(
    const loom_predicate_t* predicate, int64_t* out_minimum,
    int64_t* out_maximum) {
  *out_minimum = INT64_MIN;
  *out_maximum = INT64_MAX;
  if (!loom_value_facts_predicate_value_first_arg(predicate)) {
    return false;
  }

  int64_t constant = 0;
  switch ((loom_predicate_kind_t)predicate->kind) {
    case LOOM_PREDICATE_EQ:
      if (!loom_value_facts_predicate_const_arg(predicate, 1, &constant)) {
        return false;
      }
      *out_minimum = constant;
      *out_maximum = constant;
      return true;
    case LOOM_PREDICATE_LT:
      if (!loom_value_facts_predicate_const_arg(predicate, 1, &constant)) {
        return false;
      }
      if (constant == INT64_MIN) {
        *out_minimum = INT64_MAX;
        *out_maximum = INT64_MIN;
        return true;
      }
      *out_maximum = constant - 1;
      return true;
    case LOOM_PREDICATE_LE:
      if (!loom_value_facts_predicate_const_arg(predicate, 1, &constant)) {
        return false;
      }
      *out_maximum = constant;
      return true;
    case LOOM_PREDICATE_GT:
      if (!loom_value_facts_predicate_const_arg(predicate, 1, &constant)) {
        return false;
      }
      if (constant == INT64_MAX) {
        *out_minimum = INT64_MAX;
        *out_maximum = INT64_MIN;
        return true;
      }
      *out_minimum = constant + 1;
      return true;
    case LOOM_PREDICATE_GE:
      if (!loom_value_facts_predicate_const_arg(predicate, 1, &constant)) {
        return false;
      }
      *out_minimum = constant;
      return true;
    case LOOM_PREDICATE_RANGE:
      if (!loom_value_facts_predicate_const_arg(predicate, 1, out_minimum) ||
          !loom_value_facts_predicate_const_arg(predicate, 2, out_maximum)) {
        return false;
      }
      return true;
    default:
      return false;
  }
}

static bool loom_value_facts_predicate_range_conflict(
    loom_value_facts_t facts, const loom_predicate_t* predicate,
    loom_value_fact_predicate_conflict_t* out_conflict) {
  int64_t required_minimum = INT64_MIN;
  int64_t required_maximum = INT64_MAX;
  if (!loom_value_facts_predicate_required_range(predicate, &required_minimum,
                                                 &required_maximum)) {
    return false;
  }
  if (required_minimum <= required_maximum &&
      required_maximum >= facts.range_lo &&
      required_minimum <= facts.range_hi) {
    return false;
  }
  if (out_conflict != NULL) {
    *out_conflict = (loom_value_fact_predicate_conflict_t){
        .kind = LOOM_VALUE_FACT_PREDICATE_CONFLICT_RANGE,
        .known_minimum = facts.range_lo,
        .known_maximum = facts.range_hi,
        .required_minimum = required_minimum,
        .required_maximum = required_maximum,
    };
  }
  return true;
}

static bool loom_value_facts_predicate_exact_i64_conflict(
    loom_value_facts_t facts, const loom_predicate_t* predicate,
    loom_value_fact_predicate_conflict_t* out_conflict) {
  int64_t known_value = 0;
  if (!loom_value_facts_as_exact_i64(facts, &known_value) ||
      !loom_value_facts_predicate_value_first_arg(predicate)) {
    return false;
  }

  int64_t predicate_value = 0;
  bool conflicts = false;
  switch ((loom_predicate_kind_t)predicate->kind) {
    case LOOM_PREDICATE_NE:
      conflicts = loom_value_facts_predicate_const_arg(predicate, 1,
                                                       &predicate_value) &&
                  known_value == predicate_value;
      break;
    case LOOM_PREDICATE_MULTIPLE_OF:
      conflicts = loom_value_facts_predicate_const_arg(predicate, 1,
                                                       &predicate_value) &&
                  predicate_value > 0 && known_value % predicate_value != 0;
      break;
    case LOOM_PREDICATE_POWER_OF_TWO:
      conflicts = known_value <= 0 || (known_value & (known_value - 1)) != 0;
      break;
    case LOOM_PREDICATE_ULT:
    case LOOM_PREDICATE_ULE:
    case LOOM_PREDICATE_UGT:
    case LOOM_PREDICATE_UGE:
      conflicts = loom_value_facts_predicate_const_arg(predicate, 1,
                                                       &predicate_value) &&
                  !loom_value_facts_unsigned_relation_holds(
                      predicate->kind, known_value, predicate_value);
      break;
    default:
      return false;
  }
  if (!conflicts) {
    return false;
  }

  if (out_conflict != NULL) {
    *out_conflict = (loom_value_fact_predicate_conflict_t){
        .kind = LOOM_VALUE_FACT_PREDICATE_CONFLICT_EXACT_I64,
        .known_minimum = facts.range_lo,
        .known_maximum = facts.range_hi,
        .known_value = known_value,
        .predicate_value = predicate_value,
    };
  }
  return true;
}

static bool loom_value_facts_predicate_float_conflict(
    loom_value_facts_t facts, const loom_predicate_t* predicate,
    loom_value_fact_predicate_conflict_t* out_conflict) {
  if (!loom_value_facts_predicate_value_first_arg(predicate)) {
    return false;
  }

  loom_value_fact_predicate_conflict_float_class_t float_class =
      LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_NONE;
  switch ((loom_predicate_kind_t)predicate->kind) {
    case LOOM_PREDICATE_NOT_NAN:
      if (loom_value_facts_is_nan(facts)) {
        float_class = LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_NAN;
      }
      break;
    case LOOM_PREDICATE_NOT_INF:
      if (loom_value_facts_is_inf(facts)) {
        float_class = LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_INFINITY;
      }
      break;
    case LOOM_PREDICATE_FINITE:
      if (loom_value_facts_is_nan(facts)) {
        float_class = LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_NAN;
      } else if (loom_value_facts_is_inf(facts)) {
        float_class = LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_INFINITY;
      }
      break;
    default:
      return false;
  }
  if (float_class == LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS_NONE) {
    return false;
  }

  if (out_conflict != NULL) {
    *out_conflict = (loom_value_fact_predicate_conflict_t){
        .kind = LOOM_VALUE_FACT_PREDICATE_CONFLICT_FLOAT_CLASS,
        .known_float_class = float_class,
    };
  }
  return true;
}

bool loom_value_facts_predicate_conflict(
    loom_value_facts_t facts, const loom_predicate_t* predicate,
    loom_value_fact_predicate_conflict_t* out_conflict) {
  if (out_conflict != NULL) {
    *out_conflict = (loom_value_fact_predicate_conflict_t){
        .kind = LOOM_VALUE_FACT_PREDICATE_CONFLICT_NONE,
    };
  }
  if (predicate == NULL) {
    return false;
  }
  if (loom_value_facts_is_float(facts)) {
    return loom_value_facts_predicate_float_conflict(facts, predicate,
                                                     out_conflict);
  }
  return loom_value_facts_predicate_range_conflict(facts, predicate,
                                                   out_conflict) ||
         loom_value_facts_predicate_exact_i64_conflict(facts, predicate,
                                                       out_conflict);
}

void loom_value_facts_apply_predicate(loom_value_facts_t* facts,
                                      const loom_predicate_t* predicate) {
  if (loom_value_facts_is_float(*facts)) {
    switch ((loom_predicate_kind_t)predicate->kind) {
      case LOOM_PREDICATE_EQ:
      case LOOM_PREDICATE_NE: {
        if (predicate->arg_count != 2 ||
            !loom_predicate_arg_is_literal(predicate->arg_tags[1])) {
          return;
        }
        // Zero and finiteness do not depend on rounding a mathematical i64.
        const double value = predicate->arg_tags[1] == LOOM_PRED_ARG_F64
                                 ? loom_predicate_f64_value(predicate->args[1])
                                 : (double)predicate->args[1];
        if (predicate->kind == LOOM_PREDICATE_EQ && !isnan(value)) {
          facts->flags |= LOOM_VALUE_FACT_NOT_NAN;
          if (isfinite(value)) {
            facts->flags |= LOOM_VALUE_FACT_NOT_INF | LOOM_VALUE_FACT_FINITE;
          }
        } else if (predicate->kind == LOOM_PREDICATE_NE) {
          const int64_t mask =
              predicate->arg_tags[1] == LOOM_PRED_ARG_F64 ? INT64_MAX : -1;
          if ((predicate->args[1] & mask) == 0) {
            facts->flags |= LOOM_VALUE_FACT_NON_ZERO;
          }
        }
        return;
      }
      case LOOM_PREDICATE_NOT_NAN:
      case LOOM_PREDICATE_NOT_INF:
      case LOOM_PREDICATE_FINITE:
        break;
      default:
        return;
    }
  }

  // This scalar fact lattice consumes literal bounds. RANGE retains either
  // literal endpoint independently; higher-level relation analysis supplies
  // facts for value endpoints. Treating a value ID as an integer literal here
  // would corrupt range facts.
  if (predicate->kind == LOOM_PREDICATE_POWER_OF_TWO ||
      predicate->kind == LOOM_PREDICATE_NOT_NAN ||
      predicate->kind == LOOM_PREDICATE_NOT_INF ||
      predicate->kind == LOOM_PREDICATE_FINITE) {
    if (predicate->arg_count < 1 ||
        predicate->arg_tags[0] != LOOM_PRED_ARG_VALUE) {
      return;
    }
  } else if (predicate->kind == LOOM_PREDICATE_RANGE) {
    if (predicate->arg_count < 3 ||
        predicate->arg_tags[0] != LOOM_PRED_ARG_VALUE) {
      return;
    }
  } else if (predicate->arg_count < 2 ||
             predicate->arg_tags[0] != LOOM_PRED_ARG_VALUE ||
             predicate->arg_tags[1] != LOOM_PRED_ARG_CONST) {
    return;
  }

  // The constant argument is in args[1] for most predicates. For RANGE, lo is
  // in args[1] and hi is in args[2].
  int64_t constant = predicate->arg_count > 1 ? predicate->args[1] : INT64_C(0);
  uint32_t preserved_predicate_flags = facts->flags & LOOM_VALUE_FACT_NON_ZERO;

  switch ((loom_predicate_kind_t)predicate->kind) {
    case LOOM_PREDICATE_EQ:
      *facts = loom_value_facts_exact_i64(constant);
      return;  // exact_i64 already computes all flags.

    case LOOM_PREDICATE_NE:
      // A not-equal predicate excludes one value. This lattice has intervals
      // rather than disjoint ranges, so the only generally-sound tightening is
      // when the excluded value sits on an interval edge.
      if (constant == facts->range_lo && facts->range_lo < facts->range_hi &&
          constant < INT64_MAX) {
        facts->range_lo = constant + 1;
      } else if (constant == facts->range_hi &&
                 facts->range_lo < facts->range_hi && constant > INT64_MIN) {
        facts->range_hi = constant - 1;
      }
      if (constant == 0) {
        preserved_predicate_flags |= LOOM_VALUE_FACT_NON_ZERO;
      }
      break;

    case LOOM_PREDICATE_LT:
      // a < N → range_hi = min(range_hi, N - 1).
      if (constant > INT64_MIN) {  // N - 1 would underflow for INT64_MIN.
        facts->range_hi = iree_min(facts->range_hi, constant - 1);
      }
      break;

    case LOOM_PREDICATE_LE:
      facts->range_hi = iree_min(facts->range_hi, constant);
      break;

    case LOOM_PREDICATE_GT:
      // a > N → range_lo = max(range_lo, N + 1).
      if (constant < INT64_MAX) {  // N + 1 would overflow for INT64_MAX.
        facts->range_lo = iree_max(facts->range_lo, constant + 1);
      }
      break;

    case LOOM_PREDICATE_GE:
      facts->range_lo = iree_max(facts->range_lo, constant);
      break;

    case LOOM_PREDICATE_ULT:
    case LOOM_PREDICATE_ULE:
    case LOOM_PREDICATE_UGT:
    case LOOM_PREDICATE_UGE: {
      loom_value_facts_t constant_facts = loom_value_facts_exact_i64(constant);
      (void)loom_value_facts_refine_relation(predicate->kind, *facts,
                                             constant_facts, facts, NULL);
      break;
    }

    case LOOM_PREDICATE_MULTIPLE_OF: {
      // a is a multiple of N → known_divisor = lcm(known_divisor, N).
      int64_t new_divisor;
      if (iree_math_checked_lcm_i64(facts->known_divisor, constant,
                                    &new_divisor)) {
        facts->known_divisor = new_divisor;
      }
      // On overflow: keep existing divisor (conservative).
      break;
    }

    case LOOM_PREDICATE_POWER_OF_TWO:
      facts->range_lo = iree_max(facts->range_lo, INT64_C(1));
      facts->flags |= LOOM_VALUE_FACT_POWER_OF_TWO;
      break;

    case LOOM_PREDICATE_NOT_NAN:
      facts->flags |= LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_NOT_NAN;
      if (loom_value_facts_is_not_inf(*facts)) {
        facts->flags |= LOOM_VALUE_FACT_FINITE;
      }
      return;

    case LOOM_PREDICATE_NOT_INF:
      facts->flags |= LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_NOT_INF;
      if (loom_value_facts_is_not_nan(*facts)) {
        facts->flags |= LOOM_VALUE_FACT_FINITE;
      }
      return;

    case LOOM_PREDICATE_FINITE:
      facts->flags |= LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_NOT_NAN |
                      LOOM_VALUE_FACT_NOT_INF | LOOM_VALUE_FACT_FINITE;
      return;

    case LOOM_PREDICATE_RANGE: {
      // A dynamic endpoint does not invalidate a literal endpoint on the
      // other side. Higher-level fact producers refine value endpoints from
      // their retained intervals.
      if (predicate->arg_tags[1] == LOOM_PRED_ARG_CONST) {
        facts->range_lo = iree_max(facts->range_lo, predicate->args[1]);
      }
      if (predicate->arg_tags[2] == LOOM_PRED_ARG_CONST) {
        facts->range_hi = iree_min(facts->range_hi, predicate->args[2]);
      }
      break;
    }

    default:
      break;
  }

  facts->flags |= preserved_predicate_flags;
  loom_value_facts_refine_predicate_range(facts);
  loom_value_facts_recompute_flags(facts);
  facts->flags |= preserved_predicate_flags;
}

// Projects lhs <u rhs (or <=u) onto each signed interval. A crossing interval
// has unsigned extrema zero and all-ones. Each projection intersects at most
// two sign partitions; their signed hull retains every satisfying value.
static void loom_value_facts_refine_unsigned_order(
    bool strict, loom_value_facts_t lhs_facts, loom_value_facts_t rhs_facts,
    loom_value_facts_t* lhs_result, loom_value_facts_t* rhs_result) {
  int64_t minimum = lhs_facts.range_lo < 0 && lhs_facts.range_hi >= 0
                        ? 0
                        : lhs_facts.range_lo;
  int64_t maximum = rhs_facts.range_lo < 0 && rhs_facts.range_hi >= 0
                        ? -1
                        : rhs_facts.range_hi;
  // There is no empty-set representation. Contradictory relations retain the
  // incoming facts instead of wrapping a strict bound into an exact value.
  if ((uint64_t)minimum > (uint64_t)maximum || (strict && minimum == maximum)) {
    return;
  }
  if (strict) {
    minimum = minimum == INT64_MAX ? INT64_MIN : minimum + 1;
    maximum = maximum == INT64_MIN ? INT64_MAX : maximum - 1;
  }
  if (lhs_result) {
    if (maximum >= 0) {
      lhs_result->range_lo = iree_max(lhs_result->range_lo, 0);
      lhs_result->range_hi = iree_min(lhs_result->range_hi, maximum);
    } else if (lhs_facts.range_hi < 0) {
      lhs_result->range_hi = iree_min(lhs_result->range_hi, maximum);
    } else if (lhs_facts.range_lo > maximum) {
      // No negative value survives, so only the nonnegative partition remains.
      lhs_result->range_lo = iree_max(lhs_result->range_lo, 0);
    }
  }
  if (rhs_result) {
    if (minimum < 0) {
      rhs_result->range_lo = iree_max(rhs_result->range_lo, minimum);
      rhs_result->range_hi = iree_min(rhs_result->range_hi, -1);
    } else if (rhs_facts.range_lo >= 0) {
      rhs_result->range_lo = iree_max(rhs_result->range_lo, minimum);
    } else if (rhs_facts.range_hi < minimum) {
      // No nonnegative value survives, so only the negative partition remains.
      rhs_result->range_hi = iree_min(rhs_result->range_hi, -1);
    }
  }
}

bool loom_value_facts_refine_relation(uint8_t predicate_kind,
                                      loom_value_facts_t lhs_facts,
                                      loom_value_facts_t rhs_facts,
                                      loom_value_facts_t* lhs_result,
                                      loom_value_facts_t* rhs_result) {
  const uint32_t lhs_preserved_flags =
      lhs_facts.flags & LOOM_VALUE_FACT_NON_ZERO;
  const uint32_t rhs_preserved_flags =
      rhs_facts.flags & LOOM_VALUE_FACT_NON_ZERO;
  switch ((loom_predicate_kind_t)predicate_kind) {
    case LOOM_PREDICATE_ULT:
    case LOOM_PREDICATE_ULE:
      loom_value_facts_refine_unsigned_order(
          predicate_kind == LOOM_PREDICATE_ULT, lhs_facts, rhs_facts,
          lhs_result, rhs_result);
      break;
    case LOOM_PREDICATE_UGT:
    case LOOM_PREDICATE_UGE:
      loom_value_facts_refine_unsigned_order(
          predicate_kind == LOOM_PREDICATE_UGT, rhs_facts, lhs_facts,
          rhs_result, lhs_result);
      break;
    case LOOM_PREDICATE_EQ: {
      // Equal values share numeric guarantees, but not their execution or
      // topology identities. Normalize the conjunction once for both outputs.
      loom_value_facts_t shared = loom_value_facts_unknown();
      shared.range_lo = iree_max(lhs_facts.range_lo, rhs_facts.range_lo);
      shared.range_hi = iree_min(lhs_facts.range_hi, rhs_facts.range_hi);
      if (shared.range_lo > shared.range_hi) {
        // The numeric lattice has no unreachable element.
        return true;
      }
      shared.known_divisor = lhs_facts.known_divisor;
      if (shared.known_divisor == 1) {
        shared.known_divisor = rhs_facts.known_divisor;
      } else if (rhs_facts.known_divisor != 1 &&
                 rhs_facts.known_divisor != shared.known_divisor) {
        int64_t divisor = 0;
        if (!iree_math_checked_lcm_i64(shared.known_divisor,
                                       rhs_facts.known_divisor, &divisor)) {
          // Either input divisor remains sound when their LCM does not fit.
          divisor = iree_max(shared.known_divisor, rhs_facts.known_divisor);
        }
        shared.known_divisor = divisor;
      }
      const uint32_t predicates =
          (lhs_facts.flags | rhs_facts.flags) &
          (LOOM_VALUE_FACT_NON_ZERO | LOOM_VALUE_FACT_POWER_OF_TWO |
           LOOM_VALUE_FACT_SUBGROUP_LANE_MASK);
      shared.flags = predicates;
      loom_value_facts_refine_predicate_range(&shared);
      if (shared.range_lo == shared.range_hi &&
          (((predicates & LOOM_VALUE_FACT_NON_ZERO) && shared.range_lo == 0) ||
           ((predicates & LOOM_VALUE_FACT_POWER_OF_TWO) &&
            (shared.range_lo <= 0 ||
             ((uint64_t)shared.range_lo & ((uint64_t)shared.range_lo - 1)))))) {
        return true;
      }
      shared.flags =
          loom_value_facts_compute_flags(shared.range_lo, shared.range_hi) |
          predicates;
      const uint32_t numeric_mask =
          LOOM_VALUE_FACT_NON_NEGATIVE | LOOM_VALUE_FACT_NON_ZERO |
          LOOM_VALUE_FACT_POSITIVE | LOOM_VALUE_FACT_POWER_OF_TWO |
          LOOM_VALUE_FACT_EXACT | LOOM_VALUE_FACT_BOOLEAN |
          LOOM_VALUE_FACT_SUBGROUP_LANE_MASK;
      if (lhs_result) {
        lhs_result->range_lo = shared.range_lo;
        lhs_result->range_hi = shared.range_hi;
        lhs_result->known_divisor = shared.known_divisor;
        lhs_result->flags = (lhs_result->flags & ~numeric_mask) | shared.flags;
      }
      if (rhs_result && rhs_result != lhs_result) {
        rhs_result->range_lo = shared.range_lo;
        rhs_result->range_hi = shared.range_hi;
        rhs_result->known_divisor = shared.known_divisor;
        rhs_result->flags = (rhs_result->flags & ~numeric_mask) | shared.flags;
      }
      return true;
    }
    case LOOM_PREDICATE_LT:
      if (lhs_result && rhs_facts.range_hi > INT64_MIN) {
        lhs_result->range_hi =
            iree_min(lhs_result->range_hi, rhs_facts.range_hi - 1);
      }
      if (rhs_result && lhs_facts.range_lo < INT64_MAX) {
        rhs_result->range_lo =
            iree_max(rhs_result->range_lo, lhs_facts.range_lo + 1);
      }
      break;
    case LOOM_PREDICATE_LE:
      if (lhs_result) {
        lhs_result->range_hi =
            iree_min(lhs_result->range_hi, rhs_facts.range_hi);
      }
      if (rhs_result) {
        rhs_result->range_lo =
            iree_max(rhs_result->range_lo, lhs_facts.range_lo);
      }
      break;
    case LOOM_PREDICATE_GT:
      if (lhs_result && rhs_facts.range_lo < INT64_MAX) {
        lhs_result->range_lo =
            iree_max(lhs_result->range_lo, rhs_facts.range_lo + 1);
      }
      if (rhs_result && lhs_facts.range_hi > INT64_MIN) {
        rhs_result->range_hi =
            iree_min(rhs_result->range_hi, lhs_facts.range_hi - 1);
      }
      break;
    case LOOM_PREDICATE_GE:
      if (lhs_result) {
        lhs_result->range_lo =
            iree_max(lhs_result->range_lo, rhs_facts.range_lo);
      }
      if (rhs_result) {
        rhs_result->range_hi =
            iree_min(rhs_result->range_hi, lhs_facts.range_hi);
      }
      break;
    default:
      return false;
  }
  if (lhs_result) {
    loom_value_facts_recompute_flags(lhs_result);
    lhs_result->flags |= lhs_preserved_flags;
    loom_value_facts_refine_predicate_range(lhs_result);
  }
  if (rhs_result && rhs_result != lhs_result) {
    loom_value_facts_recompute_flags(rhs_result);
    rhs_result->flags |= rhs_preserved_flags;
    loom_value_facts_refine_predicate_range(rhs_result);
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Transfer functions: binary arithmetic
//===----------------------------------------------------------------------===//

void loom_value_facts_addi(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out) {
  // Zero is the identity, including for predicates not implied by the range.
  if (loom_value_facts_is_zero(*lhs)) {
    *out = *rhs;
    return;
  }
  if (loom_value_facts_is_zero(*rhs)) {
    *out = *lhs;
    return;
  }
  // Read inputs before writing output (output may alias one input).
  const loom_value_facts_t lhs_facts = *lhs;
  const loom_value_facts_t rhs_facts = *rhs;
  int64_t lhs_lo = lhs_facts.range_lo, lhs_hi = lhs_facts.range_hi;
  int64_t rhs_lo = rhs_facts.range_lo, rhs_hi = rhs_facts.range_hi;
  int64_t lhs_divisor = lhs_facts.known_divisor;
  int64_t rhs_divisor = rhs_facts.known_divisor;

  // Divisor is independent of range — always computable.
  int64_t divisor = iree_math_gcd_i64(lhs_divisor, rhs_divisor);

  int64_t lo, hi;
  if (!iree_checked_add_i64(lhs_lo, rhs_lo, &lo) ||
      !iree_checked_add_i64(lhs_hi, rhs_hi, &hi)) {
    // Range overflowed but divisor is still valid.
    *out = loom_value_facts_make(INT64_MIN, INT64_MAX, divisor);
    loom_value_facts_propagate_binary_distribution(lhs_facts, rhs_facts, out);
    return;
  }
  *out = loom_value_facts_make(lo, hi, divisor);
  loom_value_facts_propagate_binary_distribution(lhs_facts, rhs_facts, out);
}

void loom_value_facts_subi(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out) {
  if (loom_value_facts_is_zero(*rhs)) {
    *out = *lhs;
    return;
  }
  if (loom_value_facts_is_zero(*lhs)) {
    loom_value_facts_negi(rhs, out);
    return;
  }
  const loom_value_facts_t lhs_facts = *lhs;
  const loom_value_facts_t rhs_facts = *rhs;
  int64_t lhs_lo = lhs_facts.range_lo, lhs_hi = lhs_facts.range_hi;
  int64_t rhs_lo = rhs_facts.range_lo, rhs_hi = rhs_facts.range_hi;
  int64_t lhs_divisor = lhs_facts.known_divisor;
  int64_t rhs_divisor = rhs_facts.known_divisor;

  int64_t divisor = iree_math_gcd_i64(lhs_divisor, rhs_divisor);

  // Subtraction: lo = lhs_lo - rhs_hi, hi = lhs_hi - rhs_lo (bound swap).
  int64_t lo, hi;
  if (!iree_checked_sub_i64(lhs_lo, rhs_hi, &lo) ||
      !iree_checked_sub_i64(lhs_hi, rhs_lo, &hi)) {
    *out = loom_value_facts_make(INT64_MIN, INT64_MAX, divisor);
    loom_value_facts_propagate_binary_distribution(lhs_facts, rhs_facts, out);
    return;
  }
  *out = loom_value_facts_make(lo, hi, divisor);
  loom_value_facts_propagate_binary_distribution(lhs_facts, rhs_facts, out);
}

void loom_value_facts_muli(const loom_value_facts_t* lhs,
                           const loom_value_facts_t* rhs,
                           loom_value_facts_t* out) {
  const loom_value_facts_t lhs_facts = *lhs;
  const loom_value_facts_t rhs_facts = *rhs;
  int64_t lhs_lo = lhs_facts.range_lo, lhs_hi = lhs_facts.range_hi;
  int64_t rhs_lo = rhs_facts.range_lo, rhs_hi = rhs_facts.range_hi;
  int64_t lhs_divisor = lhs_facts.known_divisor;
  int64_t rhs_divisor = rhs_facts.known_divisor;

  // Divisibility: product of divisors, fallback to GCD on overflow.
  // Computed before range so it's available on range overflow.
  int64_t divisor = 0;
  if (!iree_checked_mul_i64(lhs_divisor, rhs_divisor, &divisor)) {
    divisor = iree_math_gcd_i64(lhs_divisor, rhs_divisor);
  }

  // Four corner products; take min/max.
  int64_t corners[4];
  if (!iree_checked_mul_i64(lhs_lo, rhs_lo, &corners[0]) ||
      !iree_checked_mul_i64(lhs_lo, rhs_hi, &corners[1]) ||
      !iree_checked_mul_i64(lhs_hi, rhs_lo, &corners[2]) ||
      !iree_checked_mul_i64(lhs_hi, rhs_hi, &corners[3])) {
    *out = loom_value_facts_make(INT64_MIN, INT64_MAX, divisor);
    loom_value_facts_propagate_binary_distribution(lhs_facts, rhs_facts, out);
    return;
  }
  int64_t lo = corners[0], hi = corners[0];
  for (int i = 1; i < 4; ++i) {
    if (corners[i] < lo) {
      lo = corners[i];
    }
    if (corners[i] > hi) {
      hi = corners[i];
    }
  }

  *out = loom_value_facts_make(lo, hi, divisor);
  // The mathematical product did not overflow. Narrow modular consumers
  // discard these predicates if wrapping can change the result.
  out->flags |= lhs_facts.flags & rhs_facts.flags &
                (LOOM_VALUE_FACT_NON_ZERO | LOOM_VALUE_FACT_POWER_OF_TWO);
  loom_value_facts_propagate_binary_distribution(lhs_facts, rhs_facts, out);
}

//===----------------------------------------------------------------------===//
// Transfer functions: ternary
//===----------------------------------------------------------------------===//

void loom_value_facts_fmai(const loom_value_facts_t* a,
                           const loom_value_facts_t* b,
                           const loom_value_facts_t* c,
                           loom_value_facts_t* out) {
  // Exact zero's stored divisor of one does not constrain the surviving term.
  // A zero product also makes the result independent of either factor's
  // distribution and preserves all predicates on the addend.
  if (loom_value_facts_is_zero(*a) || loom_value_facts_is_zero(*b)) {
    *out = *c;
    return;
  }
  if (loom_value_facts_is_zero(*c)) {
    loom_value_facts_muli(a, b, out);
    return;
  }
  // fmai(a, b, c) computes a*b + c.
  // Read all inputs first (output may alias inputs).
  const loom_value_facts_t a_facts = *a;
  const loom_value_facts_t b_facts = *b;
  const loom_value_facts_t c_facts = *c;
  int64_t a_lo = a_facts.range_lo, a_hi = a_facts.range_hi;
  int64_t b_lo = b_facts.range_lo, b_hi = b_facts.range_hi;
  int64_t c_lo = c_facts.range_lo, c_hi = c_facts.range_hi;
  int64_t a_div = a_facts.known_divisor;
  int64_t b_div = b_facts.known_divisor;
  int64_t c_div = c_facts.known_divisor;

  // Compute product divisibility: a_div * b_div with overflow check.
  int64_t product_divisor = 0;
  if (!iree_checked_mul_i64(a_div, b_div, &product_divisor)) {
    product_divisor = iree_math_gcd_i64(a_div, b_div);
  }

  // Final divisibility: GCD of product_divisor and c_div.
  int64_t divisor = iree_math_gcd_i64(product_divisor, c_div);

  // Compute four corners of a*b.
  int64_t products[4];
  if (!iree_checked_mul_i64(a_lo, b_lo, &products[0]) ||
      !iree_checked_mul_i64(a_lo, b_hi, &products[1]) ||
      !iree_checked_mul_i64(a_hi, b_lo, &products[2]) ||
      !iree_checked_mul_i64(a_hi, b_hi, &products[3])) {
    // Product range overflowed but divisor is still valid.
    *out = loom_value_facts_make(INT64_MIN, INT64_MAX, divisor);
    loom_value_facts_propagate_ternary_distribution(a_facts, b_facts, c_facts,
                                                    out);
    return;
  }

  // Find min/max of products.
  int64_t prod_lo = products[0], prod_hi = products[0];
  for (int i = 1; i < 4; ++i) {
    if (products[i] < prod_lo) {
      prod_lo = products[i];
    }
    if (products[i] > prod_hi) {
      prod_hi = products[i];
    }
  }

  // Add c: result range is [prod_lo + c_lo, prod_hi + c_hi].
  int64_t lo, hi;
  if (!iree_checked_add_i64(prod_lo, c_lo, &lo) ||
      !iree_checked_add_i64(prod_hi, c_hi, &hi)) {
    *out = loom_value_facts_make(INT64_MIN, INT64_MAX, divisor);
    loom_value_facts_propagate_ternary_distribution(a_facts, b_facts, c_facts,
                                                    out);
    return;
  }

  *out = loom_value_facts_make(lo, hi, divisor);
  loom_value_facts_propagate_ternary_distribution(a_facts, b_facts, c_facts,
                                                  out);
}

//===----------------------------------------------------------------------===//
// Transfer functions: unary
//===----------------------------------------------------------------------===//

void loom_value_facts_negi(const loom_value_facts_t* input,
                           loom_value_facts_t* out) {
  const loom_value_facts_t input_facts = *input;
  int64_t in_lo = input_facts.range_lo, in_hi = input_facts.range_hi;
  int64_t in_divisor = input_facts.known_divisor;

  // Negation swaps and negates bounds: new_lo = -old_hi, new_hi = -old_lo.
  int64_t lo, hi;
  if (!iree_checked_sub_i64(0, in_hi, &lo) ||
      !iree_checked_sub_i64(0, in_lo, &hi)) {
    // Signed minimum may wrap, but only zero can negate to zero.
    lo = INT64_MIN;
    hi = INT64_MAX;
  }
  *out = loom_value_facts_make(lo, hi, in_divisor);
  out->flags |= input_facts.flags & LOOM_VALUE_FACT_NON_ZERO;
  loom_value_facts_propagate_unary_distribution(input_facts, out);
}

void loom_value_facts_absi(const loom_value_facts_t* input,
                           loom_value_facts_t* out) {
  const loom_value_facts_t input_facts = *input;
  int64_t in_lo = input_facts.range_lo, in_hi = input_facts.range_hi;
  int64_t in_divisor = input_facts.known_divisor;

  // Already non-negative: abs is identity.
  if (in_lo >= 0) {
    *out = input_facts;
    return;
  }
  // Entirely non-positive: absolute value is negation, including signed
  // minimum.
  if (in_hi <= 0) {
    loom_value_facts_negi(&input_facts, out);
    return;
  }
  // The interval spans zero, but an independent predicate can exclude it.
  int64_t neg_lo;
  if (!iree_checked_sub_i64(0, in_lo, &neg_lo)) {
    // The range includes INT64_MIN, whose absolute value may wrap.
    *out = loom_value_facts_make(INT64_MIN, INT64_MAX, in_divisor);
    out->flags |= input_facts.flags & LOOM_VALUE_FACT_NON_ZERO;
    loom_value_facts_propagate_unary_distribution(input_facts, out);
    return;
  }
  *out =
      loom_value_facts_make(loom_value_facts_is_non_zero(input_facts) ? 1 : 0,
                            iree_max(neg_lo, in_hi), in_divisor);
  loom_value_facts_propagate_unary_distribution(input_facts, out);
}

void loom_value_facts_signi(const loom_value_facts_t* input,
                            loom_value_facts_t* out) {
  const loom_value_facts_t facts = *input;
  // Sign is monotone and maps only zero to zero. Boolean [0,1] facts already
  // use the stored result representation, including the one-bit sign value.
  const int64_t lo = (facts.range_lo > 0) - (facts.range_lo < 0);
  const int64_t hi = (facts.range_hi > 0) - (facts.range_hi < 0);
  *out = loom_value_facts_make(lo, hi, 1);
  out->flags |= facts.flags & LOOM_VALUE_FACT_NON_ZERO;
  loom_value_facts_propagate_unary_distribution(facts, out);
}

//===----------------------------------------------------------------------===//
// Shaped type helpers
//===----------------------------------------------------------------------===//

static bool loom_value_facts_type_dim(loom_type_t type, uint8_t index,
                                      uint64_t* out_dim) {
  if (index >= loom_type_rank(type)) {
    return false;
  }
  if (loom_type_has_inline_dims(type)) {
    if (index >= IREE_ARRAYSIZE(type.dims)) {
      return false;
    }
    *out_dim = type.dims[index];
    return true;
  }
  const loom_overflow_dim_t* overflow_dims =
      (const loom_overflow_dim_t*)(uintptr_t)type.dims[0];
  if (!overflow_dims) {
    return false;
  }
  *out_dim = overflow_dims[index];
  return true;
}

loom_value_facts_t loom_value_facts_non_negative_extent(
    loom_value_facts_t facts) {
  if (loom_value_facts_is_float(facts) || facts.range_hi < 0) {
    loom_value_facts_t result = loom_value_facts_make(0, INT64_MAX, 1);
    result.flags |= facts.flags & (LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK |
                                   LOOM_VALUE_FACT_LANE_VARYING |
                                   LOOM_VALUE_FACT_LANE_PREDICATE);
    return result;
  }
  int64_t lo = iree_max(facts.range_lo, 0);
  loom_value_facts_t result =
      loom_value_facts_make(lo, facts.range_hi, facts.known_divisor);
  result.flags |= facts.flags & (LOOM_VALUE_FACT_UNIFORM_SCOPE_MASK |
                                 LOOM_VALUE_FACT_LANE_VARYING |
                                 LOOM_VALUE_FACT_LANE_PREDICATE);
  return result;
}

static void loom_value_facts_clamp_non_negative(loom_value_facts_t* facts) {
  *facts = loom_value_facts_non_negative_extent(*facts);
}

static loom_value_facts_t loom_value_facts_dynamic_extent(
    loom_value_id_t value_id, const loom_value_facts_t* value_facts,
    iree_host_size_t value_fact_count) {
  if (!value_facts || value_id >= value_fact_count ||
      value_facts[value_id].known_divisor == 0) {
    return loom_value_facts_make(0, INT64_MAX, 1);
  }
  return loom_value_facts_non_negative_extent(value_facts[value_id]);
}

void loom_value_facts_element_count(loom_type_t type,
                                    const loom_value_facts_t* value_facts,
                                    iree_host_size_t value_fact_count,
                                    loom_value_facts_t* out_count) {
  *out_count = loom_value_facts_unknown();
  if (!loom_type_is_shaped(type)) {
    return;
  }

  loom_value_facts_t accumulator = loom_value_facts_exact_i64(1);
  uint8_t rank = loom_type_rank(type);
  for (uint8_t i = 0; i < rank; ++i) {
    uint64_t packed_dim = 0;
    if (!loom_value_facts_type_dim(type, i, &packed_dim)) {
      *out_count = loom_value_facts_make(0, INT64_MAX, 1);
      return;
    }
    loom_value_facts_t dim_facts =
        loom_dim_is_dynamic(packed_dim)
            ? loom_value_facts_dynamic_extent(loom_dim_value_id(packed_dim),
                                              value_facts, value_fact_count)
            : loom_value_facts_exact_i64(loom_dim_static_size(packed_dim));
    loom_value_facts_muli(&accumulator, &dim_facts, &accumulator);
    loom_value_facts_clamp_non_negative(&accumulator);
  }
  *out_count = accumulator;
}

int64_t loom_value_facts_element_count_divisor(
    loom_type_t type, const loom_value_facts_t* value_facts,
    iree_host_size_t value_fact_count) {
  loom_value_facts_t element_count = {0};
  loom_value_facts_element_count(type, value_facts, value_fact_count,
                                 &element_count);
  return element_count.known_divisor;
}

static bool loom_value_facts_shaped_dims_equal(loom_type_t lhs_type,
                                               loom_type_t rhs_type) {
  if (!loom_type_is_shaped(lhs_type) || !loom_type_is_shaped(rhs_type)) {
    return false;
  }
  uint8_t rank = loom_type_rank(lhs_type);
  if (rank != loom_type_rank(rhs_type)) {
    return false;
  }
  for (uint8_t i = 0; i < rank; ++i) {
    uint64_t lhs_dim = 0;
    uint64_t rhs_dim = 0;
    if (!loom_value_facts_type_dim(lhs_type, i, &lhs_dim) ||
        !loom_value_facts_type_dim(rhs_type, i, &rhs_dim)) {
      return false;
    }
    if (lhs_dim != rhs_dim) {
      return false;
    }
  }
  return true;
}

bool loom_value_facts_element_counts_equal(
    loom_type_t lhs_type, const loom_value_facts_t* lhs_value_facts,
    iree_host_size_t lhs_value_fact_count, loom_type_t rhs_type,
    const loom_value_facts_t* rhs_value_facts,
    iree_host_size_t rhs_value_fact_count) {
  if (loom_value_facts_shaped_dims_equal(lhs_type, rhs_type)) {
    return true;
  }

  loom_value_facts_t lhs_count = {0};
  loom_value_facts_element_count(lhs_type, lhs_value_facts,
                                 lhs_value_fact_count, &lhs_count);
  if (!loom_value_facts_is_exact(lhs_count) ||
      loom_value_facts_is_float(lhs_count)) {
    return false;
  }
  loom_value_facts_t rhs_count = {0};
  loom_value_facts_element_count(rhs_type, rhs_value_facts,
                                 rhs_value_fact_count, &rhs_count);
  return loom_value_facts_is_exact(rhs_count) &&
         !loom_value_facts_is_float(rhs_count) &&
         lhs_count.range_lo == rhs_count.range_lo;
}
