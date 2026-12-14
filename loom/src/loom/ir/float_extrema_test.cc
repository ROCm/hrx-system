// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>

#include "iree/base/internal/fpu_state.h"
#include "iree/base/internal/math.h"
#include "iree/testing/gtest.h"
#include "loom/ir/float_facts.h"

namespace loom {
namespace {

constexpr loom_scalar_type_t kFormats[] = {
    LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
    LOOM_SCALAR_TYPE_BF16,   LOOM_SCALAR_TYPE_F32,    LOOM_SCALAR_TYPE_F64};

loom_value_facts_t Extremum(loom_scalar_type_t type,
                            loom_float_minmax_kind_t kind,
                            const loom_value_facts_t& lhs,
                            const loom_value_facts_t& rhs) {
  loom_value_facts_t result;
  loom_value_facts_eval_float_minmax(type, kind, &lhs, &rhs, &result);
  return result;
}

void ExpectFiniteInterval(loom_scalar_type_t type, loom_value_facts_t facts,
                          double lower, double upper) {
  double actual_lower, actual_upper;
  ASSERT_TRUE(loom_value_facts_as_float_range(type, &facts, &actual_lower,
                                              &actual_upper));
  EXPECT_EQ(std::bit_cast<uint64_t>(actual_lower),
            std::bit_cast<uint64_t>(lower));
  EXPECT_EQ(std::bit_cast<uint64_t>(actual_upper),
            std::bit_cast<uint64_t>(upper));
}

TEST(FloatExtrema, ComposedClampsRetainBothBoundsAndTheirNanPolicy) {
  for (auto type : kFormats) {
    SCOPED_TRACE(loom_scalar_type_name(type));
    const auto unknown = loom_value_facts_unknown();
    const auto nan = loom_value_facts_known_nan();
    const auto two = loom_value_facts_exact_float(type, 2.0);
    const auto eight = loom_value_facts_exact_float(type, 8.0);
    for (bool lower_first : {false, true}) {
      const auto& first_bound = lower_first ? two : eight;
      const auto& last_bound = lower_first ? eight : two;
      for (bool number : {false, true}) {
        const auto minimum =
            number ? LOOM_FLOAT_MINMAX_MINNUM : LOOM_FLOAT_MINMAX_MINIMUM;
        const auto maximum =
            number ? LOOM_FLOAT_MINMAX_MAXNUM : LOOM_FLOAT_MINMAX_MAXIMUM;
        const auto first = lower_first ? maximum : minimum;
        const auto last = lower_first ? minimum : maximum;
        auto partial = unknown;
        loom_value_facts_mark_lane_varying(&partial);
        loom_value_facts_eval_float_minmax(type, first, &partial, &first_bound,
                                           &partial);
        EXPECT_TRUE(loom_value_facts_is_lane_varying(partial));
        EXPECT_EQ(loom_value_facts_is_not_nan(partial), number);
        EXPECT_EQ(loom_value_facts_is_not_inf(partial),
                  type == LOOM_SCALAR_TYPE_F8E4M3);
        auto result = Extremum(type, last, last_bound, partial);
        EXPECT_TRUE(loom_value_facts_is_not_inf(result));
        EXPECT_EQ(loom_value_facts_is_finite(result), number);
        // IEEE selects a bounded number or NaN. Ruling out the latter
        // exposes the interval to finite-only consumers.
        loom_value_facts_assume_float_class(&result, true, false);
        ExpectFiniteInterval(type, result, 2.0, 8.0);
        result = Extremum(type, last, last_bound,
                          Extremum(type, first, nan, first_bound));
        if (number) {
          ExpectFiniteInterval(type, result, lower_first ? 2.0 : 8.0,
                               lower_first ? 2.0 : 8.0);
        } else {
          EXPECT_TRUE(loom_value_facts_is_nan(result));
        }
      }
    }
  }
}

TEST(FloatExtrema, JoinsWithNanKeepNumericAlternatives) {
  constexpr auto type = LOOM_SCALAR_TYPE_F32;
  const auto two = loom_value_facts_exact_float(type, 2.0);
  const auto eight = loom_value_facts_exact_float(type, 8.0);
  const auto nan = loom_value_facts_exact_float(type, NAN);
  loom_value_facts_t maybe_two, maybe_eight;
  loom_value_facts_meet(&nan, &two, &maybe_two);
  loom_value_facts_meet(&eight, &nan, &maybe_eight);
  EXPECT_FALSE(loom_value_facts_is_exact(maybe_two));
  for (auto kind : {LOOM_FLOAT_MINMAX_MINIMUM, LOOM_FLOAT_MINMAX_MAXIMUM,
                    LOOM_FLOAT_MINMAX_MINNUM, LOOM_FLOAT_MINMAX_MAXNUM}) {
    const bool minimum =
        kind == LOOM_FLOAT_MINMAX_MINIMUM || kind == LOOM_FLOAT_MINMAX_MINNUM;
    const bool number =
        kind == LOOM_FLOAT_MINMAX_MINNUM || kind == LOOM_FLOAT_MINMAX_MAXNUM;
    for (bool swap : {false, true}) {
      auto selected = Extremum(type, kind, swap ? maybe_two : maybe_eight,
                               swap ? maybe_eight : maybe_two);
      EXPECT_FALSE(loom_value_facts_is_not_nan(selected));
      EXPECT_FALSE(loom_value_facts_is_exact(selected));
      loom_value_facts_assume_float_class(&selected, true, false);
      ExpectFiniteInterval(type, selected, (number || minimum) ? 2.0 : 8.0,
                           (number || !minimum) ? 8.0 : 2.0);
    }
  }
  // An ordered comparison preserves its NaN value and skips a NaN bound.
  loom_value_facts_t ordered;
  loom_value_facts_eval_float_clamp(type, LOOM_FLOAT_CLAMP_ORDERED, &maybe_two,
                                    &eight, &maybe_two, &ordered);
  EXPECT_FALSE(loom_value_facts_is_not_nan(ordered));
  loom_value_facts_assume_float_class(&ordered, true, false);
  ExpectFiniteInterval(type, ordered, 2.0, 8.0);
}

TEST(FloatExtrema, NarrowingAcquiresEachBoundOnce) {
  for (auto type : kFormats) {
    SCOPED_TRACE(loom_scalar_type_name(type));
    const auto unknown = loom_value_facts_unknown();
    const auto lower = Extremum(type, LOOM_FLOAT_MINMAX_MAXNUM, unknown,
                                loom_value_facts_exact_float(type, 2.0));
    const auto upper = Extremum(type, LOOM_FLOAT_MINMAX_MINNUM, unknown,
                                loom_value_facts_exact_float(type, 8.0));
    for (bool lower_first : {false, true}) {
      auto result = loom_value_facts_narrow(type, lower_first ? lower : upper,
                                            lower_first ? upper : lower);
      ExpectFiniteInterval(type, result, 2.0, 8.0);
      result = loom_value_facts_narrow(
          type, result, loom_value_facts_make_float_range(type, 3.0, 7.0));
      ExpectFiniteInterval(type, result, 2.0, 8.0);
      result = loom_value_facts_narrow(type, result,
                                       loom_value_facts_exact_float(type, 4.0));
      EXPECT_TRUE(loom_value_facts_is_exact(result));
      ExpectFiniteInterval(type, result, 4.0, 4.0);
    }
    auto finite = lower;
    loom_value_facts_assume_float_class(&finite, false, true);
    double lo, hi;
    ASSERT_TRUE(loom_value_facts_as_float_range(type, &finite, &lo, &hi));
    EXPECT_EQ(lo, 2.0);
    EXPECT_TRUE(std::isfinite(hi));
  }
}

// Group FP8 encodings by their high nibble so the analysis sees intervals
// containing several alternatives. Enumerate the actual answers independently,
// including groups where a NaN can cause the other operand to win.
TEST(FloatExtrema, TightBoundsForEveryFp8OperandPair) {
  for (auto type : {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
    double values[256];
    loom_value_facts_t groups[16];
    for (int i = 0; i < 256; ++i) {
      const auto bits = static_cast<uint8_t>(i);
      values[i] = type == LOOM_SCALAR_TYPE_F8E4M3
                      ? iree_math_f8e4m3fn_to_f64(bits)
                      : iree_math_f8e5m2_to_f64(bits);
      loom_value_facts_t element;
      ASSERT_TRUE(loom_value_facts_from_float_bits(type, bits, &element));
      auto& group = groups[i / 16];
      if (i % 16 == 0) {
        group = element;
      } else {
        loom_value_facts_meet(&group, &element, &group);
      }
    }
    for (auto kind : {LOOM_FLOAT_MINMAX_MINIMUM, LOOM_FLOAT_MINMAX_MAXIMUM,
                      LOOM_FLOAT_MINMAX_MINNUM, LOOM_FLOAT_MINMAX_MAXNUM}) {
      const bool number =
          kind == LOOM_FLOAT_MINMAX_MINNUM || kind == LOOM_FLOAT_MINMAX_MAXNUM;
      const bool minimum =
          kind == LOOM_FLOAT_MINMAX_MINIMUM || kind == LOOM_FLOAT_MINMAX_MINNUM;
      for (int left = 0; left < 16; ++left) {
        for (int right = 0; right < 16; ++right) {
          const auto result = Extremum(type, kind, groups[left], groups[right]);
          bool saw_nan = false;
          double expected_lower = INFINITY, expected_upper = -INFINITY;
          for (int i = 16 * left; i < 16 * (left + 1); ++i) {
            const double a = values[i];
            for (int j = 16 * right; j < 16 * (right + 1); ++j) {
              const double b = values[j];
              if ((std::isnan(a) || std::isnan(b)) &&
                  (!number || (std::isnan(a) && std::isnan(b)))) {
                saw_nan = true;
                continue;
              }
              const double selected =
                  minimum ? std::fmin(a, b) : std::fmax(a, b);
              expected_lower = std::min(expected_lower, selected);
              expected_upper = std::max(expected_upper, selected);
            }
          }
          SCOPED_TRACE(::testing::Message()
                       << "type=" << type << " kind=" << kind
                       << " groups=" << left << "," << right);
          const bool stored = loom_value_facts_has_float_endpoints(result);
          EXPECT_EQ(stored ? std::bit_cast<double>(result.range_lo) : -INFINITY,
                    expected_lower);
          EXPECT_EQ(stored ? std::bit_cast<double>(result.range_hi) : INFINITY,
                    expected_upper);
          EXPECT_EQ(loom_value_facts_is_not_nan(result), !saw_nan);
          EXPECT_EQ(
              loom_value_facts_is_not_inf(result),
              std::isfinite(expected_lower) && std::isfinite(expected_upper));
        }
      }
    }
  }
}

TEST(FloatExtrema, HostFlushPreservesSelectedSubnormalAndSignedZero) {
  constexpr auto type = LOOM_SCALAR_TYPE_F64;
  constexpr uint64_t sign = UINT64_C(1) << 63;
  constexpr uint64_t ordered[] = {sign | 2, sign | 1, sign, 0, 1, 2};
  for (size_t i = 0; i < IREE_ARRAYSIZE(ordered); ++i) {
    for (size_t j = i; j < IREE_ARRAYSIZE(ordered); ++j) {
      const auto lower =
          loom_value_facts_exact_float(type, std::bit_cast<double>(ordered[i]));
      const auto upper =
          loom_value_facts_exact_float(type, std::bit_cast<double>(ordered[j]));
      const auto saved =
          iree_fpu_state_push(IREE_FPU_STATE_FLAG_FLUSH_DENORMALS_TO_ZERO |
                              IREE_FPU_STATE_FLAG_MASK_EXCEPTIONS);
      const auto minimum =
          Extremum(type, LOOM_FLOAT_MINMAX_MINIMUM, upper, lower);
      const auto maximum =
          Extremum(type, LOOM_FLOAT_MINMAX_MAXNUM, lower, upper);
      iree_fpu_state_pop(saved);
      EXPECT_TRUE(loom_value_facts_is_exact(minimum));
      EXPECT_TRUE(loom_value_facts_is_exact(maximum));
      EXPECT_EQ(static_cast<uint64_t>(minimum.range_lo), ordered[i]);
      EXPECT_EQ(static_cast<uint64_t>(maximum.range_lo), ordered[j]);
    }
  }
}

}  // namespace
}  // namespace loom
