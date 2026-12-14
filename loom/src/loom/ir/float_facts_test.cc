// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/float_facts.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

#include "iree/base/internal/fpu_state.h"
#include "iree/base/internal/math.h"
#include "iree/math/remainder.h"
#include "iree/testing/gtest.h"

namespace loom {
namespace {

static float AddF32(float lhs, float rhs) { return lhs + rhs; }
static double AddF64(double lhs, double rhs) { return lhs + rhs; }
static float SubF32(float lhs, float rhs) { return lhs - rhs; }
static double SubF64(double lhs, double rhs) { return lhs - rhs; }
static float MulF32(float lhs, float rhs) { return lhs * rhs; }
static double MulF64(double lhs, double rhs) { return lhs * rhs; }

static double ExactFloatValue(loom_scalar_type_t scalar_type,
                              loom_value_facts_t facts) {
  double value = 0.0;
  EXPECT_TRUE(loom_value_facts_as_exact_float(scalar_type, facts, &value));
  return value;
}

static uint64_t DoubleBits(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

static double DoubleFromBits(uint64_t bits) {
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

static double RoundToScalarType(loom_scalar_type_t scalar_type, double value) {
  switch (scalar_type) {
    case LOOM_SCALAR_TYPE_F8E4M3:
      return iree_math_f8e4m3fn_to_f64(iree_math_f64_to_f8e4m3fn(value));
    case LOOM_SCALAR_TYPE_F8E5M2:
      return iree_math_f8e5m2_to_f64(iree_math_f64_to_f8e5m2(value));
    case LOOM_SCALAR_TYPE_F16:
      return iree_math_f16_to_f64(iree_math_f64_to_f16(value));
    case LOOM_SCALAR_TYPE_BF16:
      return iree_math_bf16_to_f64(iree_math_f64_to_bf16(value));
    case LOOM_SCALAR_TYPE_F32:
      return static_cast<double>(static_cast<float>(value));
    case LOOM_SCALAR_TYPE_F64:
      return value;
    default:
      return std::numeric_limits<double>::quiet_NaN();
  }
}

static void ExpectExactFloatTypesMatchRoundTrips(loom_scalar_type_t source_type,
                                                 double source_value) {
  const loom_value_facts_t facts =
      loom_value_facts_exact_float(source_type, source_value);
  const double rounded_source = ExactFloatValue(source_type, facts);
  ASSERT_TRUE(std::isfinite(rounded_source));

  loom_scalar_type_set_t expected = LOOM_SCALAR_TYPE_SET_NONE;
  for (loom_scalar_type_t destination_type = LOOM_SCALAR_TYPE_F8E4M3;
       destination_type <= LOOM_SCALAR_TYPE_F64; ++destination_type) {
    if (DoubleBits(RoundToScalarType(destination_type, rounded_source)) ==
        DoubleBits(rounded_source)) {
      expected |= (loom_scalar_type_set_t)(1u << destination_type);
    }
  }
  EXPECT_EQ(loom_value_facts_exact_float_types(facts), expected)
      << "source type " << loom_scalar_type_name(source_type)
      << ", binary64 bits " << DoubleBits(rounded_source);
}

static void ExpectFloatRange(loom_scalar_type_t scalar_type,
                             loom_value_facts_t facts, double expected_lo,
                             double expected_hi) {
  double actual_lo = 0.0;
  double actual_hi = 0.0;
  ASSERT_TRUE(loom_value_facts_as_float_range(scalar_type, &facts, &actual_lo,
                                              &actual_hi));
  EXPECT_EQ(DoubleBits(actual_lo), DoubleBits(expected_lo));
  EXPECT_EQ(DoubleBits(actual_hi), DoubleBits(expected_hi));
}

static void ExpectExactFloatTypes(loom_value_facts_t facts,
                                  loom_scalar_type_set_t expected) {
  EXPECT_EQ(loom_value_facts_exact_float_types(facts), expected);
}

static loom_value_facts_t EvaluateIntegerToFloat(
    loom_scalar_type_t source_type, loom_scalar_type_t result_type,
    loom_float_integer_conversion_kind_t kind,
    loom_value_facts_t source_facts) {
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_integer_to_float(source_type, result_type, kind,
                                         &source_facts, &result);
  return result;
}

static loom_value_facts_t EvaluateTurnsFacts(loom_scalar_type_t scalar_type,
                                             loom_float_turns_kind_t kind,
                                             loom_value_facts_t input) {
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_turns(scalar_type, kind, &input, &result);
  return result;
}

static double EvaluateTurns(loom_scalar_type_t scalar_type,
                            loom_float_turns_kind_t kind, double input) {
  return ExactFloatValue(
      scalar_type,
      EvaluateTurnsFacts(scalar_type, kind,
                         loom_value_facts_exact_float(scalar_type, input)));
}

TEST(FloatFacts, BinaryExponentFamily) {
  const iree_fpu_state_t saved =
      iree_fpu_state_push(IREE_FPU_STATE_FLAG_MASK_EXCEPTIONS |
                          IREE_FPU_STATE_FLAG_ROUND_TO_NEAREST);
  struct Format {
    // Source and result floating representation.
    loom_scalar_type_t type;
    // Smallest positive subnormal, expressed exactly in F64.
    double minimum;
    // Base-two exponent of the smallest subnormal.
    int32_t power;
  };
  const Format formats[] = {
      {LOOM_SCALAR_TYPE_F8E4M3, 0x1p-9, -9},
      {LOOM_SCALAR_TYPE_F8E5M2, 0x1p-16, -16},
      {LOOM_SCALAR_TYPE_F16, 0x1p-24, -24},
      {LOOM_SCALAR_TYPE_BF16, 0x1p-133, -133},
      {LOOM_SCALAR_TYPE_F32, 0x1p-149, -149},
      {LOOM_SCALAR_TYPE_F64, 0x1p-1074, -1074},
  };
  for (const auto& format : formats) {
    SCOPED_TRACE(loom_scalar_type_name(format.type));
    for (double sign : {-1.0, 1.0}) {
      auto input =
          loom_value_facts_exact_float(format.type, sign * format.minimum);
      loom_value_facts_mark_subgroup_uniform(&input);
      loom_value_facts_t fraction = {}, exponent = {}, scaled = {};
      loom_value_facts_eval_float_frexp(format.type, &input, &fraction,
                                        &exponent);
      EXPECT_EQ(sign * 0.5, ExactFloatValue(format.type, fraction));
      EXPECT_EQ(format.power + 1, exponent.range_lo);
      EXPECT_TRUE(loom_value_facts_is_exact(exponent));
      EXPECT_TRUE(loom_value_facts_is_subgroup_uniform(fraction));
      EXPECT_TRUE(loom_value_facts_is_subgroup_uniform(exponent));
      loom_value_facts_eval_float_ldexp(format.type, &fraction, &exponent,
                                        &scaled);
      EXPECT_EQ(sign * format.minimum, ExactFloatValue(format.type, scaled));
      for (double multiplier : {1.5, 2.5}) {
        input = loom_value_facts_exact_float(format.type, sign * multiplier);
        exponent = loom_value_facts_exact_i64(format.power);
        loom_value_facts_eval_float_ldexp(format.type, &input, &exponent,
                                          &scaled);
        EXPECT_EQ(sign * 2 * format.minimum,
                  ExactFloatValue(format.type, scaled));
      }
      input = loom_value_facts_exact_float(format.type, sign * 0.0);
      loom_value_facts_eval_float_frexp(format.type, &input, &fraction,
                                        &exponent);
      EXPECT_EQ(DoubleBits(sign * 0.0),
                DoubleBits(ExactFloatValue(format.type, fraction)));
      EXPECT_EQ(0, exponent.range_lo);
    }
    auto input = loom_value_facts_known_nan();
    loom_value_facts_t fraction = {}, exponent = {};
    loom_value_facts_eval_float_frexp(format.type, &input, &fraction,
                                      &exponent);
    EXPECT_TRUE(loom_value_facts_is_nan(fraction));
    EXPECT_TRUE(loom_value_facts_is_exact(exponent));
    EXPECT_EQ(0, exponent.range_lo);
    input = loom_value_facts_unknown();
    loom_value_facts_eval_float_frexp(format.type, &input, &fraction,
                                      &exponent);
    EXPECT_FALSE(loom_value_facts_is_exact(fraction));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(fraction));
    EXPECT_FALSE(loom_value_facts_is_not_nan(fraction));
    EXPECT_EQ(loom_value_facts_is_not_inf(fraction),
              format.type == LOOM_SCALAR_TYPE_F8E4M3);
    EXPECT_TRUE(loom_scalar_type_set_contains(
        loom_value_facts_exact_float_types(fraction), format.type));
    EXPECT_FALSE(loom_value_facts_is_exact(exponent));
  }
  iree_fpu_state_pop(saved);
}

TEST(FloatFacts, FractionRetainsPrecisionAndSpecialValueClasses) {
  for (const auto narrow : {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2,
                            LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_BF16}) {
    SCOPED_TRACE(loom_scalar_type_name(narrow));
    auto input = loom_value_facts_unknown();
    loom_value_facts_t wide, fraction, exponent;
    loom_value_facts_eval_float_conversion(narrow, LOOM_SCALAR_TYPE_F32, {},
                                           &input, &wide);
    loom_value_facts_eval_float_frexp(LOOM_SCALAR_TYPE_F32, &wide, &fraction,
                                      &exponent);
    ExpectExactFloatTypes(fraction, loom_value_facts_exact_float_types(wide));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(fraction));
    EXPECT_FALSE(loom_value_facts_is_not_nan(fraction));
    EXPECT_EQ(loom_value_facts_is_not_inf(fraction),
              narrow == LOOM_SCALAR_TYPE_F8E4M3);
    EXPECT_FALSE(loom_value_facts_is_exact(exponent));
  }

  const auto range =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -1024.0, 0.0);
  loom_value_facts_t input, fraction, exponent;
  loom_value_facts_eval_float_abs(LOOM_SCALAR_TYPE_F32, &range, &input);
  loom_value_facts_eval_float_frexp(LOOM_SCALAR_TYPE_F32, &input, &fraction,
                                    &exponent);
  EXPECT_TRUE(loom_value_facts_is_finite(fraction));
  EXPECT_TRUE(loom_value_facts_float_sign_clear(fraction));
  EXPECT_FALSE(loom_value_facts_has_float_endpoints(fraction));
  EXPECT_TRUE(loom_value_facts_is_not_subnormal(fraction));

  const double infinity = std::numeric_limits<double>::infinity();
  const auto positive =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, infinity);
  const auto negative =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -infinity);
  loom_value_facts_meet(&positive, &negative, &input);
  loom_value_facts_eval_float_frexp(LOOM_SCALAR_TYPE_F32, &input, &fraction,
                                    &exponent);
  EXPECT_TRUE(loom_value_facts_is_inf(fraction));
  EXPECT_FALSE(loom_value_facts_is_exact(fraction));
  EXPECT_TRUE(loom_value_facts_is_exact(exponent));
  EXPECT_EQ(0, exponent.range_lo);
}

TEST(FloatFacts, RemainderPreservesEachFormatsBinaryGrid) {
  const iree_fpu_state_t saved =
      iree_fpu_state_push(IREE_FPU_STATE_FLAG_MASK_EXCEPTIONS |
                          IREE_FPU_STATE_FLAG_ROUND_TO_NEAREST);
  const double minimums[] = {0x1p-9,   0x1p-16,  0x1p-24,
                             0x1p-133, 0x1p-149, 0x1p-1074};
  for (loom_scalar_type_t type = LOOM_SCALAR_TYPE_F8E4M3;
       type <= LOOM_SCALAR_TYPE_F64; ++type) {
    SCOPED_TRACE(loom_scalar_type_name(type));
    for (double unit : {0.25, minimums[type - LOOM_SCALAR_TYPE_F8E4M3]}) {
      for (double numerator_sign : {-1.0, 1.0}) {
        for (double denominator_sign : {-1.0, 1.0}) {
          for (int numerator : {0, 1, 6, 7}) {
            const auto left = loom_value_facts_exact_float(
                type, numerator_sign * numerator * unit);
            const auto right =
                loom_value_facts_exact_float(type, denominator_sign * 3 * unit);
            loom_value_facts_t result = {};
            loom_value_facts_eval_float_binary(type, &left, &right,
                                               iree_math_fmod_f32,
                                               iree_math_fmod_f64, &result);
            EXPECT_EQ(DoubleBits(numerator_sign * (numerator % 3) * unit),
                      DoubleBits(ExactFloatValue(type, result)));
          }
        }
      }
    }
  }
  iree_fpu_state_pop(saved);
}

TEST(FloatFacts, IndependentFloatClassPromises) {
  for (bool not_nan : {false, true}) {
    for (bool not_inf : {false, true}) {
      auto facts = loom_value_facts_unknown();
      loom_value_facts_mark_subgroup_uniform(&facts);
      const auto before = facts;
      loom_value_facts_assume_float_class(&facts, not_nan, not_inf);
      EXPECT_EQ(loom_value_facts_is_not_nan(facts), not_nan);
      EXPECT_EQ(loom_value_facts_is_not_inf(facts), not_inf);
      EXPECT_EQ(loom_value_facts_is_finite(facts), not_nan && not_inf);
      EXPECT_EQ(loom_value_facts_is_float(facts), not_nan || not_inf);
      EXPECT_TRUE(loom_value_facts_is_subgroup_uniform(facts));
      EXPECT_FALSE(loom_value_facts_is_exact(facts));
      EXPECT_FALSE(loom_value_facts_is_not_subnormal(facts));
      EXPECT_EQ(loom_value_facts_exact_float_types(facts),
                LOOM_SCALAR_TYPE_SET_NONE);
      EXPECT_EQ(facts.range_lo, before.range_lo);
      EXPECT_EQ(facts.range_hi, before.range_hi);
    }
  }
  auto facts = loom_value_facts_unknown();
  loom_value_facts_assume_float_class(&facts, true, false);
  loom_value_facts_assume_float_class(&facts, false, true);
  EXPECT_TRUE(loom_value_facts_is_finite(facts));
}

TEST(FloatFacts, FloatClassPromisesPreserveNumericPayloads) {
  for (loom_scalar_type_t type = LOOM_SCALAR_TYPE_F8E4M3;
       type <= LOOM_SCALAR_TYPE_F64; ++type) {
    for (double value : {-0.0, 0.0, 1.125, 0x1p-7}) {
      const auto expected = loom_value_facts_exact_float(type, value);
      auto facts = expected;
      loom_value_facts_assume_float_class(&facts, true, true);
      EXPECT_TRUE(loom_value_facts_equal(facts, expected));
    }
    const auto expected = loom_value_facts_make_float_range(type, -2.5, 7.5);
    auto facts = expected;
    loom_value_facts_assume_float_class(&facts, true, true);
    EXPECT_TRUE(loom_value_facts_equal(facts, expected));
  }
}

TEST(FloatFacts, FloatClassPromisesKeepNonfiniteFactsConsistent) {
  for (double value : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
    const auto expected =
        loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, value);
    for (bool not_nan : {false, true}) {
      for (bool not_inf : {false, true}) {
        auto facts = expected;
        loom_value_facts_assume_float_class(&facts, not_nan, not_inf);
        EXPECT_TRUE(loom_value_facts_equal(facts, expected));
      }
    }
  }
}

TEST(FloatFacts, RetainsRoundedFiniteIntervals) {
  const loom_value_facts_t range =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -128.1, 127.1);
  const double expected_lo = static_cast<double>(static_cast<float>(-128.1));
  const double expected_hi = static_cast<double>(static_cast<float>(127.1));
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, range, expected_lo, expected_hi);
  EXPECT_TRUE(loom_value_facts_is_finite(range));
  EXPECT_TRUE(loom_value_facts_is_not_nan(range));
  EXPECT_TRUE(loom_value_facts_is_not_inf(range));
  EXPECT_FALSE(loom_value_facts_is_exact(range));
  EXPECT_TRUE(loom_value_facts_float_range_within(LOOM_SCALAR_TYPE_F32, range,
                                                  -448.0, 448.0));
  EXPECT_FALSE(loom_value_facts_float_range_within(LOOM_SCALAR_TYPE_F32, range,
                                                   -128.0, 128.0));

  const loom_value_facts_t collapsed = loom_value_facts_make_float_range(
      LOOM_SCALAR_TYPE_F32, 1.0, 1.0 + 0x1p-30);
  EXPECT_TRUE(loom_value_facts_is_exact(collapsed));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F32, collapsed), 1.0);

  loom_value_facts_t class_only = loom_value_facts_unknown();
  class_only.flags = LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_NOT_NAN |
                     LOOM_VALUE_FACT_NOT_INF | LOOM_VALUE_FACT_FINITE;
  double lo = 0.0;
  double hi = 0.0;
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, class_only,
                   -std::numeric_limits<float>::max(),
                   std::numeric_limits<float>::max());

  const loom_value_facts_t overflow = loom_value_facts_make_float_range(
      LOOM_SCALAR_TYPE_F16, -70000.0, 70000.0);
  EXPECT_TRUE(loom_value_facts_is_float(overflow));
  EXPECT_TRUE(loom_value_facts_is_not_nan(overflow));
  EXPECT_FALSE(loom_value_facts_is_finite(overflow));
  EXPECT_FALSE(loom_value_facts_as_float_range(LOOM_SCALAR_TYPE_F16, &overflow,
                                               &lo, &hi));
  EXPECT_TRUE(loom_value_facts_is_unknown(
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, 2.0, 1.0)));
}

TEST(FloatFacts, TracksExactDestinationFormatsWithoutGrowingFacts) {
  static_assert(sizeof(loom_value_facts_t) == 32);
  struct Case {
    loom_scalar_type_t type;
    loom_scalar_type_set_t expected;
  };
  constexpr Case cases[] = {
      {LOOM_SCALAR_TYPE_F8E4M3,
       LOOM_SCALAR_TYPE_SET_F8E4M3 | LOOM_SCALAR_TYPE_SET_F16 |
           LOOM_SCALAR_TYPE_SET_BF16 | LOOM_SCALAR_TYPE_SET_F32 |
           LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F8E5M2,
       LOOM_SCALAR_TYPE_SET_F8E5M2 | LOOM_SCALAR_TYPE_SET_F16 |
           LOOM_SCALAR_TYPE_SET_BF16 | LOOM_SCALAR_TYPE_SET_F32 |
           LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_SET_F16 |
                                 LOOM_SCALAR_TYPE_SET_F32 |
                                 LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_SET_BF16 |
                                  LOOM_SCALAR_TYPE_SET_F32 |
                                  LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F32,
       LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F64, LOOM_SCALAR_TYPE_SET_F64},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(loom_scalar_type_name(test_case.type));
    ExpectExactFloatTypes(
        loom_value_facts_make_float_range(test_case.type, -1.0, 1.0),
        test_case.expected);
  }

  ExpectExactFloatTypes(loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 1.0),
                        LOOM_SCALAR_TYPE_SET_FLOAT);
  ExpectExactFloatTypes(
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -0.0),
      LOOM_SCALAR_TYPE_SET_FLOAT);
  ExpectExactFloatTypes(loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 1.1),
                        LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64);
}

TEST(FloatFacts, ExactDestinationFormatsMatchNarrowFormatRoundTrips) {
  for (uint32_t bits = 0; bits <= UINT8_MAX; ++bits) {
    const double e4m3 = iree_math_f8e4m3fn_to_f64((uint8_t)bits);
    if (std::isfinite(e4m3)) {
      ExpectExactFloatTypesMatchRoundTrips(LOOM_SCALAR_TYPE_F8E4M3, e4m3);
    }
    const double e5m2 = iree_math_f8e5m2_to_f64((uint8_t)bits);
    if (std::isfinite(e5m2)) {
      ExpectExactFloatTypesMatchRoundTrips(LOOM_SCALAR_TYPE_F8E5M2, e5m2);
    }
  }

  for (uint32_t bits = 0; bits <= UINT16_MAX; ++bits) {
    const double f16 = iree_math_f16_to_f64((uint16_t)bits);
    if (std::isfinite(f16)) {
      ExpectExactFloatTypesMatchRoundTrips(LOOM_SCALAR_TYPE_F16, f16);
    }
    const double bf16 = iree_math_bf16_to_f64((uint16_t)bits);
    if (std::isfinite(bf16)) {
      ExpectExactFloatTypesMatchRoundTrips(LOOM_SCALAR_TYPE_BF16, bf16);
    }
  }
}

TEST(FloatFacts, NonfiniteValuesDoNotConstrainFiniteDestinationFormats) {
  const double infinity = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (loom_scalar_type_t type = LOOM_SCALAR_TYPE_F8E4M3;
       type <= LOOM_SCALAR_TYPE_F64; ++type) {
    SCOPED_TRACE(loom_scalar_type_name(type));
    for (const double value : {infinity, -infinity, nan}) {
      const loom_value_facts_t facts =
          loom_value_facts_exact_float(type, value);
      ExpectExactFloatTypes(facts, LOOM_SCALAR_TYPE_SET_FLOAT);
      const bool saturates =
          type == LOOM_SCALAR_TYPE_F8E4M3 && !std::isnan(value);
      EXPECT_EQ(loom_value_facts_is_finite(facts), saturates);
      EXPECT_EQ(loom_value_facts_is_nan(facts), std::isnan(value));
      EXPECT_EQ(loom_value_facts_is_inf(facts),
                !std::isnan(value) && !saturates);
      if (saturates) {
        EXPECT_DOUBLE_EQ(ExactFloatValue(type, facts),
                         std::copysign(448.0, value));
      }
    }
  }

  const loom_value_facts_t raw_nan = loom_value_facts_known_nan();
  ExpectExactFloatTypes(raw_nan, LOOM_SCALAR_TYPE_SET_FLOAT);
  EXPECT_TRUE(loom_value_facts_is_nan(raw_nan));
  EXPECT_FALSE(loom_value_facts_is_finite(raw_nan));
  EXPECT_FALSE(loom_value_facts_is_exact(raw_nan));
}

TEST(FloatFacts, ExactNaNsUseCanonicalPositiveQuietPayload) {
  const double negative_payload_nan =
      DoubleFromBits(UINT64_C(0xFFF8000000000042));
  for (const loom_scalar_type_t type : {
           LOOM_SCALAR_TYPE_F8E4M3,
           LOOM_SCALAR_TYPE_F8E5M2,
           LOOM_SCALAR_TYPE_F16,
           LOOM_SCALAR_TYPE_BF16,
           LOOM_SCALAR_TYPE_F32,
           LOOM_SCALAR_TYPE_F64,
       }) {
    SCOPED_TRACE(loom_scalar_type_name(type));
    const loom_value_facts_t facts =
        loom_value_facts_exact_float(type, negative_payload_nan);
    EXPECT_EQ(DoubleBits(ExactFloatValue(type, facts)),
              UINT64_C(0x7FF8000000000000));
  }
}

TEST(FloatFacts, NonfiniteAlternativesPreserveFiniteRepresentability) {
  const loom_value_facts_t narrow =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_BF16, -1.0, 1.0);
  loom_value_facts_t wide = loom_value_facts_unknown();
  loom_value_facts_eval_float_conversion(
      LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32, {}, &narrow, &wide);
  const double infinity = std::numeric_limits<double>::infinity();
  const loom_value_facts_t alternatives[] = {
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, infinity),
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -infinity),
      loom_value_facts_known_nan(),
  };
  for (const loom_value_facts_t alternative : alternatives) {
    loom_value_facts_t joined = loom_value_facts_unknown();
    loom_value_facts_meet(&wide, &alternative, &joined);
    ExpectExactFloatTypes(joined, loom_value_facts_exact_float_types(wide));
    EXPECT_FALSE(loom_value_facts_is_finite(joined));
    EXPECT_FALSE(loom_value_facts_is_exact(joined));
    EXPECT_EQ(loom_value_facts_is_not_nan(joined),
              loom_value_facts_is_not_nan(alternative));
  }
}

TEST(FloatFacts, ExactDestinationFormatsMatchWideFormatRoundTrips) {
  constexpr uint32_t kF32Fractions[] = {
      0,
      1,
      2,
      (UINT32_C(1) << 12) - 1,
      UINT32_C(1) << 12,
      (UINT32_C(1) << 13) - 1,
      UINT32_C(1) << 13,
      (UINT32_C(1) << 16) - 1,
      UINT32_C(1) << 16,
      UINT32_C(0x00400000),
      UINT32_C(0x007FFFFE),
      UINT32_C(0x007FFFFF),
  };
  for (uint32_t exponent = 0; exponent < UINT32_C(0xFF); ++exponent) {
    for (uint32_t fraction : kF32Fractions) {
      for (uint32_t sign = 0; sign <= 1; ++sign) {
        const uint32_t bits = (sign << 31) | (exponent << 23) | fraction;
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        ExpectExactFloatTypesMatchRoundTrips(LOOM_SCALAR_TYPE_F32,
                                             (double)value);
      }
    }
  }

  constexpr uint64_t kF64Fractions[] = {
      0,
      1,
      2,
      (UINT64_C(1) << 28) - 1,
      UINT64_C(1) << 28,
      (UINT64_C(1) << 29) - 1,
      UINT64_C(1) << 29,
      (UINT64_C(1) << 42) - 1,
      UINT64_C(1) << 42,
      UINT64_C(0x0008000000000000),
      UINT64_C(0x000FFFFFFFFFFFFE),
      UINT64_C(0x000FFFFFFFFFFFFF),
  };
  for (uint64_t exponent = 0; exponent < UINT64_C(0x7FF); ++exponent) {
    for (uint64_t fraction : kF64Fractions) {
      for (uint64_t sign = 0; sign <= 1; ++sign) {
        const uint64_t bits = (sign << 63) | (exponent << 52) | fraction;
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        ExpectExactFloatTypesMatchRoundTrips(LOOM_SCALAR_TYPE_F64, value);
      }
    }
  }
}

TEST(FloatFacts, ExactDestinationFormatsJoinAndDoNotBecomeTopology) {
  loom_value_facts_t lhs =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -128.0, 127.0);
  loom_value_facts_set_exact_float_types(&lhs, LOOM_SCALAR_TYPE_SET_BF16 |
                                                   LOOM_SCALAR_TYPE_SET_F32 |
                                                   LOOM_SCALAR_TYPE_SET_F64);
  loom_value_facts_t rhs =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -16.0, 16.0);
  loom_value_facts_set_exact_float_types(&rhs, LOOM_SCALAR_TYPE_SET_F16 |
                                                   LOOM_SCALAR_TYPE_SET_F32 |
                                                   LOOM_SCALAR_TYPE_SET_F64);

  loom_value_facts_meet(&lhs, &rhs, &lhs);
  ExpectExactFloatTypes(lhs,
                        LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64);
  EXPECT_EQ(loom_value_facts_topology_domain(lhs), nullptr);
  EXPECT_FALSE(loom_value_facts_mark_topology_domain(
      &lhs, LOOM_VALUE_FACT_TOPOLOGY_VALUE_WORKITEM_ID,
      LOOM_VALUE_FACT_TOPOLOGY_AXIS_X));
}

TEST(FloatFacts, PreservesExactFormatsThroughSelectionAndSignOperations) {
  constexpr loom_scalar_type_set_t kExactByteTypes =
      LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_BF16 |
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64;
  constexpr loom_scalar_type_set_t kWideTypes =
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64;
  const loom_value_facts_t byte = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, loom_value_facts_unknown());

  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_negate(LOOM_SCALAR_TYPE_F32, &byte, &result);
  EXPECT_TRUE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(result));
  ExpectExactFloatTypes(result, kExactByteTypes);

  loom_value_facts_eval_float_abs(LOOM_SCALAR_TYPE_F32, &byte, &result);
  EXPECT_TRUE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(result));
  ExpectExactFloatTypes(result, kExactByteTypes);

  const loom_value_facts_t unknown_sign = loom_value_facts_unknown();
  loom_value_facts_eval_float_copysign(LOOM_SCALAR_TYPE_F32, &byte,
                                       &unknown_sign, &result);
  EXPECT_TRUE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(result));
  ExpectExactFloatTypes(result, kExactByteTypes);

  const loom_value_facts_t word = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, loom_value_facts_unknown());
  loom_value_facts_eval_float_minmax(
      LOOM_SCALAR_TYPE_F32, LOOM_FLOAT_MINMAX_MINIMUM, &byte, &word, &result);
  EXPECT_TRUE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(result));
  ExpectExactFloatTypes(result, kWideTypes);

  const loom_value_facts_t lower =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -64.0);
  const loom_value_facts_t upper =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 64.0);
  loom_value_facts_eval_float_clamp(LOOM_SCALAR_TYPE_F32,
                                    LOOM_FLOAT_CLAMP_ORDERED, &byte, &lower,
                                    &upper, &result);
  EXPECT_TRUE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(result));
  ExpectExactFloatTypes(result, kExactByteTypes);

  const loom_float_conversion_policy_t strict = {0};
  loom_value_facts_eval_float_conversion(
      LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_BF16, strict, &byte, &result);
  EXPECT_TRUE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(result));
  ExpectExactFloatTypes(result, kExactByteTypes);
}

TEST(FloatFacts, ClassifiesExactPowersOfTwoAtEveryDeclaredWidth) {
  struct Case {
    loom_scalar_type_t type;
    int32_t minimum_subnormal_exponent;
  };
  const Case cases[] = {
      {LOOM_SCALAR_TYPE_F8E4M3, -9}, {LOOM_SCALAR_TYPE_F8E5M2, -16},
      {LOOM_SCALAR_TYPE_F16, -24},   {LOOM_SCALAR_TYPE_BF16, -133},
      {LOOM_SCALAR_TYPE_F32, -149},  {LOOM_SCALAR_TYPE_F64, -1074},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(loom_scalar_type_name(test_case.type));
    int32_t exponent = 0;
    EXPECT_TRUE(loom_value_facts_as_exact_power_of_two_float(
        test_case.type, loom_value_facts_exact_float(test_case.type, -8.0),
        &exponent));
    EXPECT_EQ(exponent, 3);

    loom_value_facts_t minimum_subnormal = loom_value_facts_unknown();
    ASSERT_TRUE(loom_value_facts_from_float_bits(test_case.type, 1,
                                                 &minimum_subnormal));
    EXPECT_TRUE(loom_value_facts_as_exact_power_of_two_float(
        test_case.type, minimum_subnormal, &exponent));
    EXPECT_EQ(exponent, test_case.minimum_subnormal_exponent);

    EXPECT_FALSE(loom_value_facts_as_exact_power_of_two_float(
        test_case.type, loom_value_facts_exact_float(test_case.type, 1.5),
        &exponent));
    EXPECT_FALSE(loom_value_facts_as_exact_power_of_two_float(
        test_case.type, loom_value_facts_exact_float(test_case.type, -0.0),
        &exponent));
  }

  int32_t exponent = 0;
  EXPECT_FALSE(loom_value_facts_as_exact_power_of_two_float(
      LOOM_SCALAR_TYPE_F32,
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, INFINITY), &exponent));
  EXPECT_FALSE(loom_value_facts_as_exact_power_of_two_float(
      LOOM_SCALAR_TYPE_F32, loom_value_facts_known_nan(), &exponent));
  EXPECT_FALSE(loom_value_facts_as_exact_power_of_two_float(
      LOOM_SCALAR_TYPE_F32, loom_value_facts_unknown(), &exponent));
}

TEST(FloatFacts, ClassifiesSubnormalsAtEveryDeclaredWidth) {
  struct Case {
    loom_scalar_type_t type;
    int32_t minimum_normal_exponent;
    int32_t minimum_subnormal_exponent;
  };
  const Case cases[] = {
      {LOOM_SCALAR_TYPE_F8E4M3, -6, -9},  {LOOM_SCALAR_TYPE_F8E5M2, -14, -16},
      {LOOM_SCALAR_TYPE_F16, -14, -24},   {LOOM_SCALAR_TYPE_BF16, -126, -133},
      {LOOM_SCALAR_TYPE_F32, -126, -149}, {LOOM_SCALAR_TYPE_F64, -1022, -1074},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(loom_scalar_type_name(test_case.type));
    EXPECT_FALSE(loom_value_facts_is_not_subnormal(loom_value_facts_exact_float(
        test_case.type,
        std::ldexp(1.0, test_case.minimum_subnormal_exponent))));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(
        loom_value_facts_exact_float(test_case.type, 0.0)));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(loom_value_facts_exact_float(
        test_case.type, std::ldexp(1.0, test_case.minimum_normal_exponent))));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(
        loom_value_facts_exact_float(test_case.type, INFINITY)));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(
        loom_value_facts_exact_float(test_case.type, NAN)));
  }

  EXPECT_TRUE(loom_value_facts_is_not_subnormal(
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, 1.0, 2.0)));
  EXPECT_TRUE(loom_value_facts_is_not_subnormal(
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -0.0, 0.0)));
  EXPECT_FALSE(loom_value_facts_is_not_subnormal(
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, 0.0, 2.0)));
}

TEST(FloatFacts, AppliesIndependentConversionSubnormalPermissions) {
  const loom_float_conversion_policy_t strict = {0};
  const loom_float_conversion_policy_t flush_input = {
      .may_flush_input_subnormal = true,
      .may_flush_result_subnormal = false,
  };
  const loom_float_conversion_policy_t flush_result = {
      .may_flush_input_subnormal = false,
      .may_flush_result_subnormal = true,
  };

  const loom_value_facts_t f16_subnormal =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F16, 0x1p-24);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F16,
                                         LOOM_SCALAR_TYPE_F32, strict,
                                         &f16_subnormal, &result);
  EXPECT_TRUE(loom_value_facts_is_exact(result));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F32, result), 0x1p-24);

  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F16,
                                         LOOM_SCALAR_TYPE_F32, flush_input,
                                         &f16_subnormal, &result);
  EXPECT_FALSE(loom_value_facts_is_exact(result));
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, result, 0.0, 0x1p-24);

  const loom_value_facts_t f64_normal_f32_subnormal =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, 0x1p-149);
  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F64,
                                         LOOM_SCALAR_TYPE_F32, flush_input,
                                         &f64_normal_f32_subnormal, &result);
  EXPECT_TRUE(loom_value_facts_is_exact(result));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F32, result), 0x1p-149);

  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F64,
                                         LOOM_SCALAR_TYPE_F32, flush_result,
                                         &f64_normal_f32_subnormal, &result);
  EXPECT_FALSE(loom_value_facts_is_exact(result));
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, result, 0.0, 0x1p-149);

  const loom_value_facts_t normal =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 1.0);
  const loom_float_conversion_policy_t flush_both = {
      .may_flush_input_subnormal = true,
      .may_flush_result_subnormal = true,
  };
  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F32,
                                         LOOM_SCALAR_TYPE_BF16, flush_both,
                                         &normal, &result);
  EXPECT_TRUE(loom_value_facts_is_exact(result));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_BF16, result), 1.0);

  const loom_value_facts_t positive_subnormal_range =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F16, 0x1p-24, 0x1p-23);
  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F16,
                                         LOOM_SCALAR_TYPE_F32, flush_input,
                                         &positive_subnormal_range, &result);
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, result, 0.0, 0x1p-23);

  const loom_value_facts_t negative_subnormal_range =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F16, -0x1p-23,
                                        -0x1p-24);
  loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F16,
                                         LOOM_SCALAR_TYPE_F32, flush_input,
                                         &negative_subnormal_range, &result);
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, result, -0x1p-23, -0.0);
}

TEST(FloatFacts, ConversionUsesTheSourceFormatsMinimumMagnitude) {
  struct Case {
    // Source format whose entire value domain is converted.
    loom_scalar_type_t source_type;
    // Destinations whose normal range contains every nonzero source value.
    loom_scalar_type_set_t normal_destinations;
  };
  const Case cases[] = {
      {LOOM_SCALAR_TYPE_F8E4M3,
       LOOM_SCALAR_TYPE_SET_F8E5M2 | LOOM_SCALAR_TYPE_SET_F16 |
           LOOM_SCALAR_TYPE_SET_BF16 | LOOM_SCALAR_TYPE_SET_F32 |
           LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_SET_BF16 |
                                    LOOM_SCALAR_TYPE_SET_F32 |
                                    LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F16, LOOM_SCALAR_TYPE_SET_BF16 |
                                 LOOM_SCALAR_TYPE_SET_F32 |
                                 LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F64, LOOM_SCALAR_TYPE_SET_NONE},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(loom_scalar_type_name(test_case.source_type));
    for (loom_scalar_type_t result_type = LOOM_SCALAR_TYPE_F8E4M3;
         result_type <= LOOM_SCALAR_TYPE_F64; ++result_type) {
      SCOPED_TRACE(loom_scalar_type_name(result_type));
      for (const loom_value_facts_t input :
           {loom_value_facts_unknown(),
            loom_value_facts_make_float_range(test_case.source_type, -1.0,
                                              1.0)}) {
        for (bool flush_input : {false, true}) {
          for (bool flush_result : {false, true}) {
            const loom_float_conversion_policy_t policy = {
                .may_flush_input_subnormal = flush_input,
                .may_flush_result_subnormal = flush_result,
            };
            loom_value_facts_t result;
            loom_value_facts_eval_float_conversion(
                test_case.source_type, result_type, policy, &input, &result);
            EXPECT_EQ(loom_value_facts_is_not_subnormal(result),
                      loom_scalar_type_set_contains(
                          test_case.normal_destinations, result_type));
          }
        }
      }
    }
  }
}

TEST(FloatFacts, ConversionFlushingPreservesRepresentableFormats) {
  const loom_float_conversion_policy_t strict = {0};
  for (loom_scalar_type_t source_type = LOOM_SCALAR_TYPE_F8E4M3;
       source_type <= LOOM_SCALAR_TYPE_F64; ++source_type) {
    SCOPED_TRACE(loom_scalar_type_name(source_type));
    const loom_value_facts_t unknown = loom_value_facts_unknown();
    loom_value_facts_t wide = loom_value_facts_unknown();
    loom_value_facts_eval_float_conversion(source_type, LOOM_SCALAR_TYPE_F64,
                                           strict, &unknown, &wide);
    for (loom_scalar_type_t result_type = LOOM_SCALAR_TYPE_F8E4M3;
         result_type <= LOOM_SCALAR_TYPE_F64; ++result_type) {
      SCOPED_TRACE(loom_scalar_type_name(result_type));
      for (bool widened_input : {false, true}) {
        SCOPED_TRACE(widened_input);
        const loom_scalar_type_t input_type =
            widened_input ? LOOM_SCALAR_TYPE_F64 : source_type;
        const loom_value_facts_t input = widened_input ? wide : unknown;
        loom_value_facts_t exact = loom_value_facts_unknown();
        loom_value_facts_eval_float_conversion(input_type, result_type, strict,
                                               &input, &exact);
        for (bool flush_input : {false, true}) {
          for (bool flush_result : {false, true}) {
            SCOPED_TRACE(flush_input);
            SCOPED_TRACE(flush_result);
            const loom_float_conversion_policy_t policy = {
                .may_flush_input_subnormal = flush_input,
                .may_flush_result_subnormal = flush_result,
            };
            loom_value_facts_t result = loom_value_facts_unknown();
            loom_value_facts_eval_float_conversion(input_type, result_type,
                                                   policy, &input, &result);
            ExpectExactFloatTypes(result,
                                  loom_value_facts_exact_float_types(exact));
          }
        }
      }
    }
  }
}

TEST(FloatFacts, ConversionRetainsClassFactsAcrossFormatsAndPolicies) {
  struct Format {
    // Source format of the class-only facts.
    loom_scalar_type_t type;
    // Largest finite magnitude, independently of the conversion policy.
    double maximum;
    // Destinations that cannot overflow a finite source, including saturation.
    loom_scalar_type_set_t finite_destinations;
    // Destinations that keep a normal-or-zero source out of subnormals.
    loom_scalar_type_set_t normal_destinations;
  };
  const Format formats[] = {
      {LOOM_SCALAR_TYPE_F8E4M3, 448.0, LOOM_SCALAR_TYPE_SET_FLOAT,
       LOOM_SCALAR_TYPE_SET_FLOAT},
      {LOOM_SCALAR_TYPE_F8E5M2, 57344.0, LOOM_SCALAR_TYPE_SET_FLOAT,
       LOOM_SCALAR_TYPE_SET_FLOAT & ~LOOM_SCALAR_TYPE_SET_F8E4M3},
      {LOOM_SCALAR_TYPE_F16, 65504.0,
       LOOM_SCALAR_TYPE_SET_FLOAT & ~LOOM_SCALAR_TYPE_SET_F8E5M2,
       LOOM_SCALAR_TYPE_SET_FLOAT & ~LOOM_SCALAR_TYPE_SET_F8E4M3},
      {LOOM_SCALAR_TYPE_BF16, 0x1.fep127,
       LOOM_SCALAR_TYPE_SET_F8E4M3 | LOOM_SCALAR_TYPE_SET_BF16 |
           LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64,
       LOOM_SCALAR_TYPE_SET_BF16 | LOOM_SCALAR_TYPE_SET_F32 |
           LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F32, std::numeric_limits<float>::max(),
       LOOM_SCALAR_TYPE_SET_F8E4M3 | LOOM_SCALAR_TYPE_SET_F32 |
           LOOM_SCALAR_TYPE_SET_F64,
       LOOM_SCALAR_TYPE_SET_BF16 | LOOM_SCALAR_TYPE_SET_F32 |
           LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_F64, std::numeric_limits<double>::max(),
       LOOM_SCALAR_TYPE_SET_F8E4M3 | LOOM_SCALAR_TYPE_SET_F64,
       LOOM_SCALAR_TYPE_SET_F64},
  };
  const uint32_t classes[] = {
      0,
      LOOM_VALUE_FACT_NOT_NAN,
      LOOM_VALUE_FACT_NOT_INF,
      LOOM_VALUE_FACT_FINITE,
      LOOM_VALUE_FACT_NOT_SUBNORMAL,
      LOOM_VALUE_FACT_NAN | LOOM_VALUE_FACT_NOT_INF |
          LOOM_VALUE_FACT_NOT_SUBNORMAL,
      LOOM_VALUE_FACT_INF | LOOM_VALUE_FACT_NOT_NAN |
          LOOM_VALUE_FACT_NOT_SUBNORMAL,
  };
  for (const Format& source : formats) {
    SCOPED_TRACE(loom_scalar_type_name(source.type));
    const loom_value_facts_t unknown = loom_value_facts_unknown();
    loom_value_facts_t extended;
    loom_value_facts_eval_float_conversion(source.type, LOOM_SCALAR_TYPE_F64,
                                           {}, &unknown, &extended);
    loom_value_facts_assume_float_class(&extended, true, true);
    ExpectFloatRange(LOOM_SCALAR_TYPE_F64, extended, -source.maximum,
                     source.maximum);
    for (const Format& destination : formats) {
      SCOPED_TRACE(loom_scalar_type_name(destination.type));
      for (uint32_t classification : classes) {
        SCOPED_TRACE(classification);
        if (source.type == LOOM_SCALAR_TYPE_F8E4M3 &&
            (classification & LOOM_VALUE_FACT_INF)) {
          continue;
        }
        loom_value_facts_t input = loom_value_facts_unknown();
        input.flags = LOOM_VALUE_FACT_FLOAT | classification;
        for (bool flush_input : {false, true}) {
          for (bool flush_result : {false, true}) {
            SCOPED_TRACE(flush_input);
            SCOPED_TRACE(flush_result);
            const loom_float_conversion_policy_t policy = {
                .may_flush_input_subnormal = flush_input,
                .may_flush_result_subnormal = flush_result,
            };
            loom_value_facts_t result;
            loom_value_facts_eval_float_conversion(
                source.type, destination.type, policy, &input, &result);
            const bool not_nan = loom_value_facts_is_not_nan(input);
            const bool not_inf =
                loom_value_facts_is_nan(input) ||
                destination.type == LOOM_SCALAR_TYPE_F8E4M3 ||
                ((source.type == LOOM_SCALAR_TYPE_F8E4M3 ||
                  loom_value_facts_is_not_inf(input)) &&
                 loom_scalar_type_set_contains(source.finite_destinations,
                                               destination.type));
            EXPECT_EQ(loom_value_facts_is_not_nan(result), not_nan);
            EXPECT_EQ(loom_value_facts_is_not_inf(result), not_inf);
            EXPECT_EQ(loom_value_facts_is_finite(result), not_nan && not_inf);
            double lo = 0.0, hi = 0.0;
            EXPECT_EQ(loom_value_facts_as_float_range(destination.type, &result,
                                                      &lo, &hi),
                      not_nan && not_inf);
            if (not_nan && not_inf) {
              const double input_limit =
                  source.type == LOOM_SCALAR_TYPE_F8E4M3 ||
                          loom_value_facts_is_not_inf(input)
                      ? source.maximum
                      : std::numeric_limits<double>::infinity();
              const double limit =
                  RoundToScalarType(destination.type, input_limit);
              EXPECT_EQ(lo, -limit);
              EXPECT_EQ(hi, limit);
            }
            EXPECT_EQ(loom_value_facts_is_nan(result),
                      loom_value_facts_is_nan(input));
            EXPECT_EQ(loom_value_facts_is_inf(result),
                      loom_value_facts_is_inf(input) && !not_inf);
            if (loom_value_facts_is_nan(input) ||
                loom_value_facts_is_inf(input)) {
              EXPECT_TRUE(loom_value_facts_is_not_subnormal(result));
            } else if (loom_value_facts_is_not_subnormal(input)) {
              EXPECT_EQ(loom_value_facts_is_not_subnormal(result),
                        loom_scalar_type_set_contains(
                            source.normal_destinations, destination.type));
            }
          }
        }
      }
    }
  }
}

TEST(FloatFacts, FlushedSubnormalAlternativesRetainFormatsButNotExactValues) {
  const loom_float_conversion_policy_t flush_both = {
      .may_flush_input_subnormal = true,
      .may_flush_result_subnormal = true,
  };
  for (double sign : {-1.0, 1.0}) {
    SCOPED_TRACE(sign);
    const loom_value_facts_t input =
        loom_value_facts_exact_float(LOOM_SCALAR_TYPE_BF16, sign * 0x1p-133);
    loom_value_facts_t wide = loom_value_facts_unknown();
    loom_value_facts_eval_float_conversion(
        LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32, flush_both, &input, &wide);
    EXPECT_FALSE(loom_value_facts_is_exact(wide));
    EXPECT_TRUE(
        loom_value_facts_is_exact_float_type(wide, LOOM_SCALAR_TYPE_BF16));
    loom_value_facts_t narrow = loom_value_facts_unknown();
    loom_value_facts_eval_float_conversion(LOOM_SCALAR_TYPE_F32,
                                           LOOM_SCALAR_TYPE_BF16, flush_both,
                                           &wide, &narrow);
    EXPECT_FALSE(loom_value_facts_is_exact(narrow));
    double range_lo = 0.0;
    double range_hi = 0.0;
    ASSERT_TRUE(loom_value_facts_as_float_range(LOOM_SCALAR_TYPE_BF16, &narrow,
                                                &range_lo, &range_hi));
    EXPECT_DOUBLE_EQ(range_lo, sign < 0.0 ? -0x1p-133 : 0.0);
    EXPECT_DOUBLE_EQ(range_hi, sign < 0.0 ? -0.0 : 0x1p-133);
  }
}

TEST(FloatFacts, JoinsFiniteIntervalsAndSupportsAliasedOutput) {
  loom_value_facts_t lhs =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -2.0, 1.0);
  const loom_value_facts_t rhs =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -1.0, 3.0);
  loom_value_facts_meet(&lhs, &rhs, &lhs);
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, lhs, -2.0, 3.0);
  EXPECT_TRUE(loom_value_facts_is_finite(lhs));
  EXPECT_FALSE(loom_value_facts_is_exact(lhs));

  loom_value_facts_t class_only = loom_value_facts_unknown();
  class_only.flags = LOOM_VALUE_FACT_FLOAT | LOOM_VALUE_FACT_NOT_NAN |
                     LOOM_VALUE_FACT_NOT_INF | LOOM_VALUE_FACT_FINITE;
  loom_value_facts_t joined = loom_value_facts_unknown();
  loom_value_facts_meet(&lhs, &class_only, &joined);
  EXPECT_TRUE(loom_value_facts_is_finite(joined));
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, joined,
                   -std::numeric_limits<float>::max(),
                   std::numeric_limits<float>::max());

  const loom_value_facts_t reversed_zeros =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, 0.0, -0.0);
  ExpectFloatRange(LOOM_SCALAR_TYPE_F32, reversed_zeros, -0.0, 0.0);
  EXPECT_FALSE(loom_value_facts_is_exact(reversed_zeros));
}

TEST(FloatFacts, JoinsSignedZerosAndSubnormalsInEitherOrder) {
  constexpr uint64_t sign_bit = UINT64_C(1) << 63;
  constexpr uint64_t ordered[] = {
      sign_bit | 2, sign_bit | 1, sign_bit, 0, 1, 2};
  for (size_t i = 0; i < IREE_ARRAYSIZE(ordered); ++i) {
    for (size_t j = i; j < IREE_ARRAYSIZE(ordered); ++j) {
      const double lo = DoubleFromBits(ordered[i]);
      const double hi = DoubleFromBits(ordered[j]);
      const loom_value_facts_t lower =
          loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, lo);
      const loom_value_facts_t upper =
          loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, hi);
      loom_value_facts_t forward, reverse;
      const iree_fpu_state_t saved =
          iree_fpu_state_push(IREE_FPU_STATE_FLAG_FLUSH_DENORMALS_TO_ZERO |
                              IREE_FPU_STATE_FLAG_MASK_EXCEPTIONS);
      loom_value_facts_meet(&lower, &upper, &forward);
      loom_value_facts_meet(&upper, &lower, &reverse);
      iree_fpu_state_pop(saved);
      ExpectFloatRange(LOOM_SCALAR_TYPE_F64, forward, lo, hi);
      ExpectFloatRange(LOOM_SCALAR_TYPE_F64, reverse, lo, hi);
      EXPECT_EQ(loom_value_facts_is_exact(forward), i == j);
      EXPECT_EQ(loom_value_facts_is_exact(reverse), i == j);
    }
  }
}

TEST(FloatFacts, IntegerToFloatRetainsDeclaredTypeDomains) {
  struct Case {
    loom_scalar_type_t source_type;
    loom_float_integer_conversion_kind_t kind;
    double expected_lo;
    double expected_hi;
  };
  const Case cases[] = {
      {LOOM_SCALAR_TYPE_I1, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -1.0, 0.0},
      {LOOM_SCALAR_TYPE_I8, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -128.0,
       127.0},
      {LOOM_SCALAR_TYPE_I16, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -32768.0,
       32767.0},
      {LOOM_SCALAR_TYPE_I32, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
       -2147483648.0, 2147483648.0},
      {LOOM_SCALAR_TYPE_I1, LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 0.0, 1.0},
      {LOOM_SCALAR_TYPE_I8, LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 0.0, 255.0},
      {LOOM_SCALAR_TYPE_I16, LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 0.0,
       65535.0},
      {LOOM_SCALAR_TYPE_I32, LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 0.0,
       4294967296.0},
  };
  for (const Case& test_case : cases) {
    SCOPED_TRACE(loom_scalar_type_name(test_case.source_type));
    const loom_value_facts_t result =
        EvaluateIntegerToFloat(test_case.source_type, LOOM_SCALAR_TYPE_F32,
                               test_case.kind, loom_value_facts_unknown());
    ExpectFloatRange(LOOM_SCALAR_TYPE_F32, result, test_case.expected_lo,
                     test_case.expected_hi);
    EXPECT_TRUE(loom_value_facts_is_finite(result));
    EXPECT_TRUE(loom_value_facts_is_not_subnormal(result));
  }

  const loom_value_facts_t signed_i64 = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F64,
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, loom_value_facts_unknown());
  ExpectFloatRange(LOOM_SCALAR_TYPE_F64, signed_i64,
                   static_cast<double>(INT64_MIN),
                   static_cast<double>(INT64_MAX));
  const loom_value_facts_t unsigned_i64 = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F64,
      LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, loom_value_facts_unknown());
  ExpectFloatRange(LOOM_SCALAR_TYPE_F64, unsigned_i64, 0.0,
                   static_cast<double>(UINT64_MAX));
}

TEST(FloatFacts, ConvertedIntegersStayWholeAfterRounding) {
  for (loom_scalar_type_t type = LOOM_SCALAR_TYPE_F8E4M3;
       type <= LOOM_SCALAR_TYPE_F64; ++type) {
    loom_value_facts_t subnormal = loom_value_facts_unknown();
    ASSERT_TRUE(loom_value_facts_from_float_bits(type, 1, &subnormal));
    EXPECT_FALSE(loom_value_facts_float_integral_when_finite(subnormal));
    for (const auto kind : {LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                            LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED}) {
      for (const auto width :
           {LOOM_SCALAR_TYPE_I1, LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_I16,
            LOOM_SCALAR_TYPE_I32, LOOM_SCALAR_TYPE_I64}) {
        const auto converted = EvaluateIntegerToFloat(
            width, type, kind, loom_value_facts_unknown());
        EXPECT_TRUE(loom_value_facts_float_integral_when_finite(converted));
        EXPECT_EQ(loom_value_facts_topology_domain(converted), nullptr);
      }
    }
  }

  // A nonfinite alternative does not invalidate a proof about finite values.
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(
      loom_value_facts_known_nan()));
  const auto word = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I32, LOOM_SCALAR_TYPE_F32,
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, loom_value_facts_unknown());
  const auto whole = loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -3.0);
  const auto fraction = loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 0.5);
  auto merged = loom_value_facts_unknown();
  loom_value_facts_meet(&word, &whole, &merged);
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(merged));
  loom_value_facts_meet(&merged, &fraction, &merged);
  EXPECT_FALSE(loom_value_facts_float_integral_when_finite(merged));

  // A continuous interval with integral endpoints still admits fractions.
  const auto interval =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -3, 3);
  EXPECT_FALSE(loom_value_facts_float_integral_when_finite(interval));
  EXPECT_TRUE(loom_value_facts_float_integral_when_finite(
      loom_value_facts_narrow(LOOM_SCALAR_TYPE_F32, interval, word)));
  loom_value_facts_t fraction_part, exponent;
  loom_value_facts_eval_float_frexp(LOOM_SCALAR_TYPE_F32, &word, &fraction_part,
                                    &exponent);
  EXPECT_FALSE(loom_value_facts_float_integral_when_finite(fraction_part));

  auto cluster = loom_value_facts_unknown();
  ASSERT_TRUE(loom_value_facts_mark_topology_domain(
      &cluster, LOOM_VALUE_FACT_TOPOLOGY_VALUE_CLUSTER_ID,
      LOOM_VALUE_FACT_TOPOLOGY_AXIS_X));
  EXPECT_FALSE(loom_value_facts_float_integral_when_finite(cluster));
}

TEST(FloatFacts, IntegerToFloatProvesCompleteExactDomains) {
  constexpr loom_scalar_type_set_t kAllFloatTypes = LOOM_SCALAR_TYPE_SET_FLOAT;
  constexpr loom_scalar_type_set_t kExactByteTypes =
      LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_BF16 |
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64;
  constexpr loom_scalar_type_set_t kWideTypes =
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64;

  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I1, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_unknown()),
      kAllFloatTypes);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_unknown()),
      kExactByteTypes);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                             loom_value_facts_unknown()),
      kExactByteTypes);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_unknown()),
      kWideTypes);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I32, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                             loom_value_facts_unknown()),
      kWideTypes);
}

TEST(FloatFacts, IntegerConversionExactnessPrecedesRounding) {
  const struct {
    // Complete integer domain being converted.
    loom_scalar_type_t source_type;
    // Formats that preserve every integer in that domain.
    loom_scalar_type_set_t exact_types;
  } cases[] = {
      {LOOM_SCALAR_TYPE_I1, LOOM_SCALAR_TYPE_SET_FLOAT},
      {LOOM_SCALAR_TYPE_I8,
       LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_BF16 |
           LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_I16,
       LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_I32, LOOM_SCALAR_TYPE_SET_F64},
      {LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_SET_NONE},
  };
  for (const auto& test_case : cases) {
    for (auto kind : {LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                      LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED}) {
      EXPECT_EQ(loom_value_facts_integer_exact_float_types(
                    test_case.source_type, kind, loom_value_facts_unknown()),
                test_case.exact_types);
    }
  }

  // This integer is above a BF16 midpoint but rounds to the midpoint in F32.
  // The rounded F32 value is exactly representable in F32; the integer is not.
  const auto midpoint = loom_value_facts_exact_i64(16842753);
  EXPECT_EQ(
      loom_value_facts_integer_exact_float_types(
          LOOM_SCALAR_TYPE_I32, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, midpoint),
      LOOM_SCALAR_TYPE_SET_F64);
  for (int64_t divisor : {1, 2}) {
    const auto formats = loom_value_facts_integer_exact_float_types(
        LOOM_SCALAR_TYPE_I32, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
        loom_value_facts_make(-33554432, 33554432, divisor));
    EXPECT_EQ(loom_scalar_type_set_contains(formats, LOOM_SCALAR_TYPE_F32),
              divisor == 2);
  }
}

TEST(FloatFacts, IntegerToFloatUsesRangeAndDivisibilityTogether) {
  constexpr loom_scalar_type_set_t kF16Bf16AndWider =
      LOOM_SCALAR_TYPE_SET_F16 | LOOM_SCALAR_TYPE_SET_BF16 |
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64;
  constexpr loom_scalar_type_set_t kF16AndWider = LOOM_SCALAR_TYPE_SET_F16 |
                                                  LOOM_SCALAR_TYPE_SET_F32 |
                                                  LOOM_SCALAR_TYPE_SET_F64;

  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_make(-128, 127, 1)),
      kF16Bf16AndWider);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_make(-2048, 2047, 1)),
      kF16AndWider);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                             loom_value_facts_make(0, 65535, 32)),
      kF16AndWider);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                             loom_value_facts_make(0, 65535, 256)),
      kF16Bf16AndWider);

  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                             loom_value_facts_make(0, 65535, 1)),
      LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64);
  ExpectExactFloatTypes(
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_exact_i64(INT64_MIN)),
      LOOM_SCALAR_TYPE_SET_BF16 | LOOM_SCALAR_TYPE_SET_F32 |
          LOOM_SCALAR_TYPE_SET_F64);
}

TEST(FloatFacts, IntegerToFloatExactTypesMatchExhaustiveByteDomains) {
  const loom_float_integer_conversion_kind_t kinds[] = {
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
      LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
  };
  for (loom_float_integer_conversion_kind_t kind : kinds) {
    for (int64_t divisor = 1; divisor <= 16; ++divisor) {
      SCOPED_TRACE(kind == LOOM_FLOAT_INTEGER_CONVERSION_SIGNED ? "signed"
                                                                : "unsigned");
      SCOPED_TRACE(divisor);
      loom_scalar_type_set_t expected = LOOM_SCALAR_TYPE_SET_FLOAT;
      for (int64_t raw_bits = 0; raw_bits <= UINT8_MAX; ++raw_bits) {
        const int64_t signed_value =
            raw_bits <= INT8_MAX ? raw_bits : raw_bits - 256;
        if (signed_value % divisor != 0) {
          continue;
        }
        const double converted = kind == LOOM_FLOAT_INTEGER_CONVERSION_SIGNED
                                     ? (double)signed_value
                                     : (double)raw_bits;
        expected &= loom_value_facts_exact_float_types(
            loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, converted));
      }

      const loom_value_facts_t source =
          loom_value_facts_make(INT8_MIN, INT8_MAX, divisor);
      EXPECT_EQ(loom_value_facts_integer_exact_float_types(LOOM_SCALAR_TYPE_I8,
                                                           kind, source),
                expected);
      const loom_value_facts_t result = EvaluateIntegerToFloat(
          LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32, kind, source);
      ExpectExactFloatTypes(result, expected);
    }
  }
}

TEST(FloatFacts, FloatIntervalsAloneDoNotProveDiscreteRepresentability) {
  const loom_value_facts_t bounded =
      loom_value_facts_make_float_range(LOOM_SCALAR_TYPE_F32, -128.0, 127.0);
  ExpectExactFloatTypes(bounded,
                        LOOM_SCALAR_TYPE_SET_F32 | LOOM_SCALAR_TYPE_SET_F64);

  loom_value_facts_t lhs = bounded;
  loom_value_facts_t rhs = bounded;
  loom_value_facts_set_exact_float_types(&lhs, LOOM_SCALAR_TYPE_SET_BF16 |
                                                   LOOM_SCALAR_TYPE_SET_F32 |
                                                   LOOM_SCALAR_TYPE_SET_F64);
  loom_value_facts_set_exact_float_types(&rhs, LOOM_SCALAR_TYPE_SET_BF16 |
                                                   LOOM_SCALAR_TYPE_SET_F32 |
                                                   LOOM_SCALAR_TYPE_SET_F64);
  loom_value_facts_t sum = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F32, &lhs, &rhs, AddF32,
                                     AddF64, &sum);
  ExpectExactFloatTypes(sum, LOOM_SCALAR_TYPE_SET_NONE);
}

TEST(FloatFacts, IntegerToFloatAvoidsWideIntegerDoubleRounding) {
  constexpr int64_t kAboveF32Midpoint =
      (INT64_C(1) << 62) + (INT64_C(1) << 38) + 1;
  const loom_value_facts_t result =
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                             loom_value_facts_exact_i64(kAboveF32Midpoint));
  ASSERT_TRUE(loom_value_facts_is_exact(result));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F32, result),
                   static_cast<double>(static_cast<float>(kAboveF32Midpoint)));
  EXPECT_NE(ExactFloatValue(LOOM_SCALAR_TYPE_F32, result),
            static_cast<double>(
                static_cast<float>(static_cast<double>(kAboveF32Midpoint))));
}

TEST(FloatFacts, IntegerToFloatRetainsUnsignedSubdomains) {
  const loom_value_facts_t negative = loom_value_facts_make(-4, -1, 1);
  ExpectFloatRange(
      LOOM_SCALAR_TYPE_F32,
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, negative),
      252.0, 255.0);

  const loom_value_facts_t crossing = loom_value_facts_make(-4, 3, 1);
  ExpectFloatRange(
      LOOM_SCALAR_TYPE_F32,
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, crossing),
      0.0, 255.0);

  const loom_value_facts_t positive = loom_value_facts_make(3, 9, 1);
  ExpectFloatRange(
      LOOM_SCALAR_TYPE_F32,
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
                             LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, positive),
      3.0, 9.0);

  const loom_value_facts_t exact = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F32,
      LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, loom_value_facts_exact_i64(-1));
  EXPECT_TRUE(loom_value_facts_is_exact(exact));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F32, exact), 255.0);

  const loom_value_facts_t signed_boolean = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I1, LOOM_SCALAR_TYPE_F32,
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, loom_value_facts_exact_i64(1));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F32, signed_boolean), -1.0);
}

TEST(FloatFacts, IntegerToFloatDropsOverflowingIntervals) {
  loom_value_facts_t source = loom_value_facts_unknown();
  loom_value_facts_mark_lane_varying(&source);
  const loom_value_facts_t result =
      EvaluateIntegerToFloat(LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F16,
                             LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, source);
  EXPECT_TRUE(loom_value_facts_is_float(result));
  EXPECT_TRUE(loom_value_facts_is_not_nan(result));
  EXPECT_TRUE(loom_value_facts_is_not_subnormal(result));
  EXPECT_FALSE(loom_value_facts_is_finite(result));
  EXPECT_TRUE(loom_value_facts_is_lane_varying(result));
  double lo = 0.0;
  double hi = 0.0;
  EXPECT_FALSE(
      loom_value_facts_as_float_range(LOOM_SCALAR_TYPE_F16, &result, &lo, &hi));

  const loom_value_facts_t saturated = EvaluateIntegerToFloat(
      LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F8E4M3,
      LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, loom_value_facts_unknown());
  ExpectFloatRange(LOOM_SCALAR_TYPE_F8E4M3, saturated, -448.0, 448.0);
}

static void ExpectTurnsPeriodic(loom_scalar_type_t scalar_type, double lhs,
                                double rhs) {
  EXPECT_EQ(DoubleBits(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, lhs)),
            DoubleBits(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, rhs)));
  EXPECT_EQ(DoubleBits(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, lhs)),
            DoubleBits(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, rhs)));
}

static uint64_t BitMask(int32_t bit_count) {
  return bit_count == 64 ? UINT64_MAX
                         : (UINT64_C(1) << bit_count) - UINT64_C(1);
}

static double NextSourceValue(loom_scalar_type_t source_type, double value,
                              double direction) {
  if (source_type == LOOM_SCALAR_TYPE_F32) {
    return static_cast<double>(std::nextafter(static_cast<float>(value),
                                              static_cast<float>(direction)));
  }
  return std::nextafter(value, direction);
}

static void ExpectFloatToInteger(loom_scalar_type_t source_type,
                                 loom_scalar_type_t result_type,
                                 loom_float_integer_conversion_kind_t kind,
                                 double source_value, uint64_t expected_bits) {
  const loom_value_facts_t source =
      loom_value_facts_exact_float(source_type, source_value);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_to_integer(source_type, result_type, kind,
                                         &source, &result);

  const int32_t result_bit_count = loom_scalar_type_bitwidth(result_type);
  uint64_t actual_bits = 0;
  ASSERT_TRUE(loom_value_facts_as_exact_raw_bits(result, result_bit_count,
                                                 &actual_bits));
  EXPECT_EQ(expected_bits & BitMask(result_bit_count), actual_bits);
}

static void ExpectInvalidFloatToInteger(
    loom_scalar_type_t source_type, loom_scalar_type_t result_type,
    loom_float_integer_conversion_kind_t kind, double source_value) {
  const loom_value_facts_t source =
      loom_value_facts_exact_float(source_type, source_value);
  loom_value_facts_t result = loom_value_facts_exact_i64(0);
  loom_value_facts_eval_float_to_integer(source_type, result_type, kind,
                                         &source, &result);
  EXPECT_TRUE(loom_value_facts_is_unknown(result));
}

TEST(FloatFacts, RoundsEveryF32Instruction) {
  loom_value_facts_t large =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 16777216.0);
  loom_value_facts_t one =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 1.0);
  loom_value_facts_t sum = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F32, &large, &one, AddF32,
                                     AddF64, &sum);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F32, &sum, &large, SubF32,
                                     SubF64, &result);

  EXPECT_FLOAT_EQ(
      static_cast<float>(ExactFloatValue(LOOM_SCALAR_TYPE_F32, result)), 0.0f);
}

TEST(FloatFacts, PreservesF64InstructionPrecision) {
  loom_value_facts_t large =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, 16777216.0);
  loom_value_facts_t one =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, 1.0);
  loom_value_facts_t sum = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F64, &large, &one, AddF32,
                                     AddF64, &sum);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F64, &sum, &large, SubF32,
                                     SubF64, &result);

  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F64, result), 1.0);
}

TEST(FloatFacts, TurnsPreserveCardinalsAtEveryDeclaredWidth) {
  constexpr loom_scalar_type_t kScalarTypes[] = {
      LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
      LOOM_SCALAR_TYPE_BF16,   LOOM_SCALAR_TYPE_F32,    LOOM_SCALAR_TYPE_F64,
  };
  for (const loom_scalar_type_t scalar_type : kScalarTypes) {
    SCOPED_TRACE(loom_scalar_type_name(scalar_type));

    const double sin_positive_zero =
        EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, 0.0);
    EXPECT_EQ(sin_positive_zero, 0.0);
    EXPECT_FALSE(std::signbit(sin_positive_zero));
    const double sin_negative_zero =
        EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, -0.0);
    EXPECT_EQ(sin_negative_zero, 0.0);
    EXPECT_TRUE(std::signbit(sin_negative_zero));
    EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, 0.0), 1.0);
    EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, -0.0), 1.0);

    EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, 0.25), 1.0);
    EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, -0.25), -1.0);
    const double cos_positive_quarter =
        EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, 0.25);
    EXPECT_EQ(cos_positive_quarter, 0.0);
    EXPECT_FALSE(std::signbit(cos_positive_quarter));
    const double cos_negative_quarter =
        EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, -0.25);
    EXPECT_EQ(cos_negative_quarter, 0.0);
    EXPECT_FALSE(std::signbit(cos_negative_quarter));

    const double sin_positive_half =
        EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, 0.5);
    EXPECT_EQ(sin_positive_half, 0.0);
    EXPECT_FALSE(std::signbit(sin_positive_half));
    const double sin_negative_half =
        EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, -0.5);
    EXPECT_EQ(sin_negative_half, 0.0);
    EXPECT_TRUE(std::signbit(sin_negative_half));
    EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, 0.5), -1.0);
    EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, -0.5), -1.0);
  }
}

TEST(FloatFacts, TurnsPreserveLargeInputPeriodicity) {
  ExpectTurnsPeriodic(LOOM_SCALAR_TYPE_F32, 0.125, 1048576.125);
  ExpectTurnsPeriodic(LOOM_SCALAR_TYPE_F32, -0.125, -1048576.125);
  ExpectTurnsPeriodic(LOOM_SCALAR_TYPE_F64, 0.125, 562949953421312.125);
  ExpectTurnsPeriodic(LOOM_SCALAR_TYPE_F64, -0.125, -562949953421312.125);

  EXPECT_EQ(
      EvaluateTurns(LOOM_SCALAR_TYPE_F32, LOOM_FLOAT_TURNS_SIN, 2097151.75),
      -1.0);
  EXPECT_EQ(
      EvaluateTurns(LOOM_SCALAR_TYPE_F32, LOOM_FLOAT_TURNS_COS, 2097151.75),
      0.0);
  EXPECT_EQ(EvaluateTurns(LOOM_SCALAR_TYPE_F64, LOOM_FLOAT_TURNS_SIN,
                          1125899906842623.75),
            -1.0);
  EXPECT_EQ(EvaluateTurns(LOOM_SCALAR_TYPE_F64, LOOM_FLOAT_TURNS_COS,
                          1125899906842623.75),
            0.0);

  constexpr loom_scalar_type_t kScalarTypes[] = {
      LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_F64,
  };
  constexpr double kLargeIntegers[] = {
      16777216.0,
      9007199254740992.0,
  };
  const double kMaxFinite[] = {
      std::numeric_limits<float>::max(),
      std::numeric_limits<double>::max(),
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kScalarTypes); ++i) {
    const loom_scalar_type_t scalar_type = kScalarTypes[i];
    SCOPED_TRACE(loom_scalar_type_name(scalar_type));
    const double magnitudes[] = {kLargeIntegers[i], kMaxFinite[i]};
    for (const double magnitude : magnitudes) {
      const double positive_sin =
          EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, magnitude);
      EXPECT_EQ(positive_sin, 0.0);
      EXPECT_FALSE(std::signbit(positive_sin));
      const double negative_sin =
          EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_SIN, -magnitude);
      EXPECT_EQ(negative_sin, 0.0);
      EXPECT_TRUE(std::signbit(negative_sin));
      EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, magnitude),
                1.0);
      EXPECT_EQ(EvaluateTurns(scalar_type, LOOM_FLOAT_TURNS_COS, -magnitude),
                1.0);
    }
  }
}

TEST(FloatFacts, TurnsProduceArithmeticNanForNonFiniteInputs) {
  constexpr loom_scalar_type_t kScalarTypes[] = {
      LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_F64,
  };
  constexpr uint64_t kSignalingNanBits[] = {
      UINT64_C(0x7F800001),
      UINT64_C(0x7FF0000000000001),
  };
  constexpr loom_scalar_type_t kIntegerTypes[] = {
      LOOM_SCALAR_TYPE_I32,
      LOOM_SCALAR_TYPE_I64,
  };
  constexpr loom_float_turns_kind_t kKinds[] = {
      LOOM_FLOAT_TURNS_SIN,
      LOOM_FLOAT_TURNS_COS,
      LOOM_FLOAT_HALF_TURNS_SIN,
      LOOM_FLOAT_HALF_TURNS_COS,
  };
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(kScalarTypes); ++i) {
    const loom_scalar_type_t scalar_type = kScalarTypes[i];
    loom_value_facts_t signaling_nan_bits =
        loom_value_facts_exact_i64(static_cast<int64_t>(kSignalingNanBits[i]));
    loom_value_facts_t signaling_nan = loom_value_facts_unknown();
    loom_value_facts_eval_scalar_bitcast(kIntegerTypes[i], scalar_type,
                                         &signaling_nan_bits, &signaling_nan);
    ASSERT_TRUE(loom_value_facts_is_nan(signaling_nan));
    ASSERT_FALSE(loom_value_facts_is_exact(signaling_nan));

    const loom_value_facts_t inputs[] = {
        loom_value_facts_exact_float(scalar_type,
                                     std::numeric_limits<double>::quiet_NaN()),
        signaling_nan,
        loom_value_facts_exact_float(scalar_type, INFINITY),
        loom_value_facts_exact_float(scalar_type, -INFINITY),
    };
    for (const loom_float_turns_kind_t kind : kKinds) {
      for (const loom_value_facts_t input : inputs) {
        const loom_value_facts_t result =
            EvaluateTurnsFacts(scalar_type, kind, input);
        EXPECT_TRUE(loom_value_facts_is_nan(result));
        EXPECT_TRUE(loom_value_facts_is_not_inf(result));
      }
    }
  }
}

TEST(FloatFacts, FloatToIntegerUsesEveryDeclaredWidth) {
  constexpr loom_scalar_type_t kSourceTypes[] = {
      LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_F64,
  };
  constexpr loom_scalar_type_t kResultTypes[] = {
      LOOM_SCALAR_TYPE_I8,
      LOOM_SCALAR_TYPE_I16,
      LOOM_SCALAR_TYPE_I32,
      LOOM_SCALAR_TYPE_I64,
  };
  for (const loom_scalar_type_t source_type : kSourceTypes) {
    for (const loom_scalar_type_t result_type : kResultTypes) {
      SCOPED_TRACE(loom_scalar_type_name(source_type));
      SCOPED_TRACE(loom_scalar_type_name(result_type));
      ExpectFloatToInteger(source_type, result_type,
                           LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -42.75,
                           static_cast<uint64_t>(-INT64_C(42)));
      ExpectFloatToInteger(source_type, result_type,
                           LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 200.75,
                           UINT64_C(200));
    }
  }
}

TEST(FloatFacts, FloatToIntegerChecksTheTruncatedValue) {
  ExpectFloatToInteger(LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_I8,
                       LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -128.75,
                       UINT64_C(0x80));
  ExpectFloatToInteger(LOOM_SCALAR_TYPE_F64, LOOM_SCALAR_TYPE_I16,
                       LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -32768.75,
                       UINT64_C(0x8000));
  ExpectFloatToInteger(LOOM_SCALAR_TYPE_F64, LOOM_SCALAR_TYPE_I32,
                       LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -2147483648.75,
                       UINT64_C(0x80000000));
  ExpectFloatToInteger(LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_I8,
                       LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, -0.75,
                       UINT64_C(0));
  ExpectFloatToInteger(LOOM_SCALAR_TYPE_F64, LOOM_SCALAR_TYPE_I64,
                       LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, -0.75,
                       UINT64_C(0));
}

TEST(FloatFacts, FloatToUnsignedIntegerCanonicalizesBooleanBits) {
  ExpectFloatToInteger(LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_I1,
                       LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 1.75,
                       UINT64_C(1));
}

TEST(FloatFacts, FloatToIntegerCoversDestinationBoundaries) {
  constexpr loom_scalar_type_t kSourceTypes[] = {
      LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_F64,
  };
  constexpr loom_scalar_type_t kResultTypes[] = {
      LOOM_SCALAR_TYPE_I8,
      LOOM_SCALAR_TYPE_I16,
      LOOM_SCALAR_TYPE_I32,
      LOOM_SCALAR_TYPE_I64,
  };
  for (const loom_scalar_type_t source_type : kSourceTypes) {
    for (const loom_scalar_type_t result_type : kResultTypes) {
      SCOPED_TRACE(loom_scalar_type_name(source_type));
      SCOPED_TRACE(loom_scalar_type_name(result_type));
      const int32_t result_bit_count = loom_scalar_type_bitwidth(result_type);
      const double signed_extent = std::ldexp(1.0, result_bit_count - 1);
      const double unsigned_extent = std::ldexp(1.0, result_bit_count);
      const double highest_signed_source =
          NextSourceValue(source_type, signed_extent, 0.0);
      const double highest_unsigned_source =
          NextSourceValue(source_type, unsigned_extent, 0.0);

      ExpectFloatToInteger(source_type, result_type,
                           LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, -signed_extent,
                           UINT64_C(1) << (result_bit_count - 1));
      ExpectFloatToInteger(
          source_type, result_type, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
          highest_signed_source, static_cast<uint64_t>(highest_signed_source));
      ExpectInvalidFloatToInteger(
          source_type, result_type, LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
          NextSourceValue(source_type, -signed_extent - 1.0, -INFINITY));
      ExpectInvalidFloatToInteger(source_type, result_type,
                                  LOOM_FLOAT_INTEGER_CONVERSION_SIGNED,
                                  signed_extent);

      ExpectFloatToInteger(source_type, result_type,
                           LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                           highest_unsigned_source,
                           static_cast<uint64_t>(highest_unsigned_source));
      ExpectInvalidFloatToInteger(source_type, result_type,
                                  LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, -1.0);
      ExpectInvalidFloatToInteger(source_type, result_type,
                                  LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED,
                                  unsigned_extent);
    }
  }
}

TEST(FloatFacts, FloatToUnsignedIntegerPreservesTheUpperI64Bit) {
  constexpr loom_scalar_type_t kSourceTypes[] = {
      LOOM_SCALAR_TYPE_F32,
      LOOM_SCALAR_TYPE_F64,
  };
  for (const loom_scalar_type_t source_type : kSourceTypes) {
    SCOPED_TRACE(loom_scalar_type_name(source_type));
    ExpectFloatToInteger(source_type, LOOM_SCALAR_TYPE_I64,
                         LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, 0x1p63,
                         UINT64_C(0x8000000000000000));
  }
}

TEST(FloatFacts, FloatToIntegerRejectsNonFiniteValues) {
  constexpr double kInvalidValues[] = {
      NAN,
      INFINITY,
      -INFINITY,
  };
  for (const double value : kInvalidValues) {
    ExpectInvalidFloatToInteger(LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_I32,
                                LOOM_FLOAT_INTEGER_CONVERSION_SIGNED, value);
    ExpectInvalidFloatToInteger(LOOM_SCALAR_TYPE_F64, LOOM_SCALAR_TYPE_I64,
                                LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, value);
  }
}
TEST(FloatFacts, F8E4M3SaturatesOverflow) {
  auto expect_saturated = [](double source_value, double expected_value,
                             uint64_t expected_bits) {
    loom_value_facts_t value =
        loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F8E4M3, source_value);
    EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_F8E4M3, value),
                     expected_value);

    loom_value_facts_t bits = loom_value_facts_unknown();
    loom_value_facts_eval_scalar_bitcast(LOOM_SCALAR_TYPE_F8E4M3,
                                         LOOM_SCALAR_TYPE_I8, &value, &bits);
    uint64_t actual_bits = 0;
    EXPECT_TRUE(loom_value_facts_as_exact_raw_bits(bits, 8, &actual_bits));
    EXPECT_EQ(expected_bits, actual_bits);
  };

  expect_saturated(449.0, 448.0, UINT64_C(0x7E));
  expect_saturated(-449.0, -448.0, UINT64_C(0xFE));
  expect_saturated(INFINITY, 448.0, UINT64_C(0x7E));
  expect_saturated(-INFINITY, -448.0, UINT64_C(0xFE));
}

static void ExpectFloatFma(loom_scalar_type_t scalar_type, double a, double b,
                           double c, double expected) {
  const loom_value_facts_t a_facts =
      loom_value_facts_exact_float(scalar_type, a);
  const loom_value_facts_t b_facts =
      loom_value_facts_exact_float(scalar_type, b);
  const loom_value_facts_t c_facts =
      loom_value_facts_exact_float(scalar_type, c);
  loom_value_facts_t result = loom_value_facts_unknown();
  loom_value_facts_eval_float_fma(scalar_type, &a_facts, &b_facts, &c_facts,
                                  &result);
  const double actual = ExactFloatValue(scalar_type, result);
  if (std::isnan(expected)) {
    EXPECT_TRUE(std::isnan(actual));
  } else {
    EXPECT_EQ(DoubleBits(actual), DoubleBits(expected));
  }
}

TEST(FloatFacts, FmaPreservesSpecialValuesAndDynamicOperands) {
  for (const auto scalar_type :
       {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
        LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64}) {
    SCOPED_TRACE(static_cast<int>(scalar_type));
    ExpectFloatFma(scalar_type, -0.0, 1.0, -0.0, -0.0);
    ExpectFloatFma(scalar_type, -0.0, 1.0, 0.0, 0.0);
    ExpectFloatFma(scalar_type, 2.0, 3.0, -6.0, 0.0);
    ExpectFloatFma(scalar_type, NAN, 1.0, 1.0, NAN);
    if (scalar_type != LOOM_SCALAR_TYPE_F8E4M3) {
      ExpectFloatFma(scalar_type, INFINITY, 1.0, -INFINITY, NAN);
      ExpectFloatFma(scalar_type, INFINITY, 0.0, 1.0, NAN);
      ExpectFloatFma(scalar_type, 1.0, 1.0, -INFINITY, -INFINITY);
    }
    for (int i = 0; i < 3; ++i) {
      const auto one = loom_value_facts_exact_float(scalar_type, 1.0);
      loom_value_facts_t operands[] = {one, one, one};
      operands[i] = loom_value_facts_unknown();
      loom_value_facts_t result = loom_value_facts_unknown();
      loom_value_facts_eval_float_fma(scalar_type, &operands[0], &operands[1],
                                      &operands[2], &result);
      EXPECT_TRUE(loom_value_facts_is_unknown(result));
    }
  }
  // Each narrow format retains its own final rounding after shared evaluation.
  ExpectFloatFma(LOOM_SCALAR_TYPE_F8E4M3, 1.125, 1.5, 0.0, 1.75);
  ExpectFloatFma(LOOM_SCALAR_TYPE_F8E5M2, 0x1p-16, 0.5, 0x1p-16, 0x1p-15);
  ExpectFloatFma(LOOM_SCALAR_TYPE_F16, 0x1.004p0, 1.5, -0x1p-24, 0x1.804p0);
  ExpectFloatFma(LOOM_SCALAR_TYPE_BF16, 0x1.02p0, 1.5, -0x1p-133, 0x1.82p0);
  // An F64 intermediate alone rounds this subnormal F32 result twice.
  ExpectFloatFma(LOOM_SCALAR_TYPE_F32, 0x20201p-92, 0x1fe01p-92, 0x1p-130,
                 0x1.00002p-130);
  // The binary64 path keeps true fused arithmetic instead of staging a product.
  ExpectFloatFma(LOOM_SCALAR_TYPE_F64, 0x1.0000002p0, 0x1.ffffffcp-1, -1.0,
                 -0x1p-54);
}

TEST(FloatFacts, NarrowConstantsRetainTheirSideOfRoundingMidpoints) {
  const struct {
    // Destination of the source literal conversion.
    loom_scalar_type_t type;
    // F64 source immediately beside a destination rounding midpoint.
    double source;
    // Independently calculated destination value.
    double expected;
  } cases[] = {
      {LOOM_SCALAR_TYPE_F8E4M3, 0x1.1000000000001p0, 1.125},
      {LOOM_SCALAR_TYPE_F8E4M3, 0x1.2ffffffffffffp0, 1.125},
      {LOOM_SCALAR_TYPE_F8E5M2, 0x1.2000000000001p0, 1.25},
      {LOOM_SCALAR_TYPE_F8E5M2, 0x1.5ffffffffffffp0, 1.25},
      {LOOM_SCALAR_TYPE_F16, 0x1.0020000000001p0, 0x1.004p0},
      {LOOM_SCALAR_TYPE_BF16, 0x1.0100000000001p0, 0x1.02p0},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(loom_scalar_type_name(test.type));
    for (double sign : {1.0, -1.0}) {
      EXPECT_EQ(ExactFloatValue(test.type, loom_value_facts_exact_float(
                                               test.type, sign * test.source)),
                sign * test.expected);
    }
  }
}

TEST(FloatFacts, DistinguishesFusedAndStagedF32Arithmetic) {
  loom_value_facts_t a =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 4097.0);
  loom_value_facts_t b =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 4097.0);
  loom_value_facts_t c =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -16785408.0);

  loom_value_facts_t fused = loom_value_facts_unknown();
  loom_value_facts_eval_float_fma(LOOM_SCALAR_TYPE_F32, &a, &b, &c, &fused);

  loom_value_facts_t product = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F32, &a, &b, MulF32,
                                     MulF64, &product);
  loom_value_facts_t staged = loom_value_facts_unknown();
  loom_value_facts_eval_float_binary(LOOM_SCALAR_TYPE_F32, &product, &c, AddF32,
                                     AddF64, &staged);

  EXPECT_FLOAT_EQ(
      static_cast<float>(ExactFloatValue(LOOM_SCALAR_TYPE_F32, fused)), 1.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(ExactFloatValue(LOOM_SCALAR_TYPE_F32, staged)), 0.0f);
}

TEST(FloatFacts, MagnitudeAndIntegerConversionRetainTheSignOfZero) {
  const auto unknown = loom_value_facts_unknown();
  loom_value_facts_t magnitude;
  loom_value_facts_eval_float_abs(LOOM_SCALAR_TYPE_F32, &unknown, &magnitude);
  EXPECT_TRUE(loom_value_facts_float_sign_clear(magnitude));
  loom_value_facts_t unsigned_conversion;
  loom_value_facts_eval_integer_to_float(
      LOOM_SCALAR_TYPE_I32, LOOM_SCALAR_TYPE_F32,
      LOOM_FLOAT_INTEGER_CONVERSION_UNSIGNED, &unknown, &unsigned_conversion);
  loom_value_facts_t merged;
  loom_value_facts_meet(&magnitude, &unsigned_conversion, &merged);
  EXPECT_TRUE(loom_value_facts_float_sign_clear(merged));
  EXPECT_EQ(nullptr, loom_value_facts_topology_domain(merged));
  const auto negative_zero =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -0.0);
  loom_value_facts_meet(&merged, &negative_zero, &merged);
  EXPECT_FALSE(loom_value_facts_float_sign_clear(merged));
  loom_value_facts_t negated;
  loom_value_facts_eval_float_negate(LOOM_SCALAR_TYPE_F32, &magnitude,
                                     &negated);
  EXPECT_FALSE(loom_value_facts_float_sign_clear(negated));
}

TEST(FloatFacts, SignOperationsBoundEveryResult) {
  const struct {
    // Inclusive lower input endpoint.
    double lo;
    // Inclusive upper input endpoint.
    double hi;
    // Smallest absolute value in the interval.
    double magnitude_lo;
    // Largest absolute value in the interval.
    double magnitude_hi;
  } cases[] = {
      {2.0, 7.0, 2.0, 7.0},  {-7.0, -2.0, 2.0, 7.0}, {-7.0, 2.0, 0.0, 7.0},
      {-2.0, 7.0, 0.0, 7.0}, {-0.0, 0.0, 0.0, 0.0},
  };
  for (loom_scalar_type_t type = LOOM_SCALAR_TYPE_F8E4M3;
       type <= LOOM_SCALAR_TYPE_F64; ++type) {
    const auto positive = loom_value_facts_make_float_range(type, 1.0, 2.0);
    const auto negative = loom_value_facts_make_float_range(type, -2.0, -1.0);
    const auto either = loom_value_facts_make_float_range(type, -1.0, 1.0);
    for (const auto& test_case : cases) {
      const auto input =
          loom_value_facts_make_float_range(type, test_case.lo, test_case.hi);
      loom_value_facts_t result;
      loom_value_facts_eval_float_negate(type, &input, &result);
      ExpectFloatRange(type, result, -test_case.hi, -test_case.lo);
      loom_value_facts_eval_float_abs(type, &input, &result);
      ExpectFloatRange(type, result, test_case.magnitude_lo,
                       test_case.magnitude_hi);
      loom_value_facts_eval_float_copysign(type, &input, &positive, &result);
      ExpectFloatRange(type, result, test_case.magnitude_lo,
                       test_case.magnitude_hi);
      loom_value_facts_eval_float_copysign(type, &input, &negative, &result);
      ExpectFloatRange(type, result, -test_case.magnitude_hi,
                       -test_case.magnitude_lo);
      loom_value_facts_eval_float_copysign(type, &input, &either, &result);
      ExpectFloatRange(type, result, -test_case.magnitude_hi,
                       test_case.magnitude_hi);
      EXPECT_FALSE(loom_value_facts_is_exact(result));
    }
  }
}

TEST(FloatFacts, CopySignDistinguishesSignedZeroAndUnobservedNanSigns) {
  constexpr auto type = LOOM_SCALAR_TYPE_F64;
  const auto negative_zero = loom_value_facts_exact_float(type, -0.0);
  const auto magnitude = loom_value_facts_make_float_range(type, 1.0, 2.0);
  loom_value_facts_t result;
  loom_value_facts_eval_float_copysign(type, &magnitude, &negative_zero,
                                       &result);
  ExpectFloatRange(type, result, -2.0, -1.0);

  // NaN facts carry no sign, even when the canonical NaN is materializable.
  const auto nan = loom_value_facts_exact_float(
      type, std::numeric_limits<double>::quiet_NaN());
  loom_value_facts_eval_float_copysign(type, &magnitude, &nan, &result);
  ExpectFloatRange(type, result, -2.0, 2.0);
  loom_value_facts_t positive_nan;
  loom_value_facts_eval_float_abs(type, &nan, &positive_nan);
  EXPECT_FALSE(loom_value_facts_is_exact(positive_nan));
  loom_value_facts_eval_float_copysign(type, &magnitude, &positive_nan,
                                       &result);
  ExpectFloatRange(type, result, 1.0, 2.0);

  const auto inf = loom_value_facts_exact_float(
      type, std::numeric_limits<double>::infinity());
  loom_value_facts_eval_float_copysign(type, &inf, &nan, &result);
  EXPECT_TRUE(loom_value_facts_is_inf(result));
  EXPECT_FALSE(loom_value_facts_is_exact(result));
  loom_value_facts_eval_float_copysign(type, &inf, &negative_zero, &result);
  EXPECT_EQ(ExactFloatValue(type, result),
            -std::numeric_limits<double>::infinity());
}

TEST(FloatFacts, MinimumAndMaximumSelectSignedZero) {
  loom_value_facts_t positive_zero =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 0.0);
  loom_value_facts_t negative_zero =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, -0.0);
  loom_value_facts_t minimum = loom_value_facts_unknown();
  loom_value_facts_t maximum = loom_value_facts_unknown();
  loom_value_facts_eval_float_minmax(LOOM_SCALAR_TYPE_F32,
                                     LOOM_FLOAT_MINMAX_MINIMUM, &positive_zero,
                                     &negative_zero, &minimum);
  loom_value_facts_eval_float_minmax(LOOM_SCALAR_TYPE_F32,
                                     LOOM_FLOAT_MINMAX_MAXIMUM, &positive_zero,
                                     &negative_zero, &maximum);

  EXPECT_TRUE(std::signbit(ExactFloatValue(LOOM_SCALAR_TYPE_F32, minimum)));
  EXPECT_FALSE(std::signbit(ExactFloatValue(LOOM_SCALAR_TYPE_F32, maximum)));
}

TEST(FloatFacts, RawNanBitcastRemainsNonMaterializable) {
  loom_value_facts_t signaling_nan_bits =
      loom_value_facts_exact_i64(UINT32_C(0x7F800001));
  loom_value_facts_t signaling_nan = loom_value_facts_unknown();
  loom_value_facts_eval_scalar_bitcast(LOOM_SCALAR_TYPE_I32,
                                       LOOM_SCALAR_TYPE_F32,
                                       &signaling_nan_bits, &signaling_nan);

  EXPECT_TRUE(loom_value_facts_is_nan(signaling_nan));
  EXPECT_FALSE(loom_value_facts_is_exact(signaling_nan));

  loom_value_facts_t negated = loom_value_facts_unknown();
  loom_value_facts_eval_float_negate(LOOM_SCALAR_TYPE_F32, &signaling_nan,
                                     &negated);
  EXPECT_TRUE(loom_value_facts_is_nan(negated));
  EXPECT_FALSE(loom_value_facts_is_exact(negated));

  loom_value_facts_t roundtrip_bits = loom_value_facts_unknown();
  loom_value_facts_eval_scalar_bitcast(
      LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_I32, &negated, &roundtrip_bits);
  EXPECT_TRUE(loom_value_facts_is_unknown(roundtrip_bits));
}

TEST(FloatFacts, ConstructsExactFactsFromDeclaredWidthBits) {
  loom_value_facts_t bf16_value = loom_value_facts_unknown();
  ASSERT_TRUE(loom_value_facts_from_float_bits(
      LOOM_SCALAR_TYPE_BF16, UINT64_C(0xFFFF000000003F80), &bf16_value));
  EXPECT_DOUBLE_EQ(ExactFloatValue(LOOM_SCALAR_TYPE_BF16, bf16_value), 1.0);

  loom_value_facts_t negative_zero = loom_value_facts_unknown();
  ASSERT_TRUE(loom_value_facts_from_float_bits(
      LOOM_SCALAR_TYPE_F32, UINT64_C(0xFFFFFFFF80000000), &negative_zero));
  const double negative_zero_value =
      ExactFloatValue(LOOM_SCALAR_TYPE_F32, negative_zero);
  EXPECT_EQ(negative_zero_value, 0.0);
  EXPECT_TRUE(std::signbit(negative_zero_value));
}

TEST(FloatFacts, BitcastOrdersFiniteEncodingIntervalsBySign) {
  struct Format {
    loom_scalar_type_t integer;
    loom_scalar_type_t floating;
    int64_t one;
    int64_t two;
    int64_t negative_zero;
  };
  constexpr Format formats[] = {
      {LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F8E4M3, 0x38, 0x40, INT8_MIN},
      {LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F8E5M2, 0x3C, 0x40, INT8_MIN},
      {LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_BF16, 0x3F80, 0x4000, INT16_MIN},
      {LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_F16, 0x3C00, 0x4000, INT16_MIN},
      {LOOM_SCALAR_TYPE_I32, LOOM_SCALAR_TYPE_F32, 0x3F800000, 0x40000000,
       INT32_MIN},
      {LOOM_SCALAR_TYPE_I64, LOOM_SCALAR_TYPE_F64, INT64_C(0x3FF0000000000000),
       INT64_C(0x4000000000000000), INT64_MIN},
  };
  for (const Format& format : formats) {
    SCOPED_TRACE(loom_scalar_type_name(format.floating));
    auto bitcast = [&](int64_t lo, int64_t hi) {
      auto input = loom_value_facts_make(lo, hi, 1);
      loom_value_facts_mark_cluster_uniform(&input);
      loom_value_facts_t result;
      loom_value_facts_eval_scalar_bitcast(format.integer, format.floating,
                                           &input, &result);
      return result;
    };
    auto positive = bitcast(format.one, format.two);
    ExpectFloatRange(format.floating, positive, 1.0, 2.0);
    EXPECT_TRUE(loom_value_facts_is_cluster_uniform(positive));
    ExpectFloatRange(format.floating,
                     bitcast(format.negative_zero + format.one,
                             format.negative_zero + format.two),
                     -2.0, -1.0);
    auto near_zero = bitcast(0, format.one);
    ExpectFloatRange(format.floating, near_zero, 0.0, 1.0);
    EXPECT_FALSE(loom_value_facts_is_not_subnormal(near_zero));
    EXPECT_TRUE(loom_value_facts_is_unknown(bitcast(-1, format.one)));
    // The largest sign-clear encoding is NaN in every supported float.
    EXPECT_TRUE(loom_value_facts_is_unknown(
        bitcast(format.one, -(format.negative_zero + 1))));
  }
  auto beyond_width = loom_value_facts_make(0x138, 0x140, 1);
  loom_value_facts_t result;
  loom_value_facts_eval_scalar_bitcast(
      LOOM_SCALAR_TYPE_I8, LOOM_SCALAR_TYPE_F8E4M3, &beyond_width, &result);
  EXPECT_TRUE(loom_value_facts_is_unknown(result));
}

TEST(FloatFacts, ConstructsKnownNanFactsFromRawPayloads) {
  loom_value_facts_t signaling_nan = loom_value_facts_unknown();
  ASSERT_TRUE(loom_value_facts_from_float_bits(
      LOOM_SCALAR_TYPE_F32, UINT32_C(0x7F800001), &signaling_nan));
  EXPECT_TRUE(loom_value_facts_is_nan(signaling_nan));
  EXPECT_FALSE(loom_value_facts_is_exact(signaling_nan));

  loom_value_facts_t unsupported = loom_value_facts_exact_i64(7);
  EXPECT_FALSE(loom_value_facts_from_float_bits(
      LOOM_SCALAR_TYPE_I32, UINT32_C(0x3F800000), &unsupported));
  EXPECT_TRUE(loom_value_facts_is_exact(unsupported));
}

TEST(FloatFacts, BitcastPreservesBF16SubnormalUnderFlushToZero) {
  loom_value_facts_t source_bits = loom_value_facts_exact_i64(1);
  loom_value_facts_t value = loom_value_facts_unknown();

  const iree_fpu_state_t fpu_state =
      iree_fpu_state_push(IREE_FPU_STATE_FLAG_FLUSH_DENORMALS_TO_ZERO);
  loom_value_facts_eval_scalar_bitcast(
      LOOM_SCALAR_TYPE_I16, LOOM_SCALAR_TYPE_BF16, &source_bits, &value);
  double exact_value = 0.0;
  const bool is_exact = loom_value_facts_as_exact_float(LOOM_SCALAR_TYPE_BF16,
                                                        value, &exact_value);
  uint64_t exact_bits = 0;
  std::memcpy(&exact_bits, &exact_value, sizeof(exact_bits));
  iree_fpu_state_pop(fpu_state);

  EXPECT_TRUE(is_exact);
  EXPECT_EQ(UINT64_C(0x37A0000000000000), exact_bits);
}

TEST(FloatFacts, Binary64SubnormalIntervalUnderFlushToZero) {
  const auto bits = loom_value_facts_make(1, 3, 1);
  loom_value_facts_t range;
  const auto state =
      iree_fpu_state_push(IREE_FPU_STATE_FLAG_FLUSH_DENORMALS_TO_ZERO);
  loom_value_facts_eval_scalar_bitcast(LOOM_SCALAR_TYPE_I64,
                                       LOOM_SCALAR_TYPE_F64, &bits, &range);
  uint64_t encoding = 1;
  double smallest;
  std::memcpy(&smallest, &encoding, sizeof(smallest));
  auto single = loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F64, smallest);
  iree_fpu_state_pop(state);
  EXPECT_FALSE(loom_value_facts_is_not_subnormal(single));
  EXPECT_FALSE(loom_value_facts_is_not_subnormal(range));
  double lo, hi;
  ASSERT_TRUE(
      loom_value_facts_as_float_range(LOOM_SCALAR_TYPE_F64, &range, &lo, &hi));
  EXPECT_EQ(DoubleBits(lo), 1u);
  EXPECT_EQ(DoubleBits(hi), 3u);
}

TEST(FloatFacts, MinnumSkipsOneNanAndCanonicalizesTwo) {
  loom_value_facts_t nan = loom_value_facts_known_nan();
  loom_value_facts_t number =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 3.0);
  loom_value_facts_t one_nan = loom_value_facts_unknown();
  loom_value_facts_eval_float_minmax(
      LOOM_SCALAR_TYPE_F32, LOOM_FLOAT_MINMAX_MINNUM, &nan, &number, &one_nan);
  EXPECT_FLOAT_EQ(
      static_cast<float>(ExactFloatValue(LOOM_SCALAR_TYPE_F32, one_nan)), 3.0f);

  loom_value_facts_t two_nans = loom_value_facts_unknown();
  loom_value_facts_eval_float_minmax(
      LOOM_SCALAR_TYPE_F32, LOOM_FLOAT_MINMAX_MINNUM, &nan, &nan, &two_nans);
  EXPECT_TRUE(loom_value_facts_is_nan(two_nans));
  EXPECT_TRUE(loom_value_facts_is_exact(two_nans));
}

TEST(FloatFacts, ExtremaSelectBothIntervalEndpoints) {
  for (auto type :
       {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
        LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64}) {
    auto lhs = loom_value_facts_make_float_range(type, -4.0, 2.0);
    auto rhs = loom_value_facts_make_float_range(type, -1.0, 3.0);
    auto unknown = loom_value_facts_unknown();
    loom_value_facts_mark_lane_varying(&lhs);
    for (auto kind : {LOOM_FLOAT_MINMAX_MINIMUM, LOOM_FLOAT_MINMAX_MAXIMUM,
                      LOOM_FLOAT_MINMAX_MINNUM, LOOM_FLOAT_MINMAX_MAXNUM}) {
      const bool minimum =
          kind == LOOM_FLOAT_MINMAX_MINIMUM || kind == LOOM_FLOAT_MINMAX_MINNUM;
      loom_value_facts_t result;
      loom_value_facts_eval_float_minmax(type, kind, &lhs, &rhs, &result);
      ExpectFloatRange(type, result, minimum ? -4.0 : -1.0,
                       minimum ? 2.0 : 3.0);
      EXPECT_TRUE(loom_value_facts_is_lane_varying(result));
      loom_value_facts_eval_float_minmax(type, kind, &unknown, &rhs, &result);
      EXPECT_EQ(
          loom_value_facts_is_not_nan(result),
          kind == LOOM_FLOAT_MINMAX_MINNUM || kind == LOOM_FLOAT_MINMAX_MAXNUM);
      EXPECT_EQ(loom_value_facts_is_finite(result),
                type == LOOM_SCALAR_TYPE_F8E4M3 &&
                    loom_value_facts_is_not_nan(result));
    }
  }
}

TEST(FloatFacts, ClampBoundsRespectNanPolicyAndZeroSigns) {
  const auto type = LOOM_SCALAR_TYPE_F32;
  const auto lower = loom_value_facts_make_float_range(type, -3.0, -2.0);
  const auto upper = loom_value_facts_make_float_range(type, 2.0, 3.0);
  const auto inside = loom_value_facts_make_float_range(type, -1.0, 1.0);
  const auto zero = loom_value_facts_exact_float(type, 0.0);
  auto unknown = loom_value_facts_unknown();
  auto numeric = unknown;
  loom_value_facts_assume_float_class(&numeric, true, false);
  for (auto kind : {LOOM_FLOAT_CLAMP_ORDERED, LOOM_FLOAT_CLAMP_NUMBER,
                    LOOM_FLOAT_CLAMP_IEEE}) {
    loom_value_facts_t result;
    loom_value_facts_eval_float_clamp(type, kind, &unknown, &lower, &upper,
                                      &result);
    if (kind == LOOM_FLOAT_CLAMP_NUMBER) {
      ExpectFloatRange(type, result, -3.0, 3.0);
    } else {
      EXPECT_FALSE(loom_value_facts_is_not_nan(result));
      EXPECT_FALSE(loom_value_facts_is_finite(result));
    }
    loom_value_facts_eval_float_clamp(type, kind, &numeric, &lower, &upper,
                                      &result);
    ExpectFloatRange(type, result, -3.0, 3.0);
    loom_value_facts_eval_float_clamp(type, kind, &inside, &lower, &upper,
                                      &result);
    ExpectFloatRange(type, result, -1.0, 1.0);
    loom_value_facts_eval_float_clamp(type, kind, &numeric, &upper, &lower,
                                      &result);
    ExpectFloatRange(type, result, -3.0, -2.0);
  }
  // Strict comparisons preserve the input's sign when it compares equal to
  // either bound, even when both bounds are positive zero.
  loom_value_facts_t result;
  loom_value_facts_eval_float_clamp(type, LOOM_FLOAT_CLAMP_ORDERED, &numeric,
                                    &zero, &zero, &result);
  ExpectFloatRange(type, result, -0.0, 0.0);
  EXPECT_FALSE(loom_value_facts_is_exact(result));
}

TEST(FloatFacts, ClampModesHaveDistinctNanSemantics) {
  loom_value_facts_t value =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 2.0);
  loom_value_facts_t lower = loom_value_facts_known_nan();
  loom_value_facts_t upper =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 1.0);
  loom_value_facts_t ordered = loom_value_facts_unknown();
  loom_value_facts_t number = loom_value_facts_unknown();
  loom_value_facts_t ieee = loom_value_facts_unknown();
  loom_value_facts_eval_float_clamp(LOOM_SCALAR_TYPE_F32,
                                    LOOM_FLOAT_CLAMP_ORDERED, &value, &lower,
                                    &upper, &ordered);
  loom_value_facts_eval_float_clamp(LOOM_SCALAR_TYPE_F32,
                                    LOOM_FLOAT_CLAMP_NUMBER, &value, &lower,
                                    &upper, &number);
  loom_value_facts_eval_float_clamp(LOOM_SCALAR_TYPE_F32, LOOM_FLOAT_CLAMP_IEEE,
                                    &value, &lower, &upper, &ieee);

  EXPECT_FLOAT_EQ(
      static_cast<float>(ExactFloatValue(LOOM_SCALAR_TYPE_F32, ordered)), 1.0f);
  EXPECT_FLOAT_EQ(
      static_cast<float>(ExactFloatValue(LOOM_SCALAR_TYPE_F32, number)), 1.0f);
  EXPECT_TRUE(loom_value_facts_is_nan(ieee));
}

TEST(FloatFacts, MeetPreservesSharedFloatClassFacts) {
  loom_value_facts_t one =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 1.0);
  loom_value_facts_t two =
      loom_value_facts_exact_float(LOOM_SCALAR_TYPE_F32, 2.0);
  loom_value_facts_t finite = loom_value_facts_unknown();
  loom_value_facts_meet(&one, &two, &finite);

  EXPECT_TRUE(loom_value_facts_is_float(finite));
  EXPECT_FALSE(loom_value_facts_is_exact(finite));
  EXPECT_TRUE(loom_value_facts_is_finite(finite));
  EXPECT_TRUE(loom_value_facts_is_workgroup_uniform(finite));

  loom_value_facts_t raw_nan = loom_value_facts_known_nan();
  loom_value_facts_t exact_nan = loom_value_facts_exact_float(
      LOOM_SCALAR_TYPE_F32, std::numeric_limits<float>::quiet_NaN());
  loom_value_facts_t nan = loom_value_facts_unknown();
  loom_value_facts_meet(&raw_nan, &exact_nan, &nan);

  EXPECT_TRUE(loom_value_facts_is_float(nan));
  EXPECT_TRUE(loom_value_facts_is_nan(nan));
  EXPECT_FALSE(loom_value_facts_is_exact(nan));
}

}  // namespace
}  // namespace loom
