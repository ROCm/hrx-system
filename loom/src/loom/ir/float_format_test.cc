// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/ir/float_format.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <utility>

#include "iree/base/internal/fpu_state.h"
#include "iree/base/internal/math.h"
#include "iree/testing/gtest.h"

namespace loom {
namespace {

TEST(FloatFormat, PredicateLiteralsRespectTheSourceFormatWithHostFlushing) {
  const iree_fpu_state_t saved =
      iree_fpu_state_push(IREE_FPU_STATE_FLAG_FLUSH_DENORMALS_TO_ZERO |
                          IREE_FPU_STATE_FLAG_MASK_EXCEPTIONS);
  struct Format {
    // Source scalar format subject to a checked equality.
    loom_scalar_type_t type;
    // Smallest positive value in that format, including subnormals.
    double minimum;
  };
  uint64_t bits;
  for (const auto& [type, minimum] :
       {Format{LOOM_SCALAR_TYPE_F8E4M3, 0x1p-9},
        Format{LOOM_SCALAR_TYPE_F8E5M2, 0x1p-16},
        Format{LOOM_SCALAR_TYPE_F16, 0x1p-24},
        Format{LOOM_SCALAR_TYPE_BF16, 0x1p-133},
        Format{LOOM_SCALAR_TYPE_F32, 0x1p-149},
        Format{LOOM_SCALAR_TYPE_F64, 0x1p-1074}}) {
    SCOPED_TRACE(loom_scalar_type_name(type));
    for (double value : {minimum, -minimum, -0.0, 0.5}) {
      EXPECT_TRUE(loom_float_predicate_literal_bound(
          type, LOOM_PREDICATE_EQ, LOOM_PRED_ARG_F64,
          std::bit_cast<int64_t>(value), &bits));
    }
    EXPECT_EQ(loom_float_predicate_literal_bound(
                  type, LOOM_PREDICATE_EQ, LOOM_PRED_ARG_F64,
                  std::bit_cast<int64_t>(0.5) + 1, &bits),
              type == LOOM_SCALAR_TYPE_F64);
    EXPECT_EQ(loom_float_predicate_literal_bound(
                  type, LOOM_PREDICATE_EQ, LOOM_PRED_ARG_F64,
                  std::bit_cast<int64_t>(double{INFINITY}), &bits),
              type != LOOM_SCALAR_TYPE_F8E4M3);
    EXPECT_FALSE(loom_float_predicate_literal_bound(
        type, LOOM_PREDICATE_EQ, LOOM_PRED_ARG_F64,
        std::bit_cast<int64_t>(double{NAN}), &bits));
  }
  iree_fpu_state_pop(saved);
}

TEST(FloatFormat, StrictZeroBoundsKeepTheFirstSubnormalInEveryFormat) {
  for (auto type :
       {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2, LOOM_SCALAR_TYPE_F16,
        LOOM_SCALAR_TYPE_BF16, LOOM_SCALAR_TYPE_F32, LOOM_SCALAR_TYPE_F64}) {
    const uint64_t sign = UINT64_C(1) << (loom_scalar_type_bitwidth(type) - 1);
    for (const double zero : {-0.0, 0.0}) {
      for (const auto [relation, expected] :
           {std::pair{LOOM_PREDICATE_LT, sign | 1},
            std::pair{LOOM_PREDICATE_GT, UINT64_C(1)},
            std::pair{LOOM_PREDICATE_LE, UINT64_C(0)},
            std::pair{LOOM_PREDICATE_GE, sign}}) {
        uint64_t bound;
        ASSERT_TRUE(loom_float_predicate_literal_bound(
            type, relation, LOOM_PRED_ARG_F64, std::bit_cast<int64_t>(zero),
            &bound));
        EXPECT_EQ(bound, expected);
      }
    }
  }
}

TEST(FloatFormat, EveryFp8ValueAgainstRepresentableAndIntermediateBounds) {
  constexpr loom_predicate_kind_t relations[] = {
      LOOM_PREDICATE_LT, LOOM_PREDICATE_LE, LOOM_PREDICATE_GT,
      LOOM_PREDICATE_GE};
  for (auto type : {LOOM_SCALAR_TYPE_F8E4M3, LOOM_SCALAR_TYPE_F8E5M2}) {
    double values[256];
    for (unsigned i = 0; i < 256; ++i) {
      values[i] = type == LOOM_SCALAR_TYPE_F8E4M3 ? iree_math_f8e4m3fn_to_f64(i)
                                                  : iree_math_f8e5m2_to_f64(i);
    }
    auto check = [&](double literal) {
      for (auto relation : relations) {
        uint64_t boundary;
        const bool exists = loom_float_predicate_literal_bound(
            type, relation, LOOM_PRED_ARG_F64, std::bit_cast<int64_t>(literal),
            &boundary);
        const double bound = exists ? values[boundary] : NAN;
        for (double x : values) {
          const bool expected = relation == LOOM_PREDICATE_LT   ? x < literal
                                : relation == LOOM_PREDICATE_LE ? x <= literal
                                : relation == LOOM_PREDICATE_GT ? x > literal
                                                                : x >= literal;
          const bool below =
              relation == LOOM_PREDICATE_LT || relation == LOOM_PREDICATE_LE;
          ASSERT_EQ(expected, below ? x <= bound : x >= bound)
              << "type=" << loom_scalar_type_name(type) << " x=" << x
              << " literal=" << literal << " relation=" << unsigned(relation);
        }
      }
    };
    for (int i = 0; i < 256; ++i) {
      check(values[i]);
      check((values[i] + values[(i + 1) % 256]) * 0.5);
    }
    for (double literal :
         {double{-INFINITY}, -65536.0, 65536.0, double{INFINITY}}) {
      check(literal);
    }
  }
}

TEST(FloatFormat, ExactIntegerBetweenAdjacentDoubles) {
  constexpr int64_t base = INT64_C(1) << 53;
  for (int sign : {-1, 1}) {
    const int64_t literal = (base + 1) * sign;
    const double before = sign < 0 ? -double(base + 2) : double(base);
    const double after = sign < 0 ? -double(base) : double(base + 2);
    uint64_t bound;
    for (auto relation : {LOOM_PREDICATE_LT, LOOM_PREDICATE_LE,
                          LOOM_PREDICATE_GT, LOOM_PREDICATE_GE}) {
      ASSERT_TRUE(loom_float_predicate_literal_bound(
          LOOM_SCALAR_TYPE_F64, relation, LOOM_PRED_ARG_CONST, literal,
          &bound));
      EXPECT_EQ(std::bit_cast<double>(bound),
                (relation == LOOM_PREDICATE_LT || relation == LOOM_PREDICATE_LE)
                    ? before
                    : after);
    }
    EXPECT_FALSE(loom_float_predicate_literal_bound(
        LOOM_SCALAR_TYPE_F64, LOOM_PREDICATE_EQ, LOOM_PRED_ARG_CONST, literal,
        &bound));
  }
}

}  // namespace
}  // namespace loom
