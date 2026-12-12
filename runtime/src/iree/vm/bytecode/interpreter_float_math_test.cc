// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cstdint>

#include "iree/base/internal/fpu_state.h"
#include "iree/testing/gtest.h"
#include "iree/vm/bytecode/interpreter_float.h"

namespace iree::vm::bytecode::testing {
namespace {

uint64_t ExecuteUnaryF32(uint8_t selector, uint32_t source) {
  uint64_t values[] = {UINT64_C(0xDEADBEEF00000000) | source};
  iree_vm_bytecode_float_math_unary_f32_t record = {
      .destination_v8 = 0,
      .source_v8 = 0,
      .selector_u8 = selector,
  };
  iree_vm_bytecode_execute_float_math_unary_f32(&record, values);
  return values[0];
}

uint64_t ExecuteUnaryF64(uint8_t selector, uint64_t source) {
  uint64_t values[] = {source};
  iree_vm_bytecode_float_math_unary_f64_t record = {
      .destination_v8 = 0,
      .source_v8 = 0,
      .selector_u8 = selector,
  };
  iree_vm_bytecode_execute_float_math_unary_f64(&record, values);
  return values[0];
}

template <typename Record, typename Execute>
uint64_t ExecuteFma(Execute execute, uint64_t a, uint64_t b, uint64_t c) {
  uint64_t values[] = {a, b, c};
  Record record = {.destination_v8 = 0, .a_v8 = 0, .b_v8 = 1, .c_v8 = 2};
  execute(&record, values);
  return values[0];
}

class VMBytecodeInterpreterFloatMathTest : public ::testing::Test {
 protected:
  void SetUp() override {
    fpu_state_ = iree_fpu_state_push(IREE_FPU_STATE_FLAG_MASK_EXCEPTIONS |
                                     IREE_FPU_STATE_FLAG_ROUND_TO_NEAREST);
  }

  void TearDown() override { iree_fpu_state_pop(fpu_state_); }

  // Caller floating-point control state restored after each test.
  iree_fpu_state_t fpu_state_ = {};
};

TEST_F(VMBytecodeInterpreterFloatMathTest, EvaluatesExactF32Selectors) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_CEIL,
                            UINT32_C(0x3FA00000)),
            UINT32_C(0x40000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_FLOOR,
                            UINT32_C(0x3FE00000)),
            UINT32_C(0x3F800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ROUND_EVEN,
                            UINT32_C(0x40200000)),
            UINT32_C(0x40000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ROUND_AWAY,
                            UINT32_C(0x40200000)),
            UINT32_C(0x40400000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_TRUNC,
                            UINT32_C(0xBFE00000)),
            UINT32_C(0xBF800000));

  const uint8_t rounding_selectors[] = {
      IREE_VM_BYTECODE_FLOAT_MATH_F32_CEIL,
      IREE_VM_BYTECODE_FLOAT_MATH_F32_FLOOR,
      IREE_VM_BYTECODE_FLOAT_MATH_F32_ROUND_EVEN,
      IREE_VM_BYTECODE_FLOAT_MATH_F32_ROUND_AWAY,
      IREE_VM_BYTECODE_FLOAT_MATH_F32_TRUNC,
  };
  for (uint8_t selector : rounding_selectors) {
    EXPECT_EQ(ExecuteUnaryF32(selector, UINT32_C(0x00000000)),
              UINT32_C(0x00000000));
    EXPECT_EQ(ExecuteUnaryF32(selector, UINT32_C(0x80000000)),
              UINT32_C(0x80000000));
    EXPECT_EQ(ExecuteUnaryF32(selector, UINT32_C(0x7F800000)),
              UINT32_C(0x7F800000));
    EXPECT_EQ(ExecuteUnaryF32(selector, UINT32_C(0xFF800000)),
              UINT32_C(0xFF800000));
  }

  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SIGN,
                            UINT32_C(0x7F800001)),
            UINT32_C(0x00000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SIGN,
                            UINT32_C(0x80000000)),
            UINT32_C(0x00000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SIGN,
                            UINT32_C(0xFF800000)),
            UINT32_C(0xBF800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SIGN,
                            UINT32_C(0x7F800000)),
            UINT32_C(0x3F800000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, BinaryMathAliasingAndNarrowCells) {
  // Alias each operand and a distinct destination. Both inputs carry dirty
  // upper F32 bits; the result must clear them regardless of aliasing.
  for (uint8_t destination : {0, 1, 2}) {
    uint64_t narrow_values[] = {UINT64_C(0xDEADBEEFC0000000),
                                UINT64_C(0xBAADF00D40400000), UINT64_MAX};
    const iree_vm_bytecode_float_math_binary_f32_t narrow_record = {
        .destination_v8 = destination,
        .left_v8 = 0,
        .right_v8 = 1,
        .selector_u8 = IREE_VM_BYTECODE_FLOAT_MATH_BINARY_POW,
    };
    iree_vm_bytecode_execute_float_math_binary_f32(&narrow_record,
                                                   narrow_values);
    EXPECT_EQ(narrow_values[destination], UINT32_C(0xC1000000));

    uint64_t wide_values[] = {UINT64_C(0xC000000000000000),
                              UINT64_C(0xC090CC0000000000), UINT64_MAX};
    const iree_vm_bytecode_float_math_binary_f64_t wide_record = {
        .destination_v8 = destination,
        .left_v8 = 0,
        .right_v8 = 1,
        .selector_u8 = IREE_VM_BYTECODE_FLOAT_MATH_BINARY_POW,
    };
    iree_vm_bytecode_execute_float_math_binary_f64(&wide_record, wide_values);
    EXPECT_EQ(wide_values[destination], UINT64_C(0x8000000000000000));
  }
}

TEST_F(VMBytecodeInterpreterFloatMathTest, EvaluatesExactF64Selectors) {
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_CEIL,
                            UINT64_C(0x3FF4000000000000)),
            UINT64_C(0x4000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_FLOOR,
                            UINT64_C(0x3FFC000000000000)),
            UINT64_C(0x3FF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ROUND_EVEN,
                            UINT64_C(0x4004000000000000)),
            UINT64_C(0x4000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ROUND_AWAY,
                            UINT64_C(0x4004000000000000)),
            UINT64_C(0x4008000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_TRUNC,
                            UINT64_C(0xBFFC000000000000)),
            UINT64_C(0xBFF0000000000000));

  const uint8_t rounding_selectors[] = {
      IREE_VM_BYTECODE_FLOAT_MATH_F64_CEIL,
      IREE_VM_BYTECODE_FLOAT_MATH_F64_FLOOR,
      IREE_VM_BYTECODE_FLOAT_MATH_F64_ROUND_EVEN,
      IREE_VM_BYTECODE_FLOAT_MATH_F64_ROUND_AWAY,
      IREE_VM_BYTECODE_FLOAT_MATH_F64_TRUNC,
  };
  for (uint8_t selector : rounding_selectors) {
    EXPECT_EQ(ExecuteUnaryF64(selector, UINT64_C(0x0000000000000000)),
              UINT64_C(0x0000000000000000));
    EXPECT_EQ(ExecuteUnaryF64(selector, UINT64_C(0x8000000000000000)),
              UINT64_C(0x8000000000000000));
    EXPECT_EQ(ExecuteUnaryF64(selector, UINT64_C(0x7FF0000000000000)),
              UINT64_C(0x7FF0000000000000));
    EXPECT_EQ(ExecuteUnaryF64(selector, UINT64_C(0xFFF0000000000000)),
              UINT64_C(0xFFF0000000000000));
  }

  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SIGN,
                            UINT64_C(0x7FF0000000000001)),
            UINT64_C(0x0000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SIGN,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x0000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SIGN,
                            UINT64_C(0xFFF0000000000000)),
            UINT64_C(0xBFF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SIGN,
                            UINT64_C(0x7FF0000000000000)),
            UINT64_C(0x3FF0000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, SelectsFrozenF32Approximations) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_EXP2_APPROX,
                            UINT32_C(0x3F800B8B)),
            UINT32_C(0x40000801));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_LOG2_APPROX,
                            UINT32_C(0x70006067)),
            UINT32_C(0x42C2022B));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_RECIPROCAL_APPROX,
                            UINT32_C(0x40800000)),
            UINT32_C(0x3E800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_RSQRT_APPROX,
                            UINT32_C(0x70000002)),
            UINT32_C(0x273504F1));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SQRT_APPROX,
                            UINT32_C(0x6144BCA4)),
            UINT32_C(0x50606BB2));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SIN_TURNS_APPROX,
                            UINT32_C(0x3E800000)),
            UINT32_C(0x3F800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_COS_TURNS_APPROX,
                            UINT32_C(0x3E800000)),
            UINT32_C(0x00000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest,
       OrdinarySelectorsPreserveWidthAndProfile) {
  // In-place source/destination aliasing and dirty upper F32 cell bits are
  // exercised by ExecuteUnary. These results distinguish ordinary gradual
  // underflow from the machine leaves, and unfused exp from contraction.
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SQRT, 1),
            UINT32_C(0x1A3504F3));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_RSQRT,
                            UINT32_C(0x70000002)),
            UINT32_C(0x273504F1));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_EXP, 0),
            UINT32_C(0x3F800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_EXP2,
                            UINT32_C(0xC3150000)),
            1);
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SQRT, 1),
            UINT64_C(0x1E60000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_RSQRT,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0xFFF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_EXP,
                            UINT64_C(0xC0061C67E5BDA324)),
            UINT64_C(0x3FB023DE2ACC35CA));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_EXP2,
                            UINT64_C(0xC090C80000000000)),
            1);
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_CBRT, 1),
            UINT32_C(0x26A14518));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_CBRT,
                            UINT64_C(0x8000000000000001)),
            UINT64_C(0xA990000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest,
       LogarithmsPreserveRangeAndSmallInputs) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_LOG,
                            UINT32_C(0x3F000000)),
            UINT32_C(0xBF317218));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_LOG,
                            UINT64_C(0x3FE0000000000000)),
            UINT64_C(0xBFE62E42FEFA39EF));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_LOG2, 1),
            UINT32_C(0xC3150000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_LOG2, 1),
            UINT64_C(0xC090C80000000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_LOG10,
                            UINT32_C(0x42C80000)),
            UINT32_C(0x40000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_LOG10,
                            UINT64_C(0x4059000000000000)),
            UINT64_C(0x4000000000000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_LOG1P, 1), 1);
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_LOG1P, 1), 1);
}

TEST_F(VMBytecodeInterpreterFloatMathTest, Expm1PreservesSmallInputsAndLimits) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_EXPM1, 1), 1);
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_EXPM1, 1), 1);
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_EXPM1,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_EXPM1,
                            UINT64_C(0xFFF0000000000000)),
            UINT64_C(0xBFF0000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, HyperbolicSelectorDomains) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SINH,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_COSH,
                            UINT32_C(0x80000000)),
            UINT32_C(0x3F800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_TANH,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ASINH,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ACOSH,
                            UINT32_C(0x80000000)),
            UINT32_C(0x7FC00000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ATANH,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SINH,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_COSH,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x3FF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_TANH,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ASINH,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ACOSH,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x7FF8000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ATANH,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, InverseTrigonometrySelectors) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ASIN,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ACOS,
                            UINT32_C(0x80000000)),
            UINT32_C(0x3FC90FDB));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ATAN,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ASIN,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ACOS,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x3FF921FB54442D18));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ATAN,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, TrigonometrySelectors) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SIN,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_COS,
                            UINT32_C(0x80000000)),
            UINT32_C(0x3F800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_TAN,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SIN,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_COS,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x3FF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_TAN,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_SINPI, 1), 3u);
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_COSPI,
                            UINT32_C(0x4B000001)),
            UINT32_C(0xBF800000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SINPI, 1), 3u);
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_COSPI,
                            UINT64_C(0x4330000000000001)),
            UINT64_C(0xBFF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_SIN_TURNS,
                            UINT64_C(0xBFE0000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_COS_TURNS,
                            UINT64_C(0x3FE0000000000000)),
            UINT64_C(0xBFF0000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, ErrorFunctionSelectors) {
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ERF,
                            UINT32_C(0x80000000)),
            UINT32_C(0x80000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ERFC,
                            UINT32_C(0x80000000)),
            UINT32_C(0x3F800000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ERFC,
                            UINT32_C(0x7F800000)),
            UINT32_C(0x00000000));
  EXPECT_EQ(ExecuteUnaryF32(IREE_VM_BYTECODE_FLOAT_MATH_F32_ERFC,
                            UINT32_C(0xFF800000)),
            UINT32_C(0x40000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ERF,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x8000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ERFC,
                            UINT64_C(0x8000000000000000)),
            UINT64_C(0x3FF0000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ERFC,
                            UINT64_C(0x7FF0000000000000)),
            UINT64_C(0x0000000000000000));
  EXPECT_EQ(ExecuteUnaryF64(IREE_VM_BYTECODE_FLOAT_MATH_F64_ERFC,
                            UINT64_C(0xFFF0000000000000)),
            UINT64_C(0x4000000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, Atan2OrderAndAliasing) {
  // Deliberately unequal inputs distinguish y/x from x/y. Aliasing either
  // input must retain both coordinates, and F32 clears dirty high cell bits.
  for (uint8_t destination : {0, 1, 2}) {
    uint64_t values32[] = {UINT64_C(0xDEADBEEF80000000),
                           UINT64_C(0xBAADF00DC0000000), UINT64_MAX};
    const iree_vm_bytecode_float_math_binary_f32_t record32 = {
        .destination_v8 = destination,
        .left_v8 = 0,
        .right_v8 = 1,
        .selector_u8 = IREE_VM_BYTECODE_FLOAT_MATH_BINARY_ATAN2,
    };
    iree_vm_bytecode_execute_float_math_binary_f32(&record32, values32);
    EXPECT_EQ(values32[destination], UINT32_C(0xC0490FDB));
    uint64_t values64[] = {UINT64_C(0x8000000000000000),
                           UINT64_C(0xC000000000000000), UINT64_MAX};
    const iree_vm_bytecode_float_math_binary_f64_t record64 = {
        .destination_v8 = destination,
        .left_v8 = 0,
        .right_v8 = 1,
        .selector_u8 = IREE_VM_BYTECODE_FLOAT_MATH_BINARY_ATAN2,
    };
    iree_vm_bytecode_execute_float_math_binary_f64(&record64, values64);
    EXPECT_EQ(values64[destination], UINT64_C(0xC00921FB54442D18));
  }
}

TEST_F(VMBytecodeInterpreterFloatMathTest, LogisticGeluScaleAndAliasing) {
  // A zero scale gives x/2; swapping the operands would instead give zero.
  // All destination choices must retain the original input and scale.
  for (uint8_t destination : {0, 1, 2}) {
    uint64_t values32[] = {UINT64_C(0xDEADBEEFC1000000),
                           UINT64_C(0xBAADF00D00000000), UINT64_MAX};
    const iree_vm_bytecode_float_math_binary_f32_t record32 = {
        .destination_v8 = destination,
        .left_v8 = 0,
        .right_v8 = 1,
        .selector_u8 = IREE_VM_BYTECODE_FLOAT_MATH_BINARY_GELU_LOGISTIC,
    };
    iree_vm_bytecode_execute_float_math_binary_f32(&record32, values32);
    EXPECT_EQ(values32[destination], UINT32_C(0xC0800000));
    uint64_t values64[] = {UINT64_C(0xC020000000000000), 0, UINT64_MAX};
    const iree_vm_bytecode_float_math_binary_f64_t record64 = {
        .destination_v8 = destination,
        .left_v8 = 0,
        .right_v8 = 1,
        .selector_u8 = IREE_VM_BYTECODE_FLOAT_MATH_BINARY_GELU_LOGISTIC,
    };
    iree_vm_bytecode_execute_float_math_binary_f64(&record64, values64);
    EXPECT_EQ(values64[destination], UINT64_C(0xC010000000000000));
  }
}

TEST_F(VMBytecodeInterpreterFloatMathTest, FmaRoundsOnce) {
  EXPECT_EQ(ExecuteFma<iree_vm_bytecode_float_fma_f32_t>(
                iree_vm_bytecode_execute_float_fma_f32, UINT32_C(0x3F800001),
                UINT32_C(0x3F7FFFFE), UINT32_C(0xBF800000)),
            UINT32_C(0xA8800000));
  EXPECT_EQ(
      ExecuteFma<iree_vm_bytecode_float_fma_f64_t>(
          iree_vm_bytecode_execute_float_fma_f64, UINT64_C(0x3FF0000000000001),
          UINT64_C(0x3FEFFFFFFFFFFFFE), UINT64_C(0xBFF0000000000000)),
      UINT64_C(0xB970000000000000));
}

TEST_F(VMBytecodeInterpreterFloatMathTest, FmaPreservesRangeAndCanonicalNaNs) {
  // A rounded F64 intermediate lands on the wrong subnormal F32 midpoint.
  EXPECT_EQ(ExecuteFma<iree_vm_bytecode_float_fma_f32_t>(
                iree_vm_bytecode_execute_float_fma_f32, UINT32_C(0x1A008040),
                UINT32_C(0x19FF0080), UINT32_C(0x00080000)),
            UINT32_C(0x00080001));
  // The product overflows but the final fused result is representable.
  EXPECT_EQ(
      ExecuteFma<iree_vm_bytecode_float_fma_f64_t>(
          iree_vm_bytecode_execute_float_fma_f64, UINT64_C(0x7FEFFFFFFFFFFFFF),
          UINT64_C(0x4000000000000000), UINT64_C(0xFFEFFFFFFFFFFFFF)),
      UINT64_C(0x7FEFFFFFFFFFFFFF));
  EXPECT_EQ(ExecuteFma<iree_vm_bytecode_float_fma_f32_t>(
                iree_vm_bytecode_execute_float_fma_f32, UINT32_C(0xFFC01234),
                UINT32_C(0x3F800000), UINT32_C(0x3F800000)),
            UINT32_C(0x7FC00000));
  EXPECT_EQ(
      ExecuteFma<iree_vm_bytecode_float_fma_f64_t>(
          iree_vm_bytecode_execute_float_fma_f64, UINT64_C(0x3FF0000000000000),
          UINT64_C(0x3FF0000000000000), UINT64_C(0xFFF0000000000001)),
      UINT64_C(0x7FF8000000000000));
}

}  // namespace
}  // namespace iree::vm::bytecode::testing
