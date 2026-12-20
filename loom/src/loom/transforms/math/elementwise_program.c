// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/transforms/math/elementwise_program.h"

#include <math.h>
#include <string.h>

#include "iree/math/float_bits.h"
#include "iree/math/scaling.h"
#include "loom/ir/attribute.h"
#include "loom/ir/float_facts.h"
#include "loom/ir/float_format.h"
#include "loom/ops/op_defs.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/ops/vector/ops.h"
#include "loom/transforms/math/exponential.h"
#include "loom/transforms/math/logarithm.h"

static_assert((uint8_t)LOOM_SCALAR_CMPF_PREDICATE_OEQ ==
                  (uint8_t)LOOM_VECTOR_CMPF_PREDICATE_OEQ,
              "scalar and vector ordered-equal predicates must match");
static_assert((uint8_t)LOOM_SCALAR_CMPF_PREDICATE_OGT ==
                  (uint8_t)LOOM_VECTOR_CMPF_PREDICATE_OGT,
              "scalar and vector ordered-greater predicates must match");
static_assert((uint8_t)LOOM_SCALAR_CMPF_PREDICATE_OLT ==
                  (uint8_t)LOOM_VECTOR_CMPF_PREDICATE_OLT,
              "scalar and vector ordered-less predicates must match");
static_assert((uint8_t)LOOM_SCALAR_CMPI_PREDICATE_EQ ==
                  (uint8_t)LOOM_VECTOR_CMPI_PREDICATE_EQ,
              "scalar and vector equal predicates must match");
static_assert((uint8_t)LOOM_SCALAR_CMPI_PREDICATE_NE ==
                  (uint8_t)LOOM_VECTOR_CMPI_PREDICATE_NE,
              "scalar and vector not-equal predicates must match");
static_assert((uint8_t)LOOM_SCALAR_CMPI_PREDICATE_ULT ==
                  (uint8_t)LOOM_VECTOR_CMPI_PREDICATE_ULT,
              "scalar and vector unsigned-less predicates must match");
static_assert((uint8_t)LOOM_SCALAR_CMPI_PREDICATE_UGE ==
                  (uint8_t)LOOM_VECTOR_CMPI_PREDICATE_UGE,
              "scalar and vector unsigned-greater-equal predicates must match");

typedef uint8_t loom_math_program_attribute_mode_t;
enum loom_math_program_attribute_mode_e {
  LOOM_MATH_PROGRAM_ATTRIBUTE_NONE = 0,
  LOOM_MATH_PROGRAM_ATTRIBUTE_CONSTANT_F32 = 1,
  LOOM_MATH_PROGRAM_ATTRIBUTE_CONSTANT_I32 = 2,
  LOOM_MATH_PROGRAM_ATTRIBUTE_ENUM = 3,
  LOOM_MATH_PROGRAM_ATTRIBUTE_INTEGER_LITERAL = 4,
};

typedef struct loom_math_program_descriptor_t {
  // Operation emitted when evaluating a scalar source value.
  loom_op_kind_t scalar_op_kind;
  // Operation emitted when evaluating a vector source value.
  loom_op_kind_t vector_op_kind;
  // Number of leading instruction arguments that reference SSA values.
  uint8_t operand_count;
  // Template result element. The binary64 power recipe widens F32 and I32
  // together while retaining the original predicate width.
  loom_scalar_type_t result_element_type;
  // Interpretation of the instruction's non-operand argument, when present.
  loom_math_program_attribute_mode_t attribute_mode;
  // Source fast-math flags admitted by this operation kind.
  uint8_t fastmath_mask;
} loom_math_program_descriptor_t;
static_assert(sizeof(loom_math_program_descriptor_t) == 8,
              "math program descriptors must remain compact");

typedef struct loom_math_program_instruction_t {
  // Index of the shared scalar/vector operation descriptor.
  uint8_t opcode;
  // Local SSA value indices or an attribute payload index.
  uint8_t arguments[3];
} loom_math_program_instruction_t;
static_assert(sizeof(loom_math_program_instruction_t) == 4,
              "math program instructions must remain compact");

typedef struct loom_math_program_t {
  // First instruction in the shared instruction table.
  uint16_t instruction_offset;
  // Number of instructions in this program.
  uint8_t instruction_count;
  // Input slots precede instruction results. The last result is returned.
  uint8_t input_count;
} loom_math_program_t;
static_assert(sizeof(loom_math_program_t) == 4,
              "math program spans must remain compact");

// Shared exact bit patterns referenced by the recipe programs.
#define LOOM_MATH_APPROXIMATE_F32_CONSTANTS(_) \
  _(ZERO_BITS, 0x00000000)                     \
  _(F32_HALF, 0x3F000000)                      \
  _(SIGN_SHIFT, 0x0000001F)                    \
  _(F32_ONE, 0x3F800000)                       \
  _(F32_TWO_TO_24, 0x4B800000)                 \
  _(F32_NEGATIVE_MIN_SUBNORMAL, 0x80000001)    \
  _(F32_MAX_FINITE, 0x7F7FFFFF)                \
  _(F32_INFINITY_BITS, 0x7F800000)             \
  _(F32_QUIET_NAN_BITS, 0x7FC00000)            \
  _(F32_MAGNITUDE_MASK, 0x7FFFFFFF)            \
  _(F32_SIGN_MASK, 0x80000000)                 \
  _(I32_ONE, 0x00000001)                       \
  _(I32_TWO, 0x00000002)                       \
  _(I32_THREE, 0x00000003)                     \
  _(I32_SIX, 0x00000006)                       \
  _(EXPONENT_SHIFT, 0x00000017)                \
  _(QUARTER_PHASE_SHIFT, 0x0000001E)           \
  _(SIGNIFICAND_FRACTION_MASK, 0x007FFFFF)     \
  _(SIGNIFICAND_HIDDEN_BIT, 0x00800000)        \
  _(F32_MINUS_126, 0xC2FC0000)                 \
  _(F32_64, 0x42800000)                        \
  _(I32_MINUS_64, 0xFFFFFFC0)                  \
  _(EXP2_COEFFICIENT_0, 0x3AACCBBD)            \
  _(EXP2_COEFFICIENT_1, 0x3C1E74F2)            \
  _(EXP2_COEFFICIENT_2, 0x3D635E99)            \
  _(SINE_COEFFICIENT_4, 0x3DA83C18)            \
  _(EXP2_COEFFICIENT_3, 0x3E75FCDE)            \
  _(EXP2_COEFFICIENT_4, 0x3F317211)            \
  _(F32_TWO, 0x40000000)                       \
  _(SINE_COEFFICIENT_2, 0x402335E3)            \
  _(SINE_COEFFICIENT_0, 0x40490FDB)            \
  _(EXP2_ORDINARY_BOUND, 0x42FD0000)           \
  _(EXP2_FAR_BOUND, 0x43400000)                \
  _(TRIG_CARDINAL_BOUND_BITS, 0x4A000000)      \
  _(TRIG_MIDDLE_BOUND_BITS, 0x4A800000)        \
  _(TRIG_UPPER_BOUND_BITS, 0x4B000000)         \
  _(MAGIC_ROUND_BIAS, 0x4B400000)              \
  _(EXP2_SPLIT_BIAS_BITS, 0x7F000000)          \
  _(SINE_COEFFICIENT_5, 0xBBF183A8)            \
  _(SINE_COEFFICIENT_3, 0xBF196966)            \
  _(SINE_COEFFICIENT_1, 0xC0A55DE7)

#define LOOM_MATH_APPROXIMATE_F32_CONSTANT_ENUM(name, bits) \
  LOOM_MATH_APPROXIMATE_F32_CONSTANT_##name,
enum loom_math_approximate_f32_constant_e {
  LOOM_MATH_APPROXIMATE_F32_CONSTANTS(LOOM_MATH_APPROXIMATE_F32_CONSTANT_ENUM)
      LOOM_MATH_APPROXIMATE_F32_CONSTANT_COUNT_,
};
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANT_ENUM

#define LOOM_MATH_APPROXIMATE_F32_CONSTANT_ROW(name, bits) \
  [LOOM_MATH_APPROXIMATE_F32_CONSTANT_##name] = UINT32_C(bits),
static const uint32_t
    kApproximateF32Constants[LOOM_MATH_APPROXIMATE_F32_CONSTANT_COUNT_] = {
        LOOM_MATH_APPROXIMATE_F32_CONSTANTS(
            LOOM_MATH_APPROXIMATE_F32_CONSTANT_ROW)};
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANT_ROW
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANTS

// Scalar/vector operation pairs admitted by the checked-in recipe programs.
#define LOOM_MATH_APPROXIMATE_F32_OPS(_)                                     \
  _(CONSTANT_F32, LOOM_OP_SCALAR_CONSTANT, LOOM_OP_VECTOR_SPLATF, 0,         \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_CONSTANT_F32, 0)       \
  _(CONSTANT_I32, LOOM_OP_SCALAR_CONSTANT, LOOM_OP_VECTOR_SPLATI, 0,         \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_CONSTANT_I32, 0)       \
  _(BITCAST_F32, LOOM_OP_SCALAR_BITCAST, LOOM_OP_VECTOR_BITCAST, 1,          \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(BITCAST_I32, LOOM_OP_SCALAR_BITCAST, LOOM_OP_VECTOR_BITCAST, 1,          \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(ABSF, LOOM_OP_SCALAR_ABSF, LOOM_OP_VECTOR_ABSF, 1, LOOM_SCALAR_TYPE_F32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, LOOM_TARGET_MATH_FASTMATH_FLAG_FAST)   \
  _(LDEXPF, LOOM_OP_SCALAR_LDEXPF, LOOM_OP_VECTOR_LDEXPF, 2,                 \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(MAXUI, LOOM_OP_SCALAR_MAXUI, LOOM_OP_VECTOR_MAXUI, 2,                    \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(OR_PREDICATES, LOOM_OP_SCALAR_ORI, LOOM_OP_VECTOR_ORI, 2,                \
    LOOM_SCALAR_TYPE_I1, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                \
  _(TRUNCF, LOOM_OP_SCALAR_TRUNCF, LOOM_OP_VECTOR_TRUNCF, 1,                 \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(XOR_PREDICATES, LOOM_OP_SCALAR_XORI, LOOM_OP_VECTOR_XORI, 2,             \
    LOOM_SCALAR_TYPE_I1, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                \
  _(EXTENDED_POWER, LOOM_OP_SCALAR_POWF, LOOM_OP_VECTOR_POWF, 2,             \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(SITOFP, LOOM_OP_SCALAR_SITOFP, LOOM_OP_VECTOR_SITOFP, 1,                 \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(FPTOSI, LOOM_OP_SCALAR_FPTOSI, LOOM_OP_VECTOR_FPTOSI, 1,                 \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(MINUI, LOOM_OP_SCALAR_MINUI, LOOM_OP_VECTOR_MINUI, 2,                    \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(LOG2F, LOOM_OP_SCALAR_LOG2F, LOOM_OP_VECTOR_LOG2F, 1,                    \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE,                  \
    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)                                      \
  _(EXP2F, LOOM_OP_SCALAR_EXP2F, LOOM_OP_VECTOR_EXP2F, 1,                    \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE,                  \
    LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)                                      \
  _(ADDF, LOOM_OP_SCALAR_ADDF, LOOM_OP_VECTOR_ADDF, 2, LOOM_SCALAR_TYPE_F32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, LOOM_TARGET_MATH_FASTMATH_FLAG_FAST)   \
  _(SUBF, LOOM_OP_SCALAR_SUBF, LOOM_OP_VECTOR_SUBF, 2, LOOM_SCALAR_TYPE_F32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, LOOM_TARGET_MATH_FASTMATH_FLAG_FAST)   \
  _(MULF, LOOM_OP_SCALAR_MULF, LOOM_OP_VECTOR_MULF, 2, LOOM_SCALAR_TYPE_F32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, LOOM_TARGET_MATH_FASTMATH_FLAG_FAST)   \
  _(FMAF, LOOM_OP_SCALAR_FMAF, LOOM_OP_VECTOR_FMAF, 3, LOOM_SCALAR_TYPE_F32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, LOOM_TARGET_MATH_FASTMATH_FLAG_FAST)   \
  _(ADDI, LOOM_OP_SCALAR_ADDI, LOOM_OP_VECTOR_ADDI, 2, LOOM_SCALAR_TYPE_I32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                                     \
  _(SUBI, LOOM_OP_SCALAR_SUBI, LOOM_OP_VECTOR_SUBI, 2, LOOM_SCALAR_TYPE_I32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                                     \
  _(ANDI, LOOM_OP_SCALAR_ANDI, LOOM_OP_VECTOR_ANDI, 2, LOOM_SCALAR_TYPE_I32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                                     \
  _(ORI, LOOM_OP_SCALAR_ORI, LOOM_OP_VECTOR_ORI, 2, LOOM_SCALAR_TYPE_I32,    \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                                     \
  _(XORI, LOOM_OP_SCALAR_XORI, LOOM_OP_VECTOR_XORI, 2, LOOM_SCALAR_TYPE_I32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                                     \
  _(SHLI, LOOM_OP_SCALAR_SHLI, LOOM_OP_VECTOR_SHLI, 2, LOOM_SCALAR_TYPE_I32, \
    LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)                                     \
  _(SHRUI, LOOM_OP_SCALAR_SHRUI, LOOM_OP_VECTOR_SHRUI, 2,                    \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(CMPF, LOOM_OP_SCALAR_CMPF, LOOM_OP_VECTOR_CMPF, 2, LOOM_SCALAR_TYPE_I1,  \
    LOOM_MATH_PROGRAM_ATTRIBUTE_ENUM, LOOM_TARGET_MATH_FASTMATH_FLAG_FAST)   \
  _(CMPI, LOOM_OP_SCALAR_CMPI, LOOM_OP_VECTOR_CMPI, 2, LOOM_SCALAR_TYPE_I1,  \
    LOOM_MATH_PROGRAM_ATTRIBUTE_ENUM, 0)                                     \
  _(SELECT_F32, LOOM_OP_SCF_SELECT, LOOM_OP_VECTOR_SELECT, 3,                \
    LOOM_SCALAR_TYPE_F32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)               \
  _(SELECT_I32, LOOM_OP_SCF_SELECT, LOOM_OP_VECTOR_SELECT, 3,                \
    LOOM_SCALAR_TYPE_I32, LOOM_MATH_PROGRAM_ATTRIBUTE_NONE, 0)

#define LOOM_MATH_APPROXIMATE_F32_OPCODE_ENUM(name, scalar_op, vector_op,    \
                                              operand_count, result_type,    \
                                              attribute_mode, fastmath_mask) \
  LOOM_MATH_APPROXIMATE_F32_OPCODE_##name,
enum loom_math_approximate_f32_opcode_e {
  LOOM_MATH_APPROXIMATE_F32_OPS(LOOM_MATH_APPROXIMATE_F32_OPCODE_ENUM)
      LOOM_MATH_APPROXIMATE_F32_OPCODE_COUNT_,
};
#undef LOOM_MATH_APPROXIMATE_F32_OPCODE_ENUM

#define LOOM_MATH_APPROXIMATE_F32_DESCRIPTOR_ROW(                             \
    name, scalar_op, vector_op, operand_count_, result_type, attribute_mode_, \
    fastmath_mask_)                                                           \
  [LOOM_MATH_APPROXIMATE_F32_OPCODE_##name] = {                               \
      .scalar_op_kind = (scalar_op),                                          \
      .vector_op_kind = (vector_op),                                          \
      .operand_count = (operand_count_),                                      \
      .result_element_type = (result_type),                                   \
      .attribute_mode = (attribute_mode_),                                    \
      .fastmath_mask = (fastmath_mask_),                                      \
  },
static const loom_math_program_descriptor_t
    kApproximateF32InstructionDescriptors
        [LOOM_MATH_APPROXIMATE_F32_OPCODE_COUNT_] = {
            LOOM_MATH_APPROXIMATE_F32_OPS(
                LOOM_MATH_APPROXIMATE_F32_DESCRIPTOR_ROW)};
#undef LOOM_MATH_APPROXIMATE_F32_DESCRIPTOR_ROW
#undef LOOM_MATH_APPROXIMATE_F32_OPS

// Assigns local value IDs directly from each authored recipe row order.
#define LOOM_MATH_APPROXIMATE_F32_CONSTANT(...) \
  LOOM_MATH_APPROXIMATE_F32_VALUE(__VA_ARGS__)
#define LOOM_MATH_APPROXIMATE_F32_UNARY(...) \
  LOOM_MATH_APPROXIMATE_F32_VALUE(__VA_ARGS__)
#define LOOM_MATH_APPROXIMATE_F32_BINARY(...) \
  LOOM_MATH_APPROXIMATE_F32_VALUE(__VA_ARGS__)
#define LOOM_MATH_APPROXIMATE_F32_TERNARY(...) \
  LOOM_MATH_APPROXIMATE_F32_VALUE(__VA_ARGS__)
#define LOOM_MATH_APPROXIMATE_F32_COMPARE(...) \
  LOOM_MATH_APPROXIMATE_F32_VALUE(__VA_ARGS__)

#define LOOM_MATH_APPROXIMATE_F32_VALUE(result, ...) \
  LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_##result,
enum loom_math_approximate_f32_exp2_value_e {
  LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_VALUE = 0,
#include "loom/transforms/math/approximate_f32_exp2.inl"
  LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_COUNT_,
};
#undef LOOM_MATH_APPROXIMATE_F32_VALUE

#define LOOM_MATH_APPROXIMATE_F32_VALUE(result, ...) \
  LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_##result,
enum loom_math_approximate_f32_sin_value_e {
  LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_TURNS = 0,
#include "loom/transforms/math/approximate_f32_sin_turns.inl"
  LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_COUNT_,
};
#undef LOOM_MATH_APPROXIMATE_F32_VALUE

#define LOOM_MATH_APPROXIMATE_F32_VALUE(result, ...) \
  LOOM_MATH_APPROXIMATE_F32_COS_VALUE_##result,
enum loom_math_approximate_f32_cos_value_e {
  LOOM_MATH_APPROXIMATE_F32_COS_VALUE_TURNS = 0,
#include "loom/transforms/math/approximate_f32_cos_turns.inl"
  LOOM_MATH_APPROXIMATE_F32_COS_VALUE_COUNT_,
};
#undef LOOM_MATH_APPROXIMATE_F32_VALUE

#define LOOM_MATH_APPROXIMATE_F32_VALUE(result, ...) \
  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_##result,
enum loom_math_approximate_f32_pow_value_e {
  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_BASE = 0,
  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_EXPONENT,
#include "loom/transforms/math/power_domain.inl"
  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_COUNT_,
};
#undef LOOM_MATH_APPROXIMATE_F32_VALUE

#undef LOOM_MATH_APPROXIMATE_F32_COMPARE
#undef LOOM_MATH_APPROXIMATE_F32_TERNARY
#undef LOOM_MATH_APPROXIMATE_F32_BINARY
#undef LOOM_MATH_APPROXIMATE_F32_UNARY
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANT

// Rejects forward references at build time. The evaluator can consequently
// consume the checked-in programs as trusted compiler data.
#define LOOM_MATH_APPROXIMATE_F32_INPUT_AVAILABLE(result, operand) 1
#define LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, operand)           \
  static_assert(LOOM_MATH_APPROXIMATE_F32_INPUT_AVAILABLE(result, operand) && \
                    LOOM_MATH_APPROXIMATE_F32_VALUE(operand) <                \
                        LOOM_MATH_APPROXIMATE_F32_VALUE(result),              \
                #operand " must be available when emitting " #result)
#define LOOM_MATH_APPROXIMATE_F32_CONSTANT(result, type, constant)
#define LOOM_MATH_APPROXIMATE_F32_UNARY(result, opcode, input) \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, input);
#define LOOM_MATH_APPROXIMATE_F32_BINARY(result, opcode, lhs, rhs) \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, lhs);         \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, rhs);
#define LOOM_MATH_APPROXIMATE_F32_TERNARY(result, opcode, operand0, operand1, \
                                          operand2)                           \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, operand0);               \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, operand1);               \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, operand2);
#define LOOM_MATH_APPROXIMATE_F32_COMPARE(result, opcode, predicate, lhs, rhs) \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, lhs);                     \
  LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND(result, rhs);

#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_##name
#include "loom/transforms/math/approximate_f32_exp2.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_##name
#include "loom/transforms/math/approximate_f32_sin_turns.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_COS_VALUE_##name
#include "loom/transforms/math/approximate_f32_cos_turns.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#undef LOOM_MATH_APPROXIMATE_F32_INPUT_AVAILABLE
// The standalone scaled exponential supplies PRODUCT and ZERO. Other operands
// in this range must be defined inside the subprogram.
#define LOOM_MATH_APPROXIMATE_F32_INPUT_AVAILABLE(result, operand) \
  (LOOM_MATH_APPROXIMATE_F32_VALUE(result) <                       \
       LOOM_MATH_APPROXIMATE_F32_VALUE(MIN_EXPONENT) ||            \
   LOOM_MATH_APPROXIMATE_F32_VALUE(result) >                       \
       LOOM_MATH_APPROXIMATE_F32_VALUE(APPROXIMATE_MAGNITUDE) ||   \
   LOOM_MATH_APPROXIMATE_F32_VALUE(operand) ==                     \
       LOOM_MATH_APPROXIMATE_F32_VALUE(ZERO) ||                    \
   LOOM_MATH_APPROXIMATE_F32_VALUE(operand) >=                     \
       LOOM_MATH_APPROXIMATE_F32_VALUE(PRODUCT))
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_##name
#include "loom/transforms/math/power_domain.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#undef LOOM_MATH_APPROXIMATE_F32_INPUT_AVAILABLE

#undef LOOM_MATH_APPROXIMATE_F32_COMPARE
#undef LOOM_MATH_APPROXIMATE_F32_TERNARY
#undef LOOM_MATH_APPROXIMATE_F32_BINARY
#undef LOOM_MATH_APPROXIMATE_F32_UNARY
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANT
#undef LOOM_MATH_APPROXIMATE_F32_VALIDATE_OPERAND

enum {
  LOOM_MATH_APPROXIMATE_F32_EXP2_INSTRUCTION_COUNT =
      LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_COUNT_ - 1,
  LOOM_MATH_APPROXIMATE_F32_SIN_INSTRUCTION_COUNT =
      LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_COUNT_ - 1,
  LOOM_MATH_APPROXIMATE_F32_COS_INSTRUCTION_COUNT =
      LOOM_MATH_APPROXIMATE_F32_COS_VALUE_COUNT_ - 1,
  LOOM_MATH_APPROXIMATE_F32_POW_INSTRUCTION_COUNT =
      LOOM_MATH_APPROXIMATE_F32_POW_VALUE_COUNT_ - 2,
  LOOM_MATH_APPROXIMATE_F32_EXP2_INSTRUCTION_OFFSET = 0,
  LOOM_MATH_APPROXIMATE_F32_SIN_INSTRUCTION_OFFSET =
      LOOM_MATH_APPROXIMATE_F32_EXP2_INSTRUCTION_COUNT,
  LOOM_MATH_APPROXIMATE_F32_COS_INSTRUCTION_OFFSET =
      LOOM_MATH_APPROXIMATE_F32_SIN_INSTRUCTION_OFFSET +
      LOOM_MATH_APPROXIMATE_F32_SIN_INSTRUCTION_COUNT,
  LOOM_MATH_APPROXIMATE_F32_POW_INSTRUCTION_OFFSET =
      LOOM_MATH_APPROXIMATE_F32_COS_INSTRUCTION_OFFSET +
      LOOM_MATH_APPROXIMATE_F32_COS_INSTRUCTION_COUNT,
  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION_COUNT =
      LOOM_MATH_APPROXIMATE_F32_POW_INSTRUCTION_OFFSET +
      LOOM_MATH_APPROXIMATE_F32_POW_INSTRUCTION_COUNT,
  LOOM_MATH_APPROXIMATE_F32_VALUE_CAPACITY =
      LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_COUNT_,
};
#define LOOM_MATH_APPROXIMATE_F32_FINAL_RESULT(program)                   \
  static_assert(LOOM_MATH_APPROXIMATE_F32_##program##_VALUE_RESULT + 1 == \
                    LOOM_MATH_APPROXIMATE_F32_##program##_VALUE_COUNT_,   \
                #program " must end with its result")
LOOM_MATH_APPROXIMATE_F32_FINAL_RESULT(EXP2);
LOOM_MATH_APPROXIMATE_F32_FINAL_RESULT(SIN);
LOOM_MATH_APPROXIMATE_F32_FINAL_RESULT(COS);
LOOM_MATH_APPROXIMATE_F32_FINAL_RESULT(POW);
#undef LOOM_MATH_APPROXIMATE_F32_FINAL_RESULT

static_assert((LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_COUNT_ + 0) >=
                      (LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_COUNT_ + 0) &&
                  (LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_COUNT_ + 0) >=
                      (LOOM_MATH_APPROXIMATE_F32_COS_VALUE_COUNT_ + 0),
              "sine recipe must define the maximum value capacity");
static_assert(LOOM_MATH_APPROXIMATE_F32_VALUE_CAPACITY <= UINT8_MAX &&
                  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_COUNT_ <= UINT8_MAX,
              "approximate F32 value indices must fit in one byte");
static_assert(LOOM_MATH_APPROXIMATE_F32_CONSTANT_COUNT_ <= UINT8_MAX,
              "approximate F32 constant indices must fit in one byte");

#define LOOM_MATH_APPROXIMATE_F32_CONSTANT_ID(name) \
  LOOM_MATH_APPROXIMATE_F32_CONSTANT_##name
#define LOOM_MATH_APPROXIMATE_F32_OPCODE(name) \
  LOOM_MATH_APPROXIMATE_F32_OPCODE_##name
#define LOOM_MATH_APPROXIMATE_F32_PREDICATE_(opcode, predicate) \
  LOOM_SCALAR_##opcode##_PREDICATE_##predicate
#define LOOM_MATH_APPROXIMATE_F32_PREDICATE(opcode, predicate) \
  LOOM_MATH_APPROXIMATE_F32_PREDICATE_(opcode, predicate)
#define LOOM_MATH_APPROXIMATE_F32_INSTRUCTION(opcode_, arg0, arg1, arg2) \
  {                                                                      \
      .opcode = (uint8_t)LOOM_MATH_APPROXIMATE_F32_OPCODE(opcode_),      \
      .arguments = {(uint8_t)(arg0), (uint8_t)(arg1), (uint8_t)(arg2)},  \
  },
#define LOOM_MATH_APPROXIMATE_F32_CONSTANT(result, type, constant)      \
  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION(                                \
      CONSTANT_##type, LOOM_MATH_APPROXIMATE_F32_CONSTANT_ID(constant), \
      UINT8_MAX, UINT8_MAX)
#define LOOM_MATH_APPROXIMATE_F32_UNARY(result, opcode, input) \
  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION(                       \
      opcode, LOOM_MATH_APPROXIMATE_F32_VALUE(input), UINT8_MAX, UINT8_MAX)
#define LOOM_MATH_APPROXIMATE_F32_BINARY(result, opcode, lhs, rhs) \
  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION(                           \
      opcode, LOOM_MATH_APPROXIMATE_F32_VALUE(lhs),                \
      LOOM_MATH_APPROXIMATE_F32_VALUE(rhs), UINT8_MAX)
#define LOOM_MATH_APPROXIMATE_F32_TERNARY(result, opcode, operand0, operand1, \
                                          operand2)                           \
  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION(                                      \
      opcode, LOOM_MATH_APPROXIMATE_F32_VALUE(operand0),                      \
      LOOM_MATH_APPROXIMATE_F32_VALUE(operand1),                              \
      LOOM_MATH_APPROXIMATE_F32_VALUE(operand2))
#define LOOM_MATH_APPROXIMATE_F32_COMPARE(result, opcode, predicate, lhs, rhs) \
  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION(                                       \
      opcode, LOOM_MATH_APPROXIMATE_F32_VALUE(lhs),                            \
      LOOM_MATH_APPROXIMATE_F32_VALUE(rhs),                                    \
      LOOM_MATH_APPROXIMATE_F32_PREDICATE(opcode, predicate))

static const loom_math_program_instruction_t kApproximateF32Instructions[] = {
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_EXP2_VALUE_##name
#include "loom/transforms/math/approximate_f32_exp2.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_SIN_VALUE_##name
#include "loom/transforms/math/approximate_f32_sin_turns.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_COS_VALUE_##name
#include "loom/transforms/math/approximate_f32_cos_turns.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
#define LOOM_MATH_APPROXIMATE_F32_VALUE(name) \
  LOOM_MATH_APPROXIMATE_F32_POW_VALUE_##name
#include "loom/transforms/math/power_domain.inl"
#undef LOOM_MATH_APPROXIMATE_F32_VALUE
};

#undef LOOM_MATH_APPROXIMATE_F32_COMPARE
#undef LOOM_MATH_APPROXIMATE_F32_TERNARY
#undef LOOM_MATH_APPROXIMATE_F32_BINARY
#undef LOOM_MATH_APPROXIMATE_F32_UNARY
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANT
#undef LOOM_MATH_APPROXIMATE_F32_INSTRUCTION
#undef LOOM_MATH_APPROXIMATE_F32_PREDICATE
#undef LOOM_MATH_APPROXIMATE_F32_PREDICATE_
#undef LOOM_MATH_APPROXIMATE_F32_OPCODE
#undef LOOM_MATH_APPROXIMATE_F32_CONSTANT_ID

static_assert(IREE_ARRAYSIZE(kApproximateF32Instructions) ==
                  LOOM_MATH_APPROXIMATE_F32_INSTRUCTION_COUNT,
              "approximate F32 instruction table must cover every recipe");

static const loom_math_program_t
    kApproximateF32Programs[LOOM_MATH_APPROXIMATE_F32_OP_COUNT_] = {
        [LOOM_MATH_APPROXIMATE_F32_OP_EXP2] =
            {
                .instruction_offset =
                    LOOM_MATH_APPROXIMATE_F32_EXP2_INSTRUCTION_OFFSET,
                .instruction_count =
                    LOOM_MATH_APPROXIMATE_F32_EXP2_INSTRUCTION_COUNT,
                .input_count = 1,
            },
        [LOOM_MATH_APPROXIMATE_F32_OP_SIN_TURNS] =
            {
                .instruction_offset =
                    LOOM_MATH_APPROXIMATE_F32_SIN_INSTRUCTION_OFFSET,
                .instruction_count =
                    LOOM_MATH_APPROXIMATE_F32_SIN_INSTRUCTION_COUNT,
                .input_count = 1,
            },
        [LOOM_MATH_APPROXIMATE_F32_OP_COS_TURNS] =
            {
                .instruction_offset =
                    LOOM_MATH_APPROXIMATE_F32_COS_INSTRUCTION_OFFSET,
                .instruction_count =
                    LOOM_MATH_APPROXIMATE_F32_COS_INSTRUCTION_COUNT,
                .input_count = 1,
            },
};

static loom_attribute_t loom_math_approximate_f32_constant_f32(uint32_t bits) {
  float value = 0.0f;
  memcpy(&value, &bits, sizeof(value));
  return loom_attr_f64((double)value);
}

static loom_attribute_t loom_math_approximate_f32_constant_i32(uint32_t bits) {
  int32_t value = 0;
  memcpy(&value, &bits, sizeof(value));
  return loom_attr_i64((int64_t)value);
}

// Only the shared power domain program consumes binary64 encodings.
static const uint64_t kPowerF64Constants[] = {
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_ZERO_BITS] = 0,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_HALF] =
        UINT64_C(0x3fe0000000000000),
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_SIGN_SHIFT] = 63,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_ONE] = UINT64_C(0x3ff0000000000000),
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_TWO_TO_24] =
        UINT64_C(0x4340000000000000),
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_NEGATIVE_MIN_SUBNORMAL] =
        IREE_MATH_F64_SIGN_BIT + 1,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_MAX_FINITE] =
        IREE_MATH_F64_INFINITY - 1,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_INFINITY_BITS] =
        IREE_MATH_F64_INFINITY,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_QUIET_NAN_BITS] =
        IREE_MATH_F64_CANONICAL_NAN,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_MAGNITUDE_MASK] =
        IREE_MATH_F64_MAGNITUDE_MASK,
    [LOOM_MATH_APPROXIMATE_F32_CONSTANT_F32_SIGN_MASK] = IREE_MATH_F64_SIGN_BIT,
};

static loom_attribute_t loom_math_program_instruction_attribute(
    const loom_math_program_descriptor_t* descriptor,
    const loom_math_program_instruction_t* instruction, bool wide,
    const int64_t* integer_literals) {
  switch (descriptor->attribute_mode) {
    case LOOM_MATH_PROGRAM_ATTRIBUTE_CONSTANT_F32:
      if (wide) {
        return loom_attr_f64(iree_math_f64_from_bits(
            kPowerF64Constants[instruction->arguments[0]]));
      }
      return loom_math_approximate_f32_constant_f32(
          kApproximateF32Constants[instruction->arguments[0]]);
    case LOOM_MATH_PROGRAM_ATTRIBUTE_CONSTANT_I32:
      if (wide) {
        return loom_attr_i64(
            (int64_t)kPowerF64Constants[instruction->arguments[0]]);
      }
      return loom_math_approximate_f32_constant_i32(
          kApproximateF32Constants[instruction->arguments[0]]);
    case LOOM_MATH_PROGRAM_ATTRIBUTE_INTEGER_LITERAL:
      return loom_attr_i64(integer_literals[instruction->arguments[0]]);
    case LOOM_MATH_PROGRAM_ATTRIBUTE_ENUM:
      return loom_attr_enum(instruction->arguments[2]);
    case LOOM_MATH_PROGRAM_ATTRIBUTE_NONE:
      break;
  }
  IREE_ASSERT_UNREACHABLE("instruction has no attribute");
  IREE_BUILTIN_UNREACHABLE();
}

static iree_status_t loom_math_program_emit(
    loom_math_evaluation_t* evaluation,
    const loom_math_program_descriptor_t* descriptor,
    const loom_math_program_instruction_t* instruction,
    const int64_t* integer_literals, bool wide, const loom_value_id_t* values,
    loom_value_id_t* out_result) {
  const bool is_vector = loom_type_is_vector(evaluation->value_type);
  loom_builder_t* builder = &evaluation->rewriter->builder;
  const loom_op_kind_t op_kind =
      is_vector ? descriptor->vector_op_kind : descriptor->scalar_op_kind;
  const uint8_t attribute_count =
      descriptor->attribute_mode == LOOM_MATH_PROGRAM_ATTRIBUTE_NONE ? 0 : 1;
  loom_op_t* emitted_op = NULL;
  IREE_RETURN_IF_ERROR(loom_builder_allocate_op(
      builder, op_kind, descriptor->operand_count, 1, 0, 0, attribute_count,
      evaluation->location, &emitted_op));
  emitted_op->instance_flags =
      evaluation->fastmath_flags & descriptor->fastmath_mask;
  for (uint8_t operand_ordinal = 0; operand_ordinal < descriptor->operand_count;
       ++operand_ordinal) {
    loom_op_operands(emitted_op)[operand_ordinal] =
        values[instruction->arguments[operand_ordinal]];
  }
  if (attribute_count != 0) {
    loom_op_attrs(emitted_op)[0] = loom_math_program_instruction_attribute(
        descriptor, instruction, wide, integer_literals);
  }
  const loom_type_t result_type = loom_math_evaluation_type_with_element(
      evaluation->value_type,
      wide && descriptor->result_element_type == LOOM_SCALAR_TYPE_F32
          ? LOOM_SCALAR_TYPE_F64
      : wide && descriptor->result_element_type == LOOM_SCALAR_TYPE_I32
          ? LOOM_SCALAR_TYPE_I64
          : descriptor->result_element_type);
  IREE_RETURN_IF_ERROR(loom_builder_define_result(
      builder, result_type, &loom_op_results(emitted_op)[0]));
  IREE_RETURN_IF_ERROR(loom_builder_finalize_op(builder, emitted_op));
  *out_result = loom_op_results(emitted_op)[0];
  return iree_ok_status();
}

static iree_status_t loom_math_program_emit_instruction(
    loom_math_evaluation_t* evaluation,
    const loom_math_program_instruction_t* instruction,
    const loom_value_id_t* values, loom_value_id_t* out_result) {
  const bool wide =
      loom_type_element_type(evaluation->value_type) == LOOM_SCALAR_TYPE_F64;
  return loom_math_program_emit(
      evaluation, &kApproximateF32InstructionDescriptors[instruction->opcode],
      instruction, NULL, wide, values, out_result);
}

#include "loom/transforms/math/library/elementwise.inl"

// Input slots are initialized by the recipe. The generated instruction
// program defines every remaining slot in order and returns the last one.
static iree_status_t loom_math_emit_elementwise_program(
    loom_math_evaluation_t* evaluation, const loom_math_program_t* program,
    loom_value_id_t* values, loom_value_id_t* out_value) {
  for (uint8_t i = 0; i < program->instruction_count; ++i) {
    const loom_math_program_instruction_t* instruction =
        &kElementwiseInstructions[program->instruction_offset + i];
    IREE_RETURN_IF_ERROR(loom_math_program_emit(
        evaluation, &kElementwiseDescriptors[instruction->opcode], instruction,
        kElementwiseLiterals, /*wide=*/false, values,
        &values[program->input_count + i]));
  }
  *out_value = values[program->input_count + program->instruction_count - 1];
  return iree_ok_status();
}

iree_status_t loom_math_build_fixed_trigonometry(
    loom_target_math_op_t math_op, loom_math_evaluation_t* evaluation,
    loom_math_evaluation_value_t* out_value) {
  const bool radians = math_op == LOOM_TARGET_MATH_OP_SINF ||
                       math_op == LOOM_TARGET_MATH_OP_COSF;
  const bool cosine = math_op == LOOM_TARGET_MATH_OP_COSF ||
                      math_op == LOOM_TARGET_MATH_OP_COSTURNSF ||
                      math_op == LOOM_TARGET_MATH_OP_COSPIF;
  const loom_math_program_t* program;
  loom_value_id_t values[kElementwiseValueCapacity];
  values[0] = evaluation->input.accumulator;
  if (math_op == LOOM_TARGET_MATH_OP_TANF) {
    program = &kTangentF32;
  } else if (radians) {
    program = &kRadianF32;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_i32_constant(
        evaluation, cosine, &values[1]));
  } else {
    program = &kPeriodicF32;
    const bool whole_turns = math_op == LOOM_TARGET_MATH_OP_SINTURNSF ||
                             math_op == LOOM_TARGET_MATH_OP_COSTURNSF;
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_i32_constant(
        evaluation, whole_turns, &values[1]));
    IREE_RETURN_IF_ERROR(loom_math_evaluation_build_i32_constant(
        evaluation, cosine ? (1 << 24) : 0, &values[2]));
  }
  loom_value_id_t result;
  IREE_RETURN_IF_ERROR(
      loom_math_emit_elementwise_program(evaluation, program, values, &result));
  *out_value = loom_math_evaluation_value_from_id(result);
  return iree_ok_status();
}

// An exact product in the wider format only needs a rounding correction
// when its significand and the addend can straddle a destination midpoint.
// Use facts common to the whole packet, including a partial final packet.
static const loom_math_program_t* loom_math_narrow_fma_program(
    const loom_math_evaluation_t* evaluation, const loom_value_id_t operands[3],
    bool quiet_nan) {
  const loom_type_t type = evaluation->value_type;
  const loom_scalar_type_t element = loom_type_element_type(type);
  const bool half = element == LOOM_SCALAR_TYPE_F16;
  const loom_rewriter_t* rewriter = evaluation->rewriter;
  const loom_value_facts_t addend =
      loom_rewriter_float_element_facts(rewriter, operands[2], type);
  double value;
  if (loom_value_facts_as_exact_float(element, addend, &value) && value == 0) {
    // Native multiplication can flush subnormals, pass through a signaling
    // NaN, or produce -0 where adding +0 would give +0.
    if (iree_all_bits_set(evaluation->fastmath_flags,
                          LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
                              LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ |
                              LOOM_TARGET_MATH_FASTMATH_FLAG_AFN)) {
      return half ? &kProductFmaF16 : &kProductFmaF32;
    }
  } else {
    const uint8_t lhs_precision = loom_value_facts_float_precision(
        element,
        loom_rewriter_float_element_facts(rewriter, operands[0], type));
    const uint8_t rhs_precision = loom_value_facts_float_precision(
        element,
        loom_rewriter_float_element_facts(rewriter, operands[1], type));
    if (lhs_precision + rhs_precision > loom_float_format(element)->precision) {
      return NULL;
    }
  }
  if (quiet_nan) {
    return half ? &kQuietNarrowFmaF16 : &kQuietNarrowFmaF32;
  }
  return half ? &kNarrowFmaF16 : &kNarrowFmaF32;
}

static const loom_math_program_t* loom_math_fma_program(
    const loom_math_evaluation_t* evaluation,
    const loom_value_id_t operands[3]) {
  const loom_target_math_policy_t* policy = evaluation->rewriter->math_policy;
  const loom_target_bundle_t* target_bundle =
      evaluation->rewriter->math_target_bundle;
  const loom_target_math_policy_table_t* table = policy->table;
  const loom_scalar_type_t element =
      loom_type_element_type(evaluation->value_type);
  const bool wide =
      loom_scalar_type_set_contains(table->wide_fma_types, element);
  switch (element) {
    case LOOM_SCALAR_TYPE_F8E4M3:
      return &kIntegerFmaF8E4M3;
    case LOOM_SCALAR_TYPE_F8E5M2:
      return &kIntegerFmaF8E5M2;
    case LOOM_SCALAR_TYPE_BF16:
      return wide ? &kWideFmaBf16 : &kIntegerFmaBf16;
    case LOOM_SCALAR_TYPE_F64:
      return &kIntegerFmaF64;
    case LOOM_SCALAR_TYPE_F16:
    case LOOM_SCALAR_TYPE_F32:
      break;
    default:
      IREE_BUILTIN_UNREACHABLE();
  }

  const bool half = element == LOOM_SCALAR_TYPE_F16;
  const uint8_t feature_class = half ? table->wide_fma_f16_feature_class
                                     : table->wide_fma_f32_feature_class;
  if (!wide && (!feature_class || !loom_target_math_policy_match_features(
                                      policy, target_bundle, feature_class))) {
    if (!half && table->integer_product_packet_lanes &&
        loom_type_is_vector(evaluation->value_type)) {
      const loom_value_facts_t addend = loom_rewriter_float_element_facts(
          evaluation->rewriter, operands[2], evaluation->value_type);
      return loom_value_facts_float_range_within(element, addend, 0.0, 0.0)
                 ? &kIntegerProductF32
                 : &kWideningIntegerFmaF32;
    }
    return half ? &kIntegerFmaF16 : &kIntegerFmaF32;
  }
  // Unconditional widening includes arithmetic NaN quieting. With optional
  // shader arithmetic that behavior must be supplied by the program.
  const bool quiet_nan =
      !wide && !iree_any_bit_set(evaluation->fastmath_flags,
                                 LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN);
  const loom_math_program_t* narrow =
      loom_math_narrow_fma_program(evaluation, operands, quiet_nan);
  if (narrow) {
    return narrow;
  }
  if (half) {
    return quiet_nan ? &kQuietWideFmaF16 : &kWideFmaF16;
  }
  if (wide) {
    return &kWideFmaF32;
  }
  // TwoSum needs five more operations in the wide format. On targets
  // with expensive F64 arithmetic, recover the side of a midpoint in I32.
  if (!loom_target_math_policy_match_features(
          policy, target_bundle, table->residue_fma_f32_feature_class)) {
    return &kIntegerFmaF32;
  }
  const bool finite = iree_all_bits_set(
      evaluation->fastmath_flags, LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
                                      LOOM_TARGET_MATH_FASTMATH_FLAG_NINF);
  return finite ? &kFiniteResidueFmaF32 : &kResidueFmaF32;
}

iree_status_t loom_math_build_product(loom_math_evaluation_t* evaluation,
                                      const loom_op_t* op,
                                      uint8_t inactive_lanes,
                                      loom_value_id_t* out_value) {
  const loom_value_id_t* operands = loom_op_const_operands(op);
  // Select using facts on the demanded lanes before padding the carrier.
  const loom_math_program_t* program =
      op->operand_count == 2 ? &kIntegerProductF32
                             : loom_math_fma_program(evaluation, operands);
  loom_value_id_t values[kElementwiseValueCapacity];
  memcpy(values, operands, op->operand_count * sizeof(values[0]));
  if (inactive_lanes) {
    const loom_type_t type = evaluation->value_type;
    evaluation->value_type =
        loom_type_shaped_1d(LOOM_TYPE_VECTOR, loom_type_element_type(type),
                            loom_type_dim(type, 0) + inactive_lanes, 0);
    IREE_RETURN_IF_ERROR(loom_math_evaluation_pad_packet(
        evaluation, inactive_lanes, op->operand_count, values));
  }
  if (op->operand_count == 2) {
    // A negative zero addend preserves both signs of an exact zero product.
    loom_op_t* zero = NULL;
    IREE_RETURN_IF_ERROR(loom_vector_splatf_build(
        &evaluation->rewriter->builder, -0.0, evaluation->value_type,
        evaluation->location, &zero));
    values[2] = loom_vector_splatf_result(zero);
  }
  return loom_math_emit_elementwise_program(evaluation, program, values,
                                            out_value);
}

iree_status_t loom_math_approximate_f32_build(
    loom_math_evaluation_t* evaluation, loom_math_approximate_f32_op_t op,
    loom_math_evaluation_value_t* out_value) {
  const loom_math_program_t* program = &kApproximateF32Programs[op];
  loom_value_id_t values[LOOM_MATH_APPROXIMATE_F32_VALUE_CAPACITY];
  values[0] = evaluation->input.accumulator;
  for (uint8_t i = 0; i < program->instruction_count; ++i) {
    IREE_RETURN_IF_ERROR(loom_math_program_emit_instruction(
        evaluation,
        &kApproximateF32Instructions[program->instruction_offset + i], values,
        &values[program->input_count + i]));
  }
  *out_value = loom_math_evaluation_value_from_id(
      values[program->input_count + program->instruction_count - 1]);
  return iree_ok_status();
}

// Enclose log2 of a positive finite magnitude using its endpoint binades.
static void loom_math_power_log2_bounds(double base_lo, double base_hi,
                                        int32_t* out_lo, int32_t* out_hi) {
  int32_t lo_exponent = 0, hi_exponent = 0;
  iree_math_frexp_f64(base_lo, &lo_exponent);
  const double hi_fraction = iree_math_frexp_f64(base_hi, &hi_exponent);
  *out_lo = lo_exponent - 1;
  *out_hi = hi_exponent - (hi_fraction == 0.5);
}

// Only a negative logarithmic product can produce a subnormal magnitude.
// Leave one binade of headroom for the rounded native log2 and multiply.
static bool loom_math_power_needs_scaled_exp2(double base_lo, double base_hi,
                                              double exponent_lo,
                                              double exponent_hi) {
  int32_t log_lo, log_hi;
  loom_math_power_log2_bounds(base_lo, base_hi, &log_lo, &log_hi);
  return (log_lo < 0 && log_lo * exponent_hi < -125.0) ||
         (log_hi > 0 && log_hi * exponent_lo < -125.0);
}

// Each forwarded result names an earlier value in the same SSA recipe. Walk
// dependencies from the result once so a proven predicate costs no emitted IR.
#define POW_VALUE(name) LOOM_MATH_APPROXIMATE_F32_POW_VALUE_##name
static iree_status_t loom_math_program_emit_power(
    loom_math_evaluation_t* evaluation, const uint8_t* forwarded,
    double max_abs_product, loom_math_finite_power_fn_t finite_power,
    void* user_data, loom_math_evaluation_value_t* out_value) {
  const loom_math_program_instruction_t* instructions =
      &kApproximateF32Instructions
          [LOOM_MATH_APPROXIMATE_F32_POW_INSTRUCTION_OFFSET];
  const uint8_t first = POW_VALUE(BASE_BITS);
  bool needed[POW_VALUE(COUNT_)] = {false};
  needed[POW_VALUE(RESULT)] = true;
  for (uint8_t i = POW_VALUE(COUNT_); i-- > first;) {
    if (!needed[i]) {
      continue;
    }
    if (forwarded[i] != i) {
      needed[forwarded[i]] = true;
      continue;
    }
    const loom_math_program_instruction_t* instruction =
        &instructions[i - first];
    const uint8_t operand_count =
        kApproximateF32InstructionDescriptors[instruction->opcode]
            .operand_count;
    for (uint8_t j = 0; j < operand_count; ++j) {
      needed[instruction->arguments[j]] = true;
    }
  }
  loom_value_id_t values[POW_VALUE(COUNT_)];
  values[POW_VALUE(BASE)] = evaluation->input.accumulator;
  values[POW_VALUE(EXPONENT)] = evaluation->secondary_input.accumulator;
  for (uint8_t i = first; i < POW_VALUE(COUNT_); ++i) {
    if (!needed[i]) {
      continue;
    }
    if (forwarded[i] != i) {
      values[i] = values[forwarded[i]];
    } else if (i == POW_VALUE(FINITE_POWER)) {
      loom_math_evaluation_value_t magnitude;
      const loom_math_evaluation_value_t absolute =
          loom_math_evaluation_value_from_id(values[POW_VALUE(ABS_BASE)]);
      if (finite_power) {
        IREE_RETURN_IF_ERROR(
            finite_power(user_data, evaluation, absolute, &magnitude));
      } else {
        const bool fused = loom_rewriter_prefers_fma(
            evaluation->rewriter, evaluation->value_type,
            LOOM_TARGET_MATH_FASTMATH_FLAG_CONTRACT);
        loom_math_expansion_t logarithm;
        IREE_RETURN_IF_ERROR(loom_math_build_extended_log2(evaluation, absolute,
                                                           fused, &logarithm));
        IREE_RETURN_IF_ERROR(loom_math_build_exponential_product(
            evaluation, evaluation->secondary_input, logarithm, fused,
            max_abs_product, &magnitude));
      }
      values[i] = magnitude.accumulator;
    } else {
      IREE_RETURN_IF_ERROR(loom_math_program_emit_instruction(
          evaluation, &instructions[i - first], values, &values[i]));
    }
  }
  *out_value = loom_math_evaluation_value_from_id(values[POW_VALUE(RESULT)]);
  return iree_ok_status();
}

iree_status_t loom_math_build_power(loom_math_evaluation_t* evaluation,
                                    loom_value_facts_t base,
                                    loom_value_facts_t exponent,
                                    bool approximate,
                                    loom_math_finite_power_fn_t finite_power,
                                    void* user_data,
                                    loom_math_evaluation_value_t* out_value) {
  const uint8_t permissions = evaluation->fastmath_flags;
  // Even a finite power can contain an infinite logarithm or product.
  evaluation->fastmath_flags =
      approximate ? permissions & LOOM_TARGET_MATH_FASTMATH_FLAG_AFN : 0;
  evaluation->recipe_fastmath_flags = 0;
  const loom_scalar_type_t element_type =
      loom_type_element_type(evaluation->value_type);
  uint8_t forwarded[POW_VALUE(COUNT_)];
  for (uint8_t i = 0; i < POW_VALUE(COUNT_); ++i) {
    forwarded[i] = i;
  }
#define FORWARD(result, value) forwarded[POW_VALUE(result)] = POW_VALUE(value)

  double base_lo = 0.0, base_hi = 0.0;
  const bool bounded_base =
      loom_value_facts_as_float_range(element_type, &base, &base_lo, &base_hi);
  const bool positive_base =
      loom_value_facts_is_positive(base) || (bounded_base && base_lo > 0.0);
  if (bounded_base && base_lo == 1.0 && base_hi == 1.0) {
    return loom_math_evaluation_build_constant(evaluation, 1.0, out_value);
  }
  const bool negative_unit = bounded_base && base_lo == -1.0 && base_hi == -1.0;
  const bool negative_base = bounded_base && base_hi < 0.0;
  const bool sign_clear =
      positive_base || loom_value_facts_float_sign_clear(base);
  if (element_type == LOOM_SCALAR_TYPE_F32) {
    FORWARD(ODD_SIGN, NARROW_ODD_SIGN);
    FORWARD(INTEGRAL, NARROW_INTEGRAL);
  }
  if (sign_clear) {
    FORWARD(ABS_BASE_BITS, BASE_BITS);
    FORWARD(ABS_BASE, BASE);
    FORWARD(IDENTITY_BASE, BASE);
  } else if (negative_base) {
    FORWARD(NARROW_ODD_SIGN, PARITY_SIGN);
    FORWARD(BASE_SIGN, SIGN_MASK);
  }
  const bool normal_or_zero =
      loom_value_facts_is_not_subnormal(base) ||
      (bounded_base && (base_lo >= 0x1p-126 || base_hi <= -0x1p-126));
  double exponent_lo = 0.0, exponent_hi = 0.0;
  const bool bounded_exponent = loom_value_facts_as_float_range(
      element_type, &exponent, &exponent_lo, &exponent_hi);
  bool can_floor_subnormal = false;
  if (approximate && bounded_exponent) {
    // Zero and infinity produce exceptional products handled by exp2 itself.
    // Only finite nonzero magnitudes constrain the underflow bound.
    double magnitude_lo = normal_or_zero ? 0x1p-126 : 0x1p-149;
    if (bounded_base) {
      magnitude_lo = iree_max(magnitude_lo, iree_max(base_lo, -base_hi));
    }
    // Below the smallest normal magnitude, both that boundary and every
    // smaller input round to zero or infinity for these exponents. Clamp
    // before log2 so targets may flush subnormal log operands.
    can_floor_subnormal = !normal_or_zero && (-126.0 * exponent_lo < -151.0 ||
                                              -126.0 * exponent_hi > 129.0);
    const double magnitude_hi =
        bounded_base ? iree_max(-base_lo, base_hi) : 0x1.fffffep+127;
    if (magnitude_hi == 0.0 ||
        !loom_math_power_needs_scaled_exp2(magnitude_lo, magnitude_hi,
                                           exponent_lo, exponent_hi)) {
      FORWARD(BIASED_PRODUCT, PRODUCT);
      FORWARD(APPROXIMATE_MAGNITUDE, POWER);
    }
  }

  if (approximate && !negative_unit) {
    FORWARD(MAGNITUDE, APPROXIMATE_MAGNITUDE);
  } else {
    if ((permissions & LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN) ||
        (loom_value_facts_is_not_nan(base) &&
         loom_value_facts_is_not_nan(exponent))) {
      FORWARD(MAGNITUDE, EXTENDED_MAGNITUDE);
    }
    if (loom_value_facts_is_finite(base) && (positive_base || negative_base)) {
      FORWARD(EXTENDED_MAGNITUDE, FINITE_POWER);
    }
  }
  if (!can_floor_subnormal) {
    FORWARD(NORMAL_FLOOR, ABS_BASE);
  }

  // Source-format integers at or above 2^precision are even. Capping an
  // exact exponent there preserves parity and bounds the host conversion.
  const bool no_nan = (permissions & LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN) != 0;
  if (no_nan) {
    FORWARD(FRACTIONAL_RESULT, ABS_RESULT);
  }
  if (sign_clear) {
    FORWARD(SIGNED_VALUE, MAGNITUDE);
  } else if (bounded_exponent && exponent_lo == exponent_hi) {
    const double capped =
        iree_min(fabs(exponent_lo),
                 element_type == LOOM_SCALAR_TYPE_F64 ? 0x1p53 : 0x1p24);
    const uint64_t integer = (uint64_t)capped;
    if ((double)integer != capped) {
      if (no_nan) {
        FORWARD(SIGNED_VALUE, MAGNITUDE);
      } else {
        FORWARD(SIGNED_RESULT, FRACTIONAL_RESULT);
      }
    } else if (integer & 1) {
      FORWARD(ODD_SIGN, BASE_SIGN);
      FORWARD(SIGNED_RESULT, INTEGRAL_RESULT);
    } else {
      FORWARD(SIGNED_VALUE, MAGNITUDE);
    }
  } else if (loom_value_facts_float_integral_when_finite(exponent)) {
    if (element_type == LOOM_SCALAR_TYPE_F32 && bounded_exponent &&
        exponent_lo >= -0x1p24 && exponent_hi <= 0x1p24) {
      // Every possible magnitude already fits the parity conversion.
      FORWARD(CAPPED_BITS, ABS_EXPONENT_BITS);
    } else if (element_type == LOOM_SCALAR_TYPE_F64) {
      FORWARD(ABS_EXPONENT, EXPONENT);
      FORWARD(ODD, ODD_INTEGER);
    }
    FORWARD(SIGNED_RESULT, INTEGRAL_RESULT);
  } else if (iree_all_bits_set(permissions,
                               LOOM_TARGET_MATH_FASTMATH_FLAG_NNAN |
                                   LOOM_TARGET_MATH_FASTMATH_FLAG_NINF |
                                   LOOM_TARGET_MATH_FASTMATH_FLAG_NSZ)) {
    // Fractional results on -0 and -infinity are zero or infinite.
    FORWARD(SIGNED_RESULT, INTEGRAL_RESULT);
  }
  const bool finite_exponent =
      (no_nan || loom_value_facts_is_not_nan(exponent)) &&
      ((permissions & LOOM_TARGET_MATH_FASTMATH_FLAG_NINF) ||
       loom_value_facts_is_not_inf(exponent));
  const bool may_need_unit_base =
      !finite_exponent &&
      !(bounded_base &&
        (base_lo > 1.0 || base_hi < -1.0 || (base_lo > -1.0 && base_hi < 1.0)));
  const bool may_need_unit_exponent =
      !bounded_exponent || (exponent_lo <= 1.0 && exponent_hi >= 1.0);
  if (!may_need_unit_base) {
    FORWARD(IDENTITY_BASE, BASE);
    FORWARD(RETURN_BASE, UNIT_EXPONENT);
  } else if (!may_need_unit_exponent) {
    FORWARD(RETURN_BASE, UNIT_BASE);
  }
  if ((bounded_exponent && (exponent_lo > 0.0 || exponent_hi < 0.0)) ||
      (loom_value_facts_is_finite(base) && (positive_base || negative_base))) {
    FORWARD(ZERO_RESULT, SIGNED_VALUE);
  }
  if (!may_need_unit_base && !may_need_unit_exponent) {
    FORWARD(RESULT, ZERO_RESULT);
  }
  if (negative_unit) {
    // The magnitude is one for every numeric degree. An unordered degree
    // still selects NaN, and the signed domain handles odd and fractional
    // degrees. Both zero and infinity already give +1 here.
    FORWARD(EXTENDED_MAGNITUDE, ONE);
    FORWARD(RESULT, SIGNED_VALUE);
  }
#undef FORWARD
  double max_abs_product = INFINITY;
  if (!approximate && !finite_power && bounded_base && bounded_exponent &&
      (base_lo > 0.0 || base_hi < 0.0)) {
    int32_t log_lo, log_hi;
    loom_math_power_log2_bounds(iree_max(base_lo, -base_hi),
                                iree_max(base_hi, -base_lo), &log_lo, &log_hi);
    max_abs_product =
        iree_max(-log_lo, log_hi) * iree_max(-exponent_lo, exponent_hi);
  }
  return loom_math_program_emit_power(evaluation, forwarded, max_abs_product,
                                      finite_power, user_data, out_value);
}
#undef POW_VALUE
