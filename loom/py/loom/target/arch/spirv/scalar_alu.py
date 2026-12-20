# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source-of-truth rows for ordinary SPIR-V scalar ALU operations."""

from __future__ import annotations

from dataclasses import dataclass

from loom.target.arch.spirv.features import feature_bits_value


@dataclass(frozen=True, slots=True)
class ScalarAluType:
    source_type: str
    suffix: str
    scalar_enum: str
    feature_atoms: tuple[str, ...] = ()

    @property
    def feature_bits(self) -> int:
        return feature_bits_value(self.feature_atoms)


@dataclass(frozen=True, slots=True)
class IntegerAluTypePair:
    source_type: str
    bit_width: int
    signed: ScalarAluType
    unsigned: ScalarAluType

    @property
    def signed_minimum(self) -> int:
        return -(2 ** (self.bit_width - 1))

    @property
    def signed_maximum(self) -> int:
        return (2 ** (self.bit_width - 1)) - 1

    @property
    def literal_word_count(self) -> int:
        return (self.bit_width + 31) // 32


@dataclass(frozen=True, slots=True)
class BooleanConstant:
    value: int
    descriptor_suffix: str
    mnemonic: str
    opcode: str


@dataclass(frozen=True, slots=True)
class ScalarBinaryOperation:
    source_op_key: str
    descriptor_suffix: str
    mnemonic: str
    opcode: str


@dataclass(frozen=True, slots=True)
class ComparePredicate:
    source_predicate: str
    descriptor_suffix: str
    mnemonic: str
    opcode: str


# Logical types whose encoded low bits can occupy a shader word register.
BYTE_FLOAT_TYPES = ("f8E4M3", "f8E5M2")
HALF_FLOAT_TYPES = ("f16", "bf16")
WORD_FLOAT_TYPES = (*BYTE_FLOAT_TYPES, *HALF_FLOAT_TYPES)
WORD_INTEGER_TYPES = ("i8", "i16")
WORD_PAYLOAD_TYPES = (*WORD_INTEGER_TYPES, *WORD_FLOAT_TYPES)


INTEGER_SCALAR_ALU_TYPE_PAIRS = (
    IntegerAluTypePair(
        source_type="i8",
        bit_width=8,
        signed=ScalarAluType(
            source_type="i8",
            suffix="i8",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S8",
            feature_atoms=("int8",),
        ),
        unsigned=ScalarAluType(
            source_type="i8",
            suffix="u8",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U8",
            feature_atoms=("int8",),
        ),
    ),
    IntegerAluTypePair(
        source_type="i16",
        bit_width=16,
        signed=ScalarAluType(
            source_type="i16",
            suffix="i16",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S16",
            feature_atoms=("int16",),
        ),
        unsigned=ScalarAluType(
            source_type="i16",
            suffix="u16",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U16",
            feature_atoms=("int16",),
        ),
    ),
    IntegerAluTypePair(
        source_type="i32",
        bit_width=32,
        signed=ScalarAluType(
            source_type="i32",
            suffix="i32",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S32",
        ),
        unsigned=ScalarAluType(
            source_type="i32",
            suffix="u32",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U32",
        ),
    ),
    IntegerAluTypePair(
        source_type="i64",
        bit_width=64,
        signed=ScalarAluType(
            source_type="i64",
            suffix="i64",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_S64",
            feature_atoms=("int64",),
        ),
        unsigned=ScalarAluType(
            source_type="i64",
            suffix="u64",
            scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U64",
            feature_atoms=("int64",),
        ),
    ),
)

SIGNED_INTEGER_SCALAR_ALU_TYPES = tuple(
    scalar_pair.signed for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS
)
UNSIGNED_INTEGER_SCALAR_ALU_TYPES = tuple(
    scalar_pair.unsigned for scalar_pair in INTEGER_SCALAR_ALU_TYPE_PAIRS
)

FLOAT_SCALAR_ALU_TYPES = (
    ScalarAluType(
        source_type="f16",
        suffix="f16",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_F16",
        feature_atoms=("float16",),
    ),
    ScalarAluType(
        source_type="f32",
        suffix="f32",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_F32",
    ),
    ScalarAluType(
        source_type="f64",
        suffix="f64",
        scalar_enum="LOOM_SPIRV_SCALAR_TYPE_F64",
        feature_atoms=("float64",),
    ),
)

# Comparisons use the target's native floating-point environment. The ordinary
# cmpf family therefore requires only the operand type's features.
FLOAT_COMPARE_TYPES = FLOAT_SCALAR_ALU_TYPES


def float_preservation_feature_atoms(scalar: ScalarAluType) -> tuple[str, str]:
    bit_width = int(scalar.source_type.removeprefix("f"))
    return (
        f"float{bit_width}_denorm_preserve",
        f"float{bit_width}_signed_zero_inf_nan_preserve",
    )


def float_preservation_feature_bits(scalar: ScalarAluType) -> int:
    return scalar.feature_bits | feature_bits_value(
        float_preservation_feature_atoms(scalar)
    )


BFLOAT16_SCALAR_TYPE = ScalarAluType(
    source_type="bf16",
    suffix="bf16",
    scalar_enum="LOOM_SPIRV_SCALAR_TYPE_BF16",
    feature_atoms=("bfloat16_type_khr",),
)

SCALAR_ALU_TYPES = SIGNED_INTEGER_SCALAR_ALU_TYPES + FLOAT_SCALAR_ALU_TYPES

# Selection preserves the native carrier, including unsigned reduction values.
SCALAR_SELECT_TYPES = SCALAR_ALU_TYPES + UNSIGNED_INTEGER_SCALAR_ALU_TYPES

OFFSET64_ALU_TYPE = ScalarAluType(
    source_type="offset",
    suffix="offset64",
    scalar_enum="LOOM_SPIRV_SCALAR_TYPE_U64",
)

SIGNED_INTEGER_BINARY_OPERATIONS = (
    ScalarBinaryOperation("addi", "iadd", "OpIAdd", "LOOM_SPIRV_OP_I_ADD"),
    ScalarBinaryOperation("subi", "isub", "OpISub", "LOOM_SPIRV_OP_I_SUB"),
    ScalarBinaryOperation("muli", "imul", "OpIMul", "LOOM_SPIRV_OP_I_MUL"),
    ScalarBinaryOperation("divsi", "sdiv", "OpSDiv", "LOOM_SPIRV_OP_S_DIV"),
    ScalarBinaryOperation("remsi", "srem", "OpSRem", "LOOM_SPIRV_OP_S_REM"),
)

INTEGER_BITWISE_BINARY_OPERATIONS = (
    ScalarBinaryOperation(
        "andi",
        "bitwise_and",
        "OpBitwiseAnd",
        "LOOM_SPIRV_OP_BITWISE_AND",
    ),
    ScalarBinaryOperation(
        "ori",
        "bitwise_or",
        "OpBitwiseOr",
        "LOOM_SPIRV_OP_BITWISE_OR",
    ),
    ScalarBinaryOperation(
        "xori",
        "bitwise_xor",
        "OpBitwiseXor",
        "LOOM_SPIRV_OP_BITWISE_XOR",
    ),
    ScalarBinaryOperation(
        "shli",
        "shift_left_logical",
        "OpShiftLeftLogical",
        "LOOM_SPIRV_OP_SHIFT_LEFT_LOGICAL",
    ),
    ScalarBinaryOperation(
        "shrsi",
        "shift_right_arithmetic",
        "OpShiftRightArithmetic",
        "LOOM_SPIRV_OP_SHIFT_RIGHT_ARITHMETIC",
    ),
    ScalarBinaryOperation(
        "shrui",
        "shift_right_logical",
        "OpShiftRightLogical",
        "LOOM_SPIRV_OP_SHIFT_RIGHT_LOGICAL",
    ),
)

BOOLEAN_BINARY_OPERATIONS = (
    ScalarBinaryOperation(
        "andi",
        "logical_and",
        "OpLogicalAnd",
        "LOOM_SPIRV_OP_LOGICAL_AND",
    ),
    ScalarBinaryOperation(
        "ori",
        "logical_or",
        "OpLogicalOr",
        "LOOM_SPIRV_OP_LOGICAL_OR",
    ),
    ScalarBinaryOperation(
        "xori",
        "logical_not_equal",
        "OpLogicalNotEqual",
        "LOOM_SPIRV_OP_LOGICAL_NOT_EQUAL",
    ),
)

BOOLEAN_CONSTANTS = (
    BooleanConstant(
        value=0,
        descriptor_suffix="false",
        mnemonic="OpConstantFalse",
        opcode="LOOM_SPIRV_OP_CONSTANT_FALSE",
    ),
    BooleanConstant(
        value=1,
        descriptor_suffix="true",
        mnemonic="OpConstantTrue",
        opcode="LOOM_SPIRV_OP_CONSTANT_TRUE",
    ),
)

UNSIGNED_INTEGER_BINARY_OPERATIONS = (
    ScalarBinaryOperation("divui", "udiv", "OpUDiv", "LOOM_SPIRV_OP_U_DIV"),
    ScalarBinaryOperation("remui", "umod", "OpUMod", "LOOM_SPIRV_OP_U_MOD"),
)

DIRECT_FLOAT_BINARY_OPERATIONS = (
    ScalarBinaryOperation("addf", "fadd", "OpFAdd", "LOOM_SPIRV_OP_F_ADD"),
    ScalarBinaryOperation("subf", "fsub", "OpFSub", "LOOM_SPIRV_OP_F_SUB"),
    ScalarBinaryOperation("mulf", "fmul", "OpFMul", "LOOM_SPIRV_OP_F_MUL"),
    ScalarBinaryOperation("divf", "fdiv", "OpFDiv", "LOOM_SPIRV_OP_F_DIV"),
)
# OpFRem may round the quotient past an integer boundary. It remains
# available to low programs. Source remf requires exact math legalization.
FLOAT_BINARY_OPERATIONS = (
    *DIRECT_FLOAT_BINARY_OPERATIONS,
    ScalarBinaryOperation("remf", "frem", "OpFRem", "LOOM_SPIRV_OP_F_REM"),
)

INTEGER_COMPARE_PREDICATES = (
    ComparePredicate("eq", "i_equal", "OpIEqual", "LOOM_SPIRV_OP_I_EQUAL"),
    ComparePredicate(
        "ne",
        "i_not_equal",
        "OpINotEqual",
        "LOOM_SPIRV_OP_I_NOT_EQUAL",
    ),
    ComparePredicate(
        "slt",
        "s_less_than",
        "OpSLessThan",
        "LOOM_SPIRV_OP_S_LESS_THAN",
    ),
    ComparePredicate(
        "sle",
        "s_less_than_equal",
        "OpSLessThanEqual",
        "LOOM_SPIRV_OP_S_LESS_THAN_EQUAL",
    ),
    ComparePredicate(
        "sgt",
        "s_greater_than",
        "OpSGreaterThan",
        "LOOM_SPIRV_OP_S_GREATER_THAN",
    ),
    ComparePredicate(
        "sge",
        "s_greater_than_equal",
        "OpSGreaterThanEqual",
        "LOOM_SPIRV_OP_S_GREATER_THAN_EQUAL",
    ),
    ComparePredicate(
        "ult",
        "u_less_than",
        "OpULessThan",
        "LOOM_SPIRV_OP_U_LESS_THAN",
    ),
    ComparePredicate(
        "ule",
        "u_less_than_equal",
        "OpULessThanEqual",
        "LOOM_SPIRV_OP_U_LESS_THAN_EQUAL",
    ),
    ComparePredicate(
        "ugt",
        "u_greater_than",
        "OpUGreaterThan",
        "LOOM_SPIRV_OP_U_GREATER_THAN",
    ),
    ComparePredicate(
        "uge",
        "u_greater_than_equal",
        "OpUGreaterThanEqual",
        "LOOM_SPIRV_OP_U_GREATER_THAN_EQUAL",
    ),
)

SIGNED_INTEGER_COMPARE_PREDICATES = tuple(
    row
    for row in INTEGER_COMPARE_PREDICATES
    if row.source_predicate in ("eq", "ne", "slt", "sle", "sgt", "sge")
)

UNSIGNED_ORDERED_INTEGER_COMPARE_PREDICATES = tuple(
    row
    for row in INTEGER_COMPARE_PREDICATES
    if row.source_predicate in ("ult", "ule", "ugt", "uge")
)

OFFSET64_COMPARE_PREDICATES = tuple(
    row
    for row in INTEGER_COMPARE_PREDICATES
    if row.source_predicate in ("eq", "ne", "ult", "ule", "ugt", "uge")
)

FLOAT_COMPARE_PREDICATES = (
    ComparePredicate("oeq", "f_ord_equal", "OpFOrdEqual", "LOOM_SPIRV_OP_F_ORD_EQUAL"),
    ComparePredicate(
        "ogt",
        "f_ord_greater_than",
        "OpFOrdGreaterThan",
        "LOOM_SPIRV_OP_F_ORD_GREATER_THAN",
    ),
    ComparePredicate(
        "oge",
        "f_ord_greater_than_equal",
        "OpFOrdGreaterThanEqual",
        "LOOM_SPIRV_OP_F_ORD_GREATER_THAN_EQUAL",
    ),
    ComparePredicate(
        "olt",
        "f_ord_less_than",
        "OpFOrdLessThan",
        "LOOM_SPIRV_OP_F_ORD_LESS_THAN",
    ),
    ComparePredicate(
        "ole",
        "f_ord_less_than_equal",
        "OpFOrdLessThanEqual",
        "LOOM_SPIRV_OP_F_ORD_LESS_THAN_EQUAL",
    ),
    ComparePredicate(
        "one",
        "f_ord_not_equal",
        "OpFOrdNotEqual",
        "LOOM_SPIRV_OP_F_ORD_NOT_EQUAL",
    ),
    ComparePredicate(
        "ueq", "f_unord_equal", "OpFUnordEqual", "LOOM_SPIRV_OP_F_UNORD_EQUAL"
    ),
    ComparePredicate(
        "ugt",
        "f_unord_greater_than",
        "OpFUnordGreaterThan",
        "LOOM_SPIRV_OP_F_UNORD_GREATER_THAN",
    ),
    ComparePredicate(
        "uge",
        "f_unord_greater_than_equal",
        "OpFUnordGreaterThanEqual",
        "LOOM_SPIRV_OP_F_UNORD_GREATER_THAN_EQUAL",
    ),
    ComparePredicate(
        "ult",
        "f_unord_less_than",
        "OpFUnordLessThan",
        "LOOM_SPIRV_OP_F_UNORD_LESS_THAN",
    ),
    ComparePredicate(
        "ule",
        "f_unord_less_than_equal",
        "OpFUnordLessThanEqual",
        "LOOM_SPIRV_OP_F_UNORD_LESS_THAN_EQUAL",
    ),
    ComparePredicate(
        "une",
        "f_unord_not_equal",
        "OpFUnordNotEqual",
        "LOOM_SPIRV_OP_F_UNORD_NOT_EQUAL",
    ),
)

ORDERED_CLAMP_COMPARE_PREDICATES = tuple(
    predicate
    for predicate in FLOAT_COMPARE_PREDICATES
    if predicate.source_predicate in ("olt", "ogt")
)
