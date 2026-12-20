# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Descriptor input data for the Wasm core+SIMD128 target."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    Descriptor,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    Effect,
    EffectFlag,
    EffectKind,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    InstructionClass,
    IssueUse,
    LatencyKind,
    MemorySpace,
    ModelQuality,
    Operand,
    OperandRole,
    RegClass,
    RegClassAlt,
    RegClassFlag,
    Resource,
    ResourceKind,
    ScheduleClass,
    ScheduleClassFlag,
    SpillSlotSpace,
)


class WasmEncodingFormat(IntEnum):
    """Payload following the opcode in the Wasm instruction stream."""

    STACK = 0
    SLEB32 = 1
    SLEB64 = 2
    F32 = 3
    F64 = 4
    V128 = 5
    SHUFFLE = 6
    LANE_INDEX = 7
    MEMARG = 8
    LANE_MEMARG = 9
    # Low control packets have symbolic targets. Only structured regions
    # establish the block depths required for native control flow.
    CONTROL = 10


_REG_I32 = "wasm.i32"
_REG_I64 = "wasm.i64"
_REG_F32 = "wasm.f32"
_REG_F64 = "wasm.f64"
_REG_V128 = "wasm.v128"

_RESOURCE_SCALAR = "wasm.scalar"
_RESOURCE_SIMD = "wasm.simd"
_RESOURCE_LOAD = "wasm.load"
_RESOURCE_STORE = "wasm.store"
_RESOURCE_CONTROL = "wasm.control"

_SCHEDULE_CONST = "wasm.const"
_SCHEDULE_SCALAR_I32 = "wasm.scalar.i32"
_SCHEDULE_SCALAR_I64 = "wasm.scalar.i64"
_SCHEDULE_SCALAR_F32 = "wasm.scalar.f32"
_SCHEDULE_SCALAR_F64 = "wasm.scalar.f64"
_SCHEDULE_SIMD_I32X4 = "wasm.simd.i32x4"
_SCHEDULE_SIMD_F32X4 = "wasm.simd.f32x4"
_SCHEDULE_SIMD_I64X2 = "wasm.simd.i64x2"
_SCHEDULE_SIMD_F64X2 = "wasm.simd.f64x2"
_SCHEDULE_MEMORY_LOAD = "wasm.memory.load"
_SCHEDULE_MEMORY_STORE = "wasm.memory.store"
_SCHEDULE_CONTROL = "wasm.control"

_I32_ALT = (RegClassAlt(_REG_I32),)
_I64_ALT = (RegClassAlt(_REG_I64),)
_F32_ALT = (RegClassAlt(_REG_F32),)
_F64_ALT = (RegClassAlt(_REG_F64),)
_V128_ALT = (RegClassAlt(_REG_V128),)


def _asm(
    *,
    results: tuple[str, ...] = (),
    operands: tuple[str, ...] = (),
    immediates: tuple[str, ...] = (),
) -> tuple[AsmForm, ...]:
    return (
        AsmForm(
            results=results,
            operands=operands,
            immediates=tuple(AsmImmediate(field_name) for field_name in immediates),
        ),
    )


def _i32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _I32_ALT)


def _i32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _I32_ALT)


def _i64_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _I64_ALT)


def _i64_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _I64_ALT)


def _i32_predicate(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.PREDICATE, _I32_ALT)


def _i32_resource(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.RESOURCE, _I32_ALT)


def _f32_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _F32_ALT)


def _f32_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _F32_ALT)


def _f64_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _F64_ALT)


def _f64_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _F64_ALT)


def _v128_result(field_name: str = "dst") -> Operand:
    return Operand(field_name, OperandRole.RESULT, _V128_ALT)


def _v128_operand(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.OPERAND, _V128_ALT)


def _v128_predicate(field_name: str) -> Operand:
    return Operand(field_name, OperandRole.PREDICATE, _V128_ALT)


_I32_VALUE_IMMEDIATE = Immediate(
    "i32_value",
    ImmediateKind.SIGNED,
    bit_width=32,
    signed_min=-(2**31),
    unsigned_max=(2**32) - 1,
)

_I64_VALUE_IMMEDIATE = Immediate(
    "i64_value",
    ImmediateKind.SIGNED,
    bit_width=64,
    signed_min=-(2**63),
    unsigned_max=(2**63) - 1,
)

_V128_LO_IMMEDIATE = Immediate(
    "lo64",
    ImmediateKind.UNSIGNED,
    bit_width=64,
    unsigned_max=(2**64) - 1,
)

_V128_HI_IMMEDIATE = Immediate(
    "hi64",
    ImmediateKind.UNSIGNED,
    bit_width=64,
    unsigned_max=(2**64) - 1,
)

_LANE_I8X16_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=4,
    unsigned_max=15,
)

_LANE_I16X8_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=3,
    unsigned_max=7,
)

_LANE_I32X4_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=2,
    unsigned_max=3,
)

_LANE_I64X2_IMMEDIATE = Immediate(
    "lane",
    ImmediateKind.UNSIGNED,
    bit_width=1,
    unsigned_max=1,
)

_SHUFFLE_BYTE_IMMEDIATES = tuple(
    Immediate(
        f"lane{i}",
        ImmediateKind.UNSIGNED,
        bit_width=5,
        unsigned_max=31,
    )
    for i in range(16)
)

_MEMORY_OFFSET_IMMEDIATE = Immediate(
    "offset",
    ImmediateKind.UNSIGNED,
    flags=(ImmediateFlag.DEFAULT_VALUE,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
    default_value=0,
)

_OP_BR = 0x0C
_OP_BR_IF = 0x0D
_OP_RETURN = 0x0F
_OP_SELECT = 0x1B
_OP_I32_LOAD = 0x28
_OP_I64_LOAD = 0x29
_OP_F32_LOAD = 0x2A
_OP_F64_LOAD = 0x2B
_OP_I32_LOAD8_U = 0x2D
_OP_I32_LOAD16_U = 0x2F
_OP_I32_STORE = 0x36
_OP_I64_STORE = 0x37
_OP_F32_STORE = 0x38
_OP_F64_STORE = 0x39
_OP_I32_STORE8 = 0x3A
_OP_I32_STORE16 = 0x3B
_OP_I32_CONST = 0x41
_OP_I64_CONST = 0x42
_OP_F32_CONST = 0x43
_OP_F64_CONST = 0x44
_OP_I32_EQZ = 0x45
_OP_I32_EQ = 0x46
_OP_I32_NE = 0x47
_OP_I32_LT_S = 0x48
_OP_I32_LT_U = 0x49
_OP_I32_GT_S = 0x4A
_OP_I32_GT_U = 0x4B
_OP_I32_LE_S = 0x4C
_OP_I32_LE_U = 0x4D
_OP_I32_GE_S = 0x4E
_OP_I32_GE_U = 0x4F
_OP_I64_EQ = 0x51
_OP_I64_NE = 0x52
_OP_I64_LT_S = 0x53
_OP_I64_LT_U = 0x54
_OP_I64_GT_S = 0x55
_OP_I64_GT_U = 0x56
_OP_I64_LE_S = 0x57
_OP_I64_LE_U = 0x58
_OP_I64_GE_S = 0x59
_OP_I64_GE_U = 0x5A
_OP_I32_CLZ = 0x67
_OP_I32_CTZ = 0x68
_OP_I32_POPCNT = 0x69
_OP_I32_ADD = 0x6A
_OP_I32_SUB = 0x6B
_OP_I32_MUL = 0x6C
_OP_I32_DIV_S = 0x6D
_OP_I32_DIV_U = 0x6E
_OP_I32_REM_S = 0x6F
_OP_I32_REM_U = 0x70
_OP_I32_AND = 0x71
_OP_I32_OR = 0x72
_OP_I32_XOR = 0x73
_OP_I32_SHL = 0x74
_OP_I32_SHR_S = 0x75
_OP_I32_SHR_U = 0x76
_OP_I32_ROTL = 0x77
_OP_I32_ROTR = 0x78
_OP_I64_CLZ = 0x79
_OP_I64_CTZ = 0x7A
_OP_I64_POPCNT = 0x7B
_OP_I64_ADD = 0x7C
_OP_I64_SUB = 0x7D
_OP_I64_MUL = 0x7E
_OP_I64_DIV_S = 0x7F
_OP_I64_DIV_U = 0x80
_OP_I64_REM_S = 0x81
_OP_I64_REM_U = 0x82
_OP_I64_AND = 0x83
_OP_I64_OR = 0x84
_OP_I64_XOR = 0x85
_OP_I64_SHL = 0x86
_OP_I64_SHR_S = 0x87
_OP_I64_SHR_U = 0x88
_OP_I64_ROTL = 0x89
_OP_I64_ROTR = 0x8A
_OP_I32_WRAP_I64 = 0xA7
_OP_I32_TRUNC_F32_S = 0xA8
_OP_I32_TRUNC_F32_U = 0xA9
_OP_I32_TRUNC_F64_S = 0xAA
_OP_I32_TRUNC_F64_U = 0xAB
_OP_I64_EXTEND_I32_S = 0xAC
_OP_I64_EXTEND_I32_U = 0xAD
_OP_I64_TRUNC_F32_S = 0xAE
_OP_I64_TRUNC_F32_U = 0xAF
_OP_I64_TRUNC_F64_S = 0xB0
_OP_I64_TRUNC_F64_U = 0xB1
_OP_F32_CONVERT_I32_S = 0xB2
_OP_F32_CONVERT_I32_U = 0xB3
_OP_F32_CONVERT_I64_S = 0xB4
_OP_F32_CONVERT_I64_U = 0xB5
_OP_F32_DEMOTE_F64 = 0xB6
_OP_F64_CONVERT_I32_S = 0xB7
_OP_F64_CONVERT_I32_U = 0xB8
_OP_F64_CONVERT_I64_S = 0xB9
_OP_F64_CONVERT_I64_U = 0xBA
_OP_F64_PROMOTE_F32 = 0xBB
_OP_I32_REINTERPRET_F32 = 0xBC
_OP_I64_REINTERPRET_F64 = 0xBD
_OP_F32_REINTERPRET_I32 = 0xBE
_OP_F64_REINTERPRET_I64 = 0xBF
_OP_I32_EXTEND8_S = 0xC0
_OP_I32_EXTEND16_S = 0xC1
_OP_SIMD_PREFIX = 0xFD


def _simd_encoding_id(subopcode: int) -> int:
    return (_OP_SIMD_PREFIX << 8) | subopcode


_OP_V128_CONST = _simd_encoding_id(0x0C)
_OP_I8X16_SHUFFLE = _simd_encoding_id(0x0D)
_OP_I8X16_SWIZZLE = _simd_encoding_id(0x0E)
_OP_I8X16_SPLAT = _simd_encoding_id(0x0F)
_OP_I16X8_SPLAT = _simd_encoding_id(0x10)
_OP_I32X4_SPLAT = _simd_encoding_id(0x11)
_OP_I64X2_SPLAT = _simd_encoding_id(0x12)
_OP_F32X4_SPLAT = _simd_encoding_id(0x13)
_OP_F64X2_SPLAT = _simd_encoding_id(0x14)
_OP_I8X16_EXTRACT_LANE_U = _simd_encoding_id(0x16)
_OP_I8X16_REPLACE_LANE = _simd_encoding_id(0x17)
_OP_I16X8_EXTRACT_LANE_U = _simd_encoding_id(0x19)
_OP_I16X8_REPLACE_LANE = _simd_encoding_id(0x1A)
_OP_I32X4_EXTRACT_LANE = _simd_encoding_id(0x1B)
_OP_I32X4_REPLACE_LANE = _simd_encoding_id(0x1C)
_OP_I64X2_EXTRACT_LANE = _simd_encoding_id(0x1D)
_OP_I64X2_REPLACE_LANE = _simd_encoding_id(0x1E)
_OP_F32X4_EXTRACT_LANE = _simd_encoding_id(0x1F)
_OP_F32X4_REPLACE_LANE = _simd_encoding_id(0x20)
_OP_F64X2_EXTRACT_LANE = _simd_encoding_id(0x21)
_OP_F64X2_REPLACE_LANE = _simd_encoding_id(0x22)
_OP_V128_NOT = _simd_encoding_id(0x4D)
_OP_V128_AND = _simd_encoding_id(0x4E)
_OP_V128_OR = _simd_encoding_id(0x50)
_OP_V128_XOR = _simd_encoding_id(0x51)
_OP_V128_BITSELECT = _simd_encoding_id(0x52)
_OP_I16X8_EXTMUL_LOW_I8X16_U = _simd_encoding_id(0x9E)
_OP_I16X8_EXTMUL_HIGH_I8X16_U = _simd_encoding_id(0x9F)


@dataclass(frozen=True)
class WasmIntegerArithmeticInstruction:
    """One direct SIMD128 instruction in the lanewise integer family."""

    shape: str
    element_bit_count: int
    operation: str
    semantic: str
    subopcode: int
    arity: int


@dataclass(frozen=True)
class WasmSimdCompareInstruction:
    """One native SIMD128 comparison over a physical lane family."""

    shape: str
    element: str
    element_bit_count: int
    predicate: str
    operation: str
    subopcode: int
    floating: bool = False


_INTEGER_COMPARE_OPERATIONS = (
    ("eq", "eq"),
    ("ne", "ne"),
    ("slt", "lt_s"),
    ("ult", "lt_u"),
    ("sgt", "gt_s"),
    ("ugt", "gt_u"),
    ("sle", "le_s"),
    ("ule", "le_u"),
    ("sge", "ge_s"),
    ("uge", "ge_u"),
)
_FLOAT_COMPARE_OPERATIONS = (
    ("oeq", "eq"),
    ("une", "ne"),
    ("olt", "lt"),
    ("ogt", "gt"),
    ("ole", "le"),
    ("oge", "ge"),
)
_FLOAT_UNARY_OPERATIONS = (
    ("abs", "abs"),
    ("neg", "neg"),
    ("ceil", "ceil"),
    ("floor", "floor"),
    ("trunc", "trunc"),
    ("nearest", "round_even"),
    ("sqrt", "sqrt"),
)
_FLOAT_BINARY_OPERATIONS = (
    ("add", "add"),
    ("sub", "sub"),
    ("mul", "mul"),
    ("div", "div"),
    ("min", "minimum"),
    ("max", "maximum"),
    ("copysign", "copysign"),
)

# The complete native SIMD128 comparison matrix. The i64x2 ISA family omits
# unsigned relations; source contracts compose those by biasing the sign bit.
WASM_SIMD_COMPARE_INSTRUCTIONS = (
    *(
        WasmSimdCompareInstruction(
            shape,
            element,
            element_bit_count,
            predicate,
            operation,
            base_subopcode + operation_index,
        )
        for shape, element, element_bit_count, base_subopcode in (
            ("i8x16", "i8", 8, 0x23),
            ("i16x8", "i16", 16, 0x2D),
            ("i32x4", "i32", 32, 0x37),
        )
        for operation_index, (predicate, operation) in enumerate(
            _INTEGER_COMPARE_OPERATIONS
        )
    ),
    *(
        WasmSimdCompareInstruction("i64x2", "i64", 64, predicate, operation, subopcode)
        for predicate, operation, subopcode in (
            ("eq", "eq", 0xD6),
            ("ne", "ne", 0xD7),
            ("slt", "lt_s", 0xD8),
            ("sgt", "gt_s", 0xD9),
            ("sle", "le_s", 0xDA),
            ("sge", "ge_s", 0xDB),
        )
    ),
    *(
        WasmSimdCompareInstruction(
            shape,
            element,
            element_bit_count,
            predicate,
            operation,
            base_subopcode + operation_index,
            floating=True,
        )
        for shape, element, element_bit_count, base_subopcode in (
            ("f32x4", "f32", 32, 0x41),
            ("f64x2", "f64", 64, 0x47),
        )
        for operation_index, (predicate, operation) in enumerate(
            _FLOAT_COMPARE_OPERATIONS
        )
    ),
)


@dataclass(frozen=True)
class WasmIntegerExtensionInstruction:
    """One direct SIMD128 integer lane-extension instruction."""

    result_shape: str
    result_bit_count: int
    source_shape: str
    source_bit_count: int
    half: str
    signedness: str
    subopcode: int


@dataclass(frozen=True)
class WasmIntegerNarrowingInstruction:
    """One direct SIMD128 saturating integer lane-narrowing instruction."""

    result_shape: str
    source_shape: str
    signedness: str
    subopcode: int


# Direct SIMD128 cells. Source contracts consume this same table and add compact
# recipes for the five absent cells: i8 multiplication and i64 extrema.
WASM_INTEGER_ARITHMETIC_INSTRUCTIONS = (
    WasmIntegerArithmeticInstruction("i8x16", 8, "abs", "abs", 0x60, 1),
    WasmIntegerArithmeticInstruction("i8x16", 8, "neg", "neg", 0x61, 1),
    WasmIntegerArithmeticInstruction("i8x16", 8, "add", "add", 0x6E, 2),
    WasmIntegerArithmeticInstruction("i8x16", 8, "sub", "sub", 0x71, 2),
    WasmIntegerArithmeticInstruction("i8x16", 8, "min_s", "min.signed", 0x76, 2),
    WasmIntegerArithmeticInstruction("i8x16", 8, "min_u", "min.unsigned", 0x77, 2),
    WasmIntegerArithmeticInstruction("i8x16", 8, "max_s", "max.signed", 0x78, 2),
    WasmIntegerArithmeticInstruction("i8x16", 8, "max_u", "max.unsigned", 0x79, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "abs", "abs", 0x80, 1),
    WasmIntegerArithmeticInstruction("i16x8", 16, "neg", "neg", 0x81, 1),
    WasmIntegerArithmeticInstruction("i16x8", 16, "add", "add", 0x8E, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "sub", "sub", 0x91, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "mul", "mul", 0x95, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "min_s", "min.signed", 0x96, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "min_u", "min.unsigned", 0x97, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "max_s", "max.signed", 0x98, 2),
    WasmIntegerArithmeticInstruction("i16x8", 16, "max_u", "max.unsigned", 0x99, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "abs", "abs", 0xA0, 1),
    WasmIntegerArithmeticInstruction("i32x4", 32, "neg", "neg", 0xA1, 1),
    WasmIntegerArithmeticInstruction("i32x4", 32, "add", "add", 0xAE, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "sub", "sub", 0xB1, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "mul", "mul", 0xB5, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "min_s", "min.signed", 0xB6, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "min_u", "min.unsigned", 0xB7, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "max_s", "max.signed", 0xB8, 2),
    WasmIntegerArithmeticInstruction("i32x4", 32, "max_u", "max.unsigned", 0xB9, 2),
    WasmIntegerArithmeticInstruction("i64x2", 64, "abs", "abs", 0xC0, 1),
    WasmIntegerArithmeticInstruction("i64x2", 64, "neg", "neg", 0xC1, 1),
    WasmIntegerArithmeticInstruction("i64x2", 64, "add", "add", 0xCE, 2),
    WasmIntegerArithmeticInstruction("i64x2", 64, "sub", "sub", 0xD1, 2),
    WasmIntegerArithmeticInstruction("i64x2", 64, "mul", "mul", 0xD5, 2),
)

# Integer lane extension is a complete 3 widths x 2 halves x 2 signedness
# family. Source contracts consume the low-half cells directly and compose them
# for extensions spanning more than one physical lane width.
WASM_INTEGER_EXTENSION_INSTRUCTIONS = tuple(
    WasmIntegerExtensionInstruction(
        result_shape,
        result_bit_count,
        source_shape,
        source_bit_count,
        half,
        signedness,
        subopcode_base + half_offset + signedness_offset,
    )
    for (
        result_shape,
        result_bit_count,
        source_shape,
        source_bit_count,
        subopcode_base,
    ) in (
        ("i16x8", 16, "i8x16", 8, 0x87),
        ("i32x4", 32, "i16x8", 16, 0xA7),
        ("i64x2", 64, "i32x4", 32, 0xC7),
    )
    for half, half_offset in (("low", 0), ("high", 1))
    for signedness, signedness_offset in (("s", 0), ("u", 2))
)

# Saturating integer lane narrowing is a complete 2 widths x 2 signedness
# family. Float-carrier packing consumes the unsigned cells because every
# exact destination payload is nonnegative and representable.
WASM_INTEGER_NARROWING_INSTRUCTIONS = tuple(
    WasmIntegerNarrowingInstruction(
        result_shape,
        source_shape,
        signedness,
        subopcode_base + signedness_offset,
    )
    for result_shape, source_shape, subopcode_base in (
        ("i8x16", "i16x8", 0x65),
        ("i16x8", "i32x4", 0x85),
    )
    for signedness, signedness_offset in (("s", 0), ("u", 1))
)

_TARGET_BLOCK_IMMEDIATE = Immediate(
    "target_block",
    ImmediateKind.ORDINAL,
    flags=(ImmediateFlag.SYMBOLIC,),
    bit_width=32,
    unsigned_max=(2**32) - 1,
)

_CONTROL_EFFECT = Effect(
    EffectKind.CONTROL,
    flags=(EffectFlag.ORDERED,),
)


def _scalar_binary_descriptor(
    type_name: str,
    operation: str,
    semantic_tag: str,
    encoding_id: int,
    *,
    comparison: bool = False,
) -> Descriptor:
    register_class = _REG_I32 if type_name == "i32" else _REG_I64
    result_class = _REG_I32 if comparison else register_class
    return Descriptor(
        key=f"wasm.{type_name}.{operation}",
        mnemonic=f"{type_name}.{operation}",
        semantic_tag=semantic_tag,
        encoding_id=encoding_id,
        operands=(
            Operand("dst", OperandRole.RESULT, (RegClassAlt(result_class),)),
            Operand("lhs", OperandRole.OPERAND, (RegClassAlt(register_class),)),
            Operand("rhs", OperandRole.OPERAND, (RegClassAlt(register_class),)),
        ),
        asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
        schedule_class=_SCHEDULE_SCALAR_I32
        if type_name == "i32"
        else _SCHEDULE_SCALAR_I64,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _scalar_unary_descriptor(
    type_name: str, operation: str, semantic: str, encoding_id: int
) -> Descriptor:
    register_class = _REG_I32 if type_name == "i32" else _REG_I64
    return Descriptor(
        key=f"wasm.{type_name}.{operation}",
        mnemonic=f"{type_name}.{operation}",
        semantic_tag=f"integer.{semantic}.{type_name}",
        encoding_id=encoding_id,
        operands=(
            Operand("dst", OperandRole.RESULT, (RegClassAlt(register_class),)),
            Operand("input", OperandRole.OPERAND, (RegClassAlt(register_class),)),
        ),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=_SCHEDULE_SCALAR_I32
        if type_name == "i32"
        else _SCHEDULE_SCALAR_I64,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_unary_descriptor(
    type_name: str, operation: str, semantic: str, encoding_id: int
) -> Descriptor:
    result = _f32_result() if type_name == "f32" else _f64_result()
    operand = _f32_operand("input") if type_name == "f32" else _f64_operand("input")
    return Descriptor(
        key=f"wasm.{type_name}.{operation}",
        mnemonic=f"{type_name}.{operation}",
        semantic_tag=f"float.{semantic}.{type_name}",
        encoding_id=encoding_id,
        operands=(result, operand),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=(
            _SCHEDULE_SCALAR_F32 if type_name == "f32" else _SCHEDULE_SCALAR_F64
        ),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_binary_descriptor(
    type_name: str,
    operation: str,
    semantic: str,
    encoding_id: int,
    *,
    comparison: bool = False,
) -> Descriptor:
    result = (
        _i32_result()
        if comparison
        else (_f32_result() if type_name == "f32" else _f64_result())
    )
    lhs = _f32_operand("lhs") if type_name == "f32" else _f64_operand("lhs")
    rhs = _f32_operand("rhs") if type_name == "f32" else _f64_operand("rhs")
    return Descriptor(
        key=f"wasm.{type_name}.{operation}",
        mnemonic=f"{type_name}.{operation}",
        semantic_tag=f"float.{semantic}.{type_name}",
        encoding_id=encoding_id,
        operands=(result, lhs, rhs),
        asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
        schedule_class=(
            _SCHEDULE_SCALAR_F32 if type_name == "f32" else _SCHEDULE_SCALAR_F64
        ),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_simd_unary_descriptor(
    shape: str,
    schedule_class: str,
    operation: str,
    semantic: str,
    encoding_id: int,
) -> Descriptor:
    return Descriptor(
        key=f"wasm.{shape}.{operation}",
        mnemonic=f"{shape}.{operation}",
        semantic_tag=f"vector.{semantic}.{shape}",
        encoding_id=encoding_id,
        operands=(_v128_result(), _v128_operand("input")),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


# Inputs and results occupy the low lanes. Only conversions with an F64
# operand or result have two active lanes.
WASM_VECTOR_FLOAT_CONVERSIONS = {
    (source, result): _float_simd_unary_descriptor(
        shape, schedule, operation, f"convert.{source}", _simd_encoding_id(subopcode)
    )
    for result, shape, schedule, forms in (
        (
            "f32",
            "f32x4",
            _SCHEDULE_SIMD_F32X4,
            (
                ("si32", "convert_i32x4_s", 0xFA),
                ("ui32", "convert_i32x4_u", 0xFB),
                ("f64", "demote_f64x2_zero", 0x5E),
            ),
        ),
        (
            "f64",
            "f64x2",
            _SCHEDULE_SIMD_F64X2,
            (
                ("si32", "convert_low_i32x4_s", 0xFE),
                ("ui32", "convert_low_i32x4_u", 0xFF),
                ("f32", "promote_low_f32x4", 0x5F),
            ),
        ),
    )
    for source, operation, subopcode in forms
}


def _float_simd_binary_descriptor(
    shape: str,
    schedule_class: str,
    operation: str,
    semantic: str,
    encoding_id: int,
) -> Descriptor:
    return Descriptor(
        key=f"wasm.{shape}.{operation}",
        mnemonic=f"{shape}.{operation}",
        semantic_tag=f"vector.{semantic}.{shape}",
        encoding_id=encoding_id,
        operands=(_v128_result(), _v128_operand("lhs"), _v128_operand("rhs")),
        asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _integer_simd_arithmetic_descriptor(
    instruction: WasmIntegerArithmeticInstruction,
) -> Descriptor:
    operand_names = ("input",) if instruction.arity == 1 else ("lhs", "rhs")
    return Descriptor(
        key=f"wasm.{instruction.shape}.{instruction.operation}",
        mnemonic=f"{instruction.shape}.{instruction.operation}",
        semantic_tag=(f"vector.{instruction.semantic}.{instruction.shape}"),
        encoding_id=_simd_encoding_id(instruction.subopcode),
        operands=(
            _v128_result(),
            *(_v128_operand(name) for name in operand_names),
        ),
        asm_forms=_asm(results=("dst",), operands=operand_names),
        schedule_class=(
            _SCHEDULE_SIMD_I64X2
            if instruction.element_bit_count == 64
            else _SCHEDULE_SIMD_I32X4
        ),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _simd_compare_descriptor(
    instruction: WasmSimdCompareInstruction,
) -> Descriptor:
    if instruction.floating:
        schedule_class = (
            _SCHEDULE_SIMD_F32X4
            if instruction.element_bit_count == 32
            else _SCHEDULE_SIMD_F64X2
        )
    else:
        schedule_class = (
            _SCHEDULE_SIMD_I64X2
            if instruction.element_bit_count == 64
            else _SCHEDULE_SIMD_I32X4
        )
    return Descriptor(
        key=f"wasm.{instruction.shape}.{instruction.operation}",
        mnemonic=f"{instruction.shape}.{instruction.operation}",
        semantic_tag=f"vector.cmp.{instruction.predicate}.{instruction.shape}",
        encoding_id=_simd_encoding_id(instruction.subopcode),
        operands=(_v128_result(), _v128_operand("lhs"), _v128_operand("rhs")),
        asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _integer_simd_extension_descriptor(
    instruction: WasmIntegerExtensionInstruction,
) -> Descriptor:
    semantic_signedness = "signed" if instruction.signedness == "s" else "unsigned"
    return Descriptor(
        key=(
            f"wasm.{instruction.result_shape}.extend_{instruction.half}_"
            f"{instruction.source_shape}_{instruction.signedness}"
        ),
        mnemonic=(
            f"{instruction.result_shape}.extend_{instruction.half}_"
            f"{instruction.source_shape}_{instruction.signedness}"
        ),
        semantic_tag=(
            f"vector.extend.{semantic_signedness}.{instruction.half}."
            f"{instruction.source_shape}.{instruction.result_shape}"
        ),
        encoding_id=_simd_encoding_id(instruction.subopcode),
        operands=(_v128_result(), _v128_operand("input")),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=(
            _SCHEDULE_SIMD_I64X2
            if instruction.result_bit_count == 64
            else _SCHEDULE_SIMD_I32X4
        ),
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _integer_simd_narrowing_descriptor(
    instruction: WasmIntegerNarrowingInstruction,
) -> Descriptor:
    semantic_signedness = "signed" if instruction.signedness == "s" else "unsigned"
    return Descriptor(
        key=(
            f"wasm.{instruction.result_shape}.narrow_"
            f"{instruction.source_shape}_{instruction.signedness}"
        ),
        mnemonic=(
            f"{instruction.result_shape}.narrow_"
            f"{instruction.source_shape}_{instruction.signedness}"
        ),
        semantic_tag=(
            f"vector.narrow.{semantic_signedness}."
            f"{instruction.source_shape}.{instruction.result_shape}"
        ),
        encoding_id=_simd_encoding_id(instruction.subopcode),
        operands=(
            _v128_result(),
            _v128_operand("low"),
            _v128_operand("high"),
        ),
        asm_forms=_asm(results=("dst",), operands=("low", "high")),
        schedule_class=_SCHEDULE_SIMD_I32X4,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _integer_to_float_descriptor(
    integer_type: str,
    float_type: str,
    signedness: str,
    encoding_id: int,
) -> Descriptor:
    integer_operand = (
        _i32_operand("input") if integer_type == "i32" else _i64_operand("input")
    )
    if float_type == "f32":
        result = _f32_result()
        schedule_class = _SCHEDULE_SCALAR_F32
    else:
        result = _f64_result()
        schedule_class = _SCHEDULE_SCALAR_F64
    semantic_signedness = "signed" if signedness == "s" else "unsigned"
    semantic_integer_type = (
        integer_type if signedness == "s" else f"u{integer_type[1:]}"
    )
    return Descriptor(
        key=f"wasm.{float_type}.convert_{integer_type}_{signedness}",
        mnemonic=f"{float_type}.convert_{integer_type}_{signedness}",
        semantic_tag=(
            f"convert.{semantic_signedness}.{semantic_integer_type}.{float_type}"
        ),
        encoding_id=encoding_id,
        operands=(result, integer_operand),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_to_integer_descriptor(
    float_type: str,
    integer_type: str,
    signedness: str,
    encoding_id: int,
) -> Descriptor:
    float_operand = (
        _f32_operand("input") if float_type == "f32" else _f64_operand("input")
    )
    if integer_type == "i32":
        result = _i32_result()
        schedule_class = _SCHEDULE_SCALAR_I32
    else:
        result = _i64_result()
        schedule_class = _SCHEDULE_SCALAR_I64
    semantic_signedness = "signed" if signedness == "s" else "unsigned"
    semantic_integer_type = (
        integer_type if signedness == "s" else f"u{integer_type[1:]}"
    )
    return Descriptor(
        key=f"wasm.{integer_type}.trunc_{float_type}_{signedness}",
        mnemonic=f"{integer_type}.trunc_{float_type}_{signedness}",
        semantic_tag=(
            f"convert.{semantic_signedness}.{float_type}.{semantic_integer_type}"
        ),
        encoding_id=encoding_id,
        operands=(result, float_operand),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_width_descriptor(
    source_type: str,
    result_type: str,
    operation: str,
    encoding_id: int,
) -> Descriptor:
    source = _f32_operand("input") if source_type == "f32" else _f64_operand("input")
    if result_type == "f32":
        result = _f32_result()
        schedule_class = _SCHEDULE_SCALAR_F32
    else:
        result = _f64_result()
        schedule_class = _SCHEDULE_SCALAR_F64
    return Descriptor(
        key=f"wasm.{result_type}.{operation}_{source_type}",
        mnemonic=f"{result_type}.{operation}_{source_type}",
        semantic_tag=f"convert.float.{source_type}.{result_type}",
        encoding_id=encoding_id,
        operands=(result, source),
        asm_forms=_asm(results=("dst",), operands=("input",)),
        schedule_class=schedule_class,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _memory_descriptors(
    type_name: str,
    register_class: str,
    width_bits: int,
    load_opcode: int,
    store_opcode: int,
    *,
    load_suffix: str = "",
    store_suffix: str = "",
    store_lane: Immediate | None = None,
) -> tuple[Descriptor, Descriptor]:
    store_immediates = (
        (store_lane, _MEMORY_OFFSET_IMMEDIATE)
        if store_lane is not None
        else (_MEMORY_OFFSET_IMMEDIATE,)
    )
    return (
        Descriptor(
            key=f"wasm.{type_name}.load{load_suffix}",
            mnemonic=f"{type_name}.load{load_suffix}",
            semantic_tag=f"memory.load{load_suffix}.{type_name}",
            encoding_format_id=WasmEncodingFormat.MEMARG,
            encoding_id=load_opcode,
            operands=(
                Operand("dst", OperandRole.RESULT, (RegClassAlt(register_class),)),
                _i32_resource("address"),
            ),
            immediates=(_MEMORY_OFFSET_IMMEDIATE,),
            asm_forms=_asm(
                results=("dst",), operands=("address",), immediates=("offset",)
            ),
            effects=(
                Effect(
                    EffectKind.READ,
                    memory_space=MemorySpace.WASM_MEMORY,
                    flags=(EffectFlag.DEPENDENCY,),
                    width_bits=width_bits,
                ),
            ),
            schedule_class=_SCHEDULE_MEMORY_LOAD,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
        Descriptor(
            key=f"wasm.{type_name}.store{store_suffix}",
            mnemonic=f"{type_name}.store{store_suffix}",
            semantic_tag=f"memory.store{store_suffix}.{type_name}",
            encoding_format_id=(
                WasmEncodingFormat.LANE_MEMARG
                if store_lane is not None
                else WasmEncodingFormat.MEMARG
            ),
            encoding_id=store_opcode,
            operands=(
                _i32_resource("address"),
                Operand("value", OperandRole.OPERAND, (RegClassAlt(register_class),)),
            ),
            immediates=store_immediates,
            asm_forms=_asm(
                operands=("address", "value"),
                immediates=tuple(field.field_name for field in store_immediates),
            ),
            effects=(
                Effect(
                    EffectKind.WRITE,
                    memory_space=MemorySpace.WASM_MEMORY,
                    flags=(EffectFlag.DEPENDENCY,),
                    width_bits=width_bits,
                ),
            ),
            schedule_class=_SCHEDULE_MEMORY_STORE,
            flags=(DescriptorFlag.SIDE_EFFECTING,),
        ),
    )


# A partial result occupies the low bits of its v128 register. Inactive
# bits can be copies or zeros. Each access touches exactly width_bits.
WASM_VECTOR_TRANSFERS = {
    width_bits: _memory_descriptors(
        "v128",
        _REG_V128,
        width_bits,
        _simd_encoding_id(load),
        _simd_encoding_id(store),
        load_suffix=suffix,
        store_suffix=f"{width_bits}_lane" if lane is not None else "",
        store_lane=lane,
    )
    for width_bits, suffix, load, store, lane in (
        (128, "", 0x00, 0x0B, None),
        (64, "64_zero", 0x5D, 0x5B, _LANE_I64X2_IMMEDIATE),
        (32, "32_zero", 0x5C, 0x5A, _LANE_I32X4_IMMEDIATE),
        (16, "16_splat", 0x08, 0x59, _LANE_I16X8_IMMEDIATE),
        (8, "8_splat", 0x07, 0x58, _LANE_I8X16_IMMEDIATE),
    )
}


def _select_descriptor(
    type_name: str, register_class: str, schedule: str
) -> Descriptor:
    category = {"i": "integer", "f": "float", "v": "vector"}[type_name[0]]
    return Descriptor(
        key=f"wasm.{type_name}.select",
        mnemonic=f"{type_name}.select",
        semantic_tag=f"{category}.select.{type_name}",
        encoding_id=_OP_SELECT,
        operands=(
            Operand("dst", OperandRole.RESULT, (RegClassAlt(register_class),)),
            Operand("true_value", OperandRole.OPERAND, (RegClassAlt(register_class),)),
            Operand("false_value", OperandRole.OPERAND, (RegClassAlt(register_class),)),
            _i32_operand("condition"),
        ),
        asm_forms=_asm(
            results=("dst",), operands=("true_value", "false_value", "condition")
        ),
        schedule_class=schedule,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _float_const_descriptor(
    type_name: str, result: Operand, bit_width: int, encoding_id: int
) -> Descriptor:
    return Descriptor(
        key=f"wasm.{type_name}.const",
        mnemonic=f"{type_name}.const",
        semantic_tag=f"float.const.{type_name}",
        encoding_format_id=WasmEncodingFormat.F32
        if bit_width == 32
        else WasmEncodingFormat.F64,
        encoding_id=encoding_id,
        operands=(result,),
        op_kind=DescriptorOpKind.CONST,
        immediates=(
            Immediate(
                "bits",
                ImmediateKind.UNSIGNED,
                bit_width=bit_width,
                unsigned_max=(1 << bit_width) - 1,
            ),
        ),
        asm_forms=_asm(results=("dst",), immediates=("bits",)),
        schedule_class=_SCHEDULE_CONST,
        flags=(DescriptorFlag.DEAD_REMOVABLE,),
    )


def _lane_descriptors(
    type_name: str,
    result: Operand,
    value: Operand,
    lane: Immediate,
    schedule: str,
    splat: int,
    extract: int,
    insert: int,
    *,
    extract_suffix: str = "",
) -> tuple[Descriptor, ...]:
    return (
        Descriptor(
            key=f"wasm.{type_name}.splat",
            mnemonic=f"{type_name}.splat",
            semantic_tag=f"vector.splat.{type_name}",
            encoding_id=splat,
            operands=(_v128_result(), value),
            asm_forms=_asm(results=("dst",), operands=("value",)),
            schedule_class=schedule,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key=f"wasm.{type_name}.extract_lane{extract_suffix}",
            mnemonic=f"{type_name}.extract_lane{extract_suffix}",
            semantic_tag=f"vector.extract.{type_name}",
            encoding_format_id=WasmEncodingFormat.LANE_INDEX,
            encoding_id=extract,
            operands=(result, _v128_operand("source")),
            immediates=(lane,),
            asm_forms=_asm(
                results=("dst",), operands=("source",), immediates=("lane",)
            ),
            schedule_class=schedule,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key=f"wasm.{type_name}.replace_lane",
            mnemonic=f"{type_name}.replace_lane",
            semantic_tag=f"vector.insert.{type_name}",
            encoding_format_id=WasmEncodingFormat.LANE_INDEX,
            encoding_id=insert,
            operands=(_v128_result(), _v128_operand("dest"), value),
            immediates=(lane,),
            asm_forms=_asm(
                results=("dst",), operands=("dest", "value"), immediates=("lane",)
            ),
            schedule_class=schedule,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
    )


WASM_CORE_SIMD128_DESCRIPTOR_SET = DescriptorSet(
    key="wasm.core.simd128",
    encoding_formats=WasmEncodingFormat,
    inline_schedule_model_key="wasm.core.simd128",
    requires_structured_control_flow=True,
    target_key="wasm",
    feature_key="wasm.simd128.v1",
    c_header_path=Path("loom/src/loom/target/arch/wasm/descriptors.h"),
    c_source_path=Path("loom/src/loom/target/arch/wasm/descriptors.c"),
    header_guard="LOOM_TARGET_ARCH_WASM_DESCRIPTORS_H_",
    public_header="loom/target/arch/wasm/descriptors/descriptors.h",
    function_name="loom_wasm_core_simd128_descriptor_set",
    c_table_prefix="WasmCoreSimd128",
    c_enum_prefix="WASM_CORE_SIMD128",
    generator_version=1,
    reg_classes=tuple(
        RegClass(
            name,
            width,
            SpillSlotSpace.PRIVATE,
            class_id=class_id,
            flags=(RegClassFlag.VIRTUAL_ONLY,),
        )
        for class_id, name, width in (
            (0, _REG_I32, 32),
            (1, _REG_I64, 64),
            (2, _REG_F32, 32),
            (3, _REG_F64, 64),
            (4, _REG_V128, 128),
        )
    ),
    resources=(
        Resource(_RESOURCE_SCALAR, capacity_per_cycle=1, kind=ResourceKind.SCALAR_ALU),
        Resource(_RESOURCE_SIMD, capacity_per_cycle=1, kind=ResourceKind.VECTOR_ALU),
        Resource(_RESOURCE_LOAD, capacity_per_cycle=1, kind=ResourceKind.LOAD),
        Resource(_RESOURCE_STORE, capacity_per_cycle=1, kind=ResourceKind.STORE),
        Resource(_RESOURCE_CONTROL, capacity_per_cycle=1, kind=ResourceKind.CONTROL),
    ),
    schedule_classes=(
        ScheduleClass(
            _SCHEDULE_CONST,
            latency_kind=LatencyKind.EXACT,
            model_quality=ModelQuality.EXACT,
            instruction_classes=(InstructionClass.OTHER,),
        ),
        ScheduleClass(
            _SCHEDULE_SCALAR_I32,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SCALAR, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SCALAR_I64,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SCALAR, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SCALAR_F32,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SCALAR, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SIMD_I32X4,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SIMD, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        ScheduleClass(
            _SCHEDULE_SIMD_F32X4,
            latency_kind=LatencyKind.ESTIMATE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_SIMD, cycles=1, units=1),),
            model_quality=ModelQuality.ESTIMATED,
        ),
        *(
            ScheduleClass(
                key,
                latency_kind=LatencyKind.ESTIMATE,
                latency_cycles=1,
                issue_uses=(IssueUse(resource, cycles=1, units=1),),
                model_quality=ModelQuality.ESTIMATED,
            )
            for key, resource in (
                (_SCHEDULE_SCALAR_F64, _RESOURCE_SCALAR),
                (_SCHEDULE_SIMD_I64X2, _RESOURCE_SIMD),
                (_SCHEDULE_SIMD_F64X2, _RESOURCE_SIMD),
            )
        ),
        ScheduleClass(
            _SCHEDULE_MEMORY_LOAD,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_LOAD, cycles=1, units=1),),
            flags=(ScheduleClassFlag.MAY_LOAD,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_MEMORY_STORE,
            latency_kind=LatencyKind.VARIABLE,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_STORE, cycles=1, units=1),),
            flags=(ScheduleClassFlag.MAY_STORE,),
            model_quality=ModelQuality.FALLBACK,
        ),
        ScheduleClass(
            _SCHEDULE_CONTROL,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_RESOURCE_CONTROL, cycles=1, units=1),),
            flags=(ScheduleClassFlag.CONTROL,),
            model_quality=ModelQuality.EXACT,
        ),
    ),
    descriptors=(
        *(
            _select_descriptor(type_name, register_class, schedule)
            for type_name, register_class, schedule in (
                ("i32", _REG_I32, _SCHEDULE_SCALAR_I32),
                ("i64", _REG_I64, _SCHEDULE_SCALAR_I64),
                ("f32", _REG_F32, _SCHEDULE_SCALAR_F32),
                ("f64", _REG_F64, _SCHEDULE_SCALAR_F64),
                ("v128", _REG_V128, _SCHEDULE_SIMD_I32X4),
            )
        ),
        _float_const_descriptor("f32", _f32_result(), 32, _OP_F32_CONST),
        _float_const_descriptor("f64", _f64_result(), 64, _OP_F64_CONST),
        Descriptor(
            key="wasm.i32.const",
            mnemonic="i32.const",
            semantic_tag="integer.const.i32",
            encoding_format_id=WasmEncodingFormat.SLEB32,
            encoding_id=_OP_I32_CONST,
            operands=(_i32_result(),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_I32_VALUE_IMMEDIATE,),
            asm_forms=_asm(results=("dst",), immediates=("i32_value",)),
            schedule_class=_SCHEDULE_CONST,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.i64.const",
            mnemonic="i64.const",
            semantic_tag="integer.const.i64",
            encoding_format_id=WasmEncodingFormat.SLEB64,
            encoding_id=_OP_I64_CONST,
            operands=(_i64_result(),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_I64_VALUE_IMMEDIATE,),
            asm_forms=_asm(results=("dst",), immediates=("i64_value",)),
            schedule_class=_SCHEDULE_CONST,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        _scalar_unary_descriptor("i32", "eqz", "cmp.eqz", _OP_I32_EQZ),
        _scalar_unary_descriptor("i32", "extend8_s", "extend8.s", _OP_I32_EXTEND8_S),
        _scalar_unary_descriptor("i32", "extend16_s", "extend16.s", _OP_I32_EXTEND16_S),
        *(
            _scalar_binary_descriptor(
                "i32", operation, f"integer.{semantic}.i32", encoding
            )
            for operation, semantic, encoding in (
                ("add", "add", _OP_I32_ADD),
                ("sub", "sub", _OP_I32_SUB),
                ("mul", "mul", _OP_I32_MUL),
                ("div_s", "divs", _OP_I32_DIV_S),
                ("div_u", "divu", _OP_I32_DIV_U),
                ("rem_s", "rems", _OP_I32_REM_S),
                ("rem_u", "remu", _OP_I32_REM_U),
                ("and", "and", _OP_I32_AND),
                ("or", "or", _OP_I32_OR),
                ("xor", "xor", _OP_I32_XOR),
                ("shl", "shl", _OP_I32_SHL),
                ("shr_s", "shrs", _OP_I32_SHR_S),
                ("shr_u", "shru", _OP_I32_SHR_U),
                ("rotl", "rotl", _OP_I32_ROTL),
                ("rotr", "rotr", _OP_I32_ROTR),
            )
        ),
        *(
            _scalar_binary_descriptor(
                "i32", operation, f"integer.cmp.{semantic}", encoding, comparison=True
            )
            for operation, semantic, encoding in (
                ("eq", "eq.i32", _OP_I32_EQ),
                ("ne", "ne.i32", _OP_I32_NE),
                ("lt_s", "lt.s32", _OP_I32_LT_S),
                ("lt_u", "lt.u32", _OP_I32_LT_U),
                ("gt_s", "gt.s32", _OP_I32_GT_S),
                ("gt_u", "gt.u32", _OP_I32_GT_U),
                ("le_s", "le.s32", _OP_I32_LE_S),
                ("le_u", "le.u32", _OP_I32_LE_U),
                ("ge_s", "ge.s32", _OP_I32_GE_S),
                ("ge_u", "ge.u32", _OP_I32_GE_U),
            )
        ),
        *(
            _scalar_binary_descriptor(
                "i64", operation, f"integer.{semantic}.i64", encoding
            )
            for operation, semantic, encoding in (
                ("add", "add", _OP_I64_ADD),
                ("sub", "sub", _OP_I64_SUB),
                ("mul", "mul", _OP_I64_MUL),
                ("div_s", "divs", _OP_I64_DIV_S),
                ("div_u", "divu", _OP_I64_DIV_U),
                ("rem_s", "rems", _OP_I64_REM_S),
                ("rem_u", "remu", _OP_I64_REM_U),
                ("and", "and", _OP_I64_AND),
                ("or", "or", _OP_I64_OR),
                ("xor", "xor", _OP_I64_XOR),
                ("shl", "shl", _OP_I64_SHL),
                ("shr_s", "shrs", _OP_I64_SHR_S),
                ("shr_u", "shru", _OP_I64_SHR_U),
                ("rotl", "rotl", _OP_I64_ROTL),
                ("rotr", "rotr", _OP_I64_ROTR),
            )
        ),
        *(
            _scalar_binary_descriptor(
                "i64", operation, f"integer.cmp.{semantic}", encoding, comparison=True
            )
            for operation, semantic, encoding in (
                ("eq", "eq.i64", _OP_I64_EQ),
                ("ne", "ne.i64", _OP_I64_NE),
                ("lt_s", "lt.s64", _OP_I64_LT_S),
                ("lt_u", "lt.u64", _OP_I64_LT_U),
                ("gt_s", "gt.s64", _OP_I64_GT_S),
                ("gt_u", "gt.u64", _OP_I64_GT_U),
                ("le_s", "le.s64", _OP_I64_LE_S),
                ("le_u", "le.u64", _OP_I64_LE_U),
                ("ge_s", "ge.s64", _OP_I64_GE_S),
                ("ge_u", "ge.u64", _OP_I64_GE_U),
            )
        ),
        *(
            _scalar_unary_descriptor(type_name, operation, semantic, encoding)
            for type_name, encodings in (
                ("i32", (_OP_I32_CLZ, _OP_I32_CTZ, _OP_I32_POPCNT)),
                ("i64", (_OP_I64_CLZ, _OP_I64_CTZ, _OP_I64_POPCNT)),
            )
            for (operation, semantic), encoding in zip(
                (("clz", "ctlz"), ("ctz", "cttz"), ("popcnt", "ctpop")),
                encodings,
                strict=True,
            )
        ),
        *(
            _float_unary_descriptor(type_name, operation, semantic, base + offset)
            for type_name, base in (("f32", 0x8B), ("f64", 0x99))
            for offset, (operation, semantic) in enumerate(_FLOAT_UNARY_OPERATIONS)
        ),
        *(
            _float_binary_descriptor(type_name, operation, semantic, base + offset)
            for type_name, base in (("f32", 0x92), ("f64", 0xA0))
            for offset, (operation, semantic) in enumerate(_FLOAT_BINARY_OPERATIONS)
        ),
        *(
            _float_binary_descriptor(
                type_name,
                operation,
                f"cmp.{semantic}",
                base + offset,
                comparison=True,
            )
            for type_name, base in (("f32", 0x5B), ("f64", 0x61))
            for offset, (semantic, operation) in enumerate(_FLOAT_COMPARE_OPERATIONS)
        ),
        Descriptor(
            key="wasm.i32.reinterpret_f32",
            mnemonic="i32.reinterpret_f32",
            semantic_tag="bitcast.f32.i32",
            encoding_id=_OP_I32_REINTERPRET_F32,
            operands=(_i32_result(), _f32_operand("input")),
            asm_forms=_asm(results=("dst",), operands=("input",)),
            schedule_class=_SCHEDULE_SCALAR_I32,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.i32.wrap_i64",
            mnemonic="i32.wrap_i64",
            semantic_tag="integer.trunc.i64.i32",
            encoding_id=_OP_I32_WRAP_I64,
            operands=(_i32_result(), _i64_operand("input")),
            asm_forms=_asm(results=("dst",), operands=("input",)),
            schedule_class=_SCHEDULE_SCALAR_I32,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        *(
            _float_to_integer_descriptor(
                float_type, integer_type, signedness, encoding_id
            )
            for float_type, integer_type, signedness, encoding_id in (
                ("f32", "i32", "s", _OP_I32_TRUNC_F32_S),
                ("f32", "i32", "u", _OP_I32_TRUNC_F32_U),
                ("f64", "i32", "s", _OP_I32_TRUNC_F64_S),
                ("f64", "i32", "u", _OP_I32_TRUNC_F64_U),
                ("f32", "i64", "s", _OP_I64_TRUNC_F32_S),
                ("f32", "i64", "u", _OP_I64_TRUNC_F32_U),
                ("f64", "i64", "s", _OP_I64_TRUNC_F64_S),
                ("f64", "i64", "u", _OP_I64_TRUNC_F64_U),
            )
        ),
        *(
            Descriptor(
                key=f"wasm.i64.extend_i32_{signedness}",
                mnemonic=f"i64.extend_i32_{signedness}",
                semantic_tag=f"integer.ext{signedness}i.i32.i64",
                encoding_id=encoding,
                operands=(_i64_result(), _i32_operand("input")),
                asm_forms=_asm(results=("dst",), operands=("input",)),
                schedule_class=_SCHEDULE_SCALAR_I64,
                flags=(DescriptorFlag.DEAD_REMOVABLE,),
            )
            for signedness, encoding in (
                ("s", _OP_I64_EXTEND_I32_S),
                ("u", _OP_I64_EXTEND_I32_U),
            )
        ),
        *(
            _integer_to_float_descriptor(
                integer_type, float_type, signedness, encoding_id
            )
            for integer_type, float_type, signedness, encoding_id in (
                ("i32", "f32", "s", _OP_F32_CONVERT_I32_S),
                ("i32", "f32", "u", _OP_F32_CONVERT_I32_U),
                ("i64", "f32", "s", _OP_F32_CONVERT_I64_S),
                ("i64", "f32", "u", _OP_F32_CONVERT_I64_U),
                ("i32", "f64", "s", _OP_F64_CONVERT_I32_S),
                ("i32", "f64", "u", _OP_F64_CONVERT_I32_U),
                ("i64", "f64", "s", _OP_F64_CONVERT_I64_S),
                ("i64", "f64", "u", _OP_F64_CONVERT_I64_U),
            )
        ),
        _float_width_descriptor("f64", "f32", "demote", _OP_F32_DEMOTE_F64),
        _float_width_descriptor("f32", "f64", "promote", _OP_F64_PROMOTE_F32),
        Descriptor(
            key="wasm.i64.reinterpret_f64",
            mnemonic="i64.reinterpret_f64",
            semantic_tag="bitcast.f64.i64",
            encoding_id=_OP_I64_REINTERPRET_F64,
            operands=(_i64_result(), _f64_operand("input")),
            asm_forms=_asm(results=("dst",), operands=("input",)),
            schedule_class=_SCHEDULE_SCALAR_I64,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.f32.reinterpret_i32",
            mnemonic="f32.reinterpret_i32",
            semantic_tag="bitcast.i32.f32",
            encoding_id=_OP_F32_REINTERPRET_I32,
            operands=(_f32_result(), _i32_operand("input")),
            asm_forms=_asm(results=("dst",), operands=("input",)),
            schedule_class=_SCHEDULE_SCALAR_F32,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.f64.reinterpret_i64",
            mnemonic="f64.reinterpret_i64",
            semantic_tag="bitcast.i64.f64",
            encoding_id=_OP_F64_REINTERPRET_I64,
            operands=(_f64_result(), _i64_operand("input")),
            asm_forms=_asm(results=("dst",), operands=("input",)),
            schedule_class=_SCHEDULE_SCALAR_F64,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.v128.const",
            mnemonic="v128.const",
            semantic_tag="vector.const.v128",
            encoding_format_id=WasmEncodingFormat.V128,
            encoding_id=_OP_V128_CONST,
            operands=(_v128_result(),),
            op_kind=DescriptorOpKind.CONST,
            immediates=(_V128_LO_IMMEDIATE, _V128_HI_IMMEDIATE),
            asm_forms=_asm(results=("dst",), immediates=("lo64", "hi64")),
            schedule_class=_SCHEDULE_CONST,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.i8x16.shuffle",
            mnemonic="i8x16.shuffle",
            semantic_tag="vector.shuffle.i8x16",
            encoding_format_id=WasmEncodingFormat.SHUFFLE,
            encoding_id=_OP_I8X16_SHUFFLE,
            operands=(
                _v128_result(),
                _v128_operand("lhs"),
                _v128_operand("rhs"),
            ),
            immediates=_SHUFFLE_BYTE_IMMEDIATES,
            asm_forms=_asm(
                results=("dst",),
                operands=("lhs", "rhs"),
                immediates=tuple(
                    immediate.field_name for immediate in _SHUFFLE_BYTE_IMMEDIATES
                ),
            ),
            schedule_class=_SCHEDULE_SIMD_I32X4,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        Descriptor(
            key="wasm.i8x16.swizzle",
            mnemonic="i8x16.swizzle",
            semantic_tag="vector.swizzle.i8x16",
            encoding_id=_OP_I8X16_SWIZZLE,
            operands=(
                _v128_result(),
                _v128_operand("input"),
                _v128_operand("indices"),
            ),
            asm_forms=_asm(results=("dst",), operands=("input", "indices")),
            schedule_class=_SCHEDULE_SIMD_I32X4,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        *(
            Descriptor(
                key=f"wasm.{shape}.{operation}",
                mnemonic=f"{shape}.{operation}",
                semantic_tag=f"vector.{operation}.{shape}",
                encoding_id=_simd_encoding_id(base_opcode + opcode_offset),
                operands=(
                    _v128_result(),
                    _v128_operand("value"),
                    _i32_operand("count"),
                ),
                asm_forms=_asm(results=("dst",), operands=("value", "count")),
                schedule_class=schedule,
                flags=(DescriptorFlag.DEAD_REMOVABLE,),
            )
            for shape, base_opcode, schedule in (
                ("i8x16", 0x6B, _SCHEDULE_SIMD_I32X4),
                ("i16x8", 0x8B, _SCHEDULE_SIMD_I32X4),
                ("i32x4", 0xAB, _SCHEDULE_SIMD_I32X4),
                ("i64x2", 0xCB, _SCHEDULE_SIMD_I64X2),
            )
            for opcode_offset, operation in enumerate(("shl", "shr_s", "shr_u"))
        ),
        *_lane_descriptors(
            "i8x16",
            _i32_result(),
            _i32_operand("value"),
            _LANE_I8X16_IMMEDIATE,
            _SCHEDULE_SIMD_I32X4,
            _OP_I8X16_SPLAT,
            _OP_I8X16_EXTRACT_LANE_U,
            _OP_I8X16_REPLACE_LANE,
            extract_suffix="_u",
        ),
        *_lane_descriptors(
            "i16x8",
            _i32_result(),
            _i32_operand("value"),
            _LANE_I16X8_IMMEDIATE,
            _SCHEDULE_SIMD_I32X4,
            _OP_I16X8_SPLAT,
            _OP_I16X8_EXTRACT_LANE_U,
            _OP_I16X8_REPLACE_LANE,
            extract_suffix="_u",
        ),
        *_lane_descriptors(
            "i32x4",
            _i32_result(),
            _i32_operand("value"),
            _LANE_I32X4_IMMEDIATE,
            _SCHEDULE_SIMD_I32X4,
            _OP_I32X4_SPLAT,
            _OP_I32X4_EXTRACT_LANE,
            _OP_I32X4_REPLACE_LANE,
        ),
        *_lane_descriptors(
            "i64x2",
            _i64_result(),
            _i64_operand("value"),
            _LANE_I64X2_IMMEDIATE,
            _SCHEDULE_SIMD_I64X2,
            _OP_I64X2_SPLAT,
            _OP_I64X2_EXTRACT_LANE,
            _OP_I64X2_REPLACE_LANE,
        ),
        *_lane_descriptors(
            "f32x4",
            _f32_result(),
            _f32_operand("value"),
            _LANE_I32X4_IMMEDIATE,
            _SCHEDULE_SIMD_F32X4,
            _OP_F32X4_SPLAT,
            _OP_F32X4_EXTRACT_LANE,
            _OP_F32X4_REPLACE_LANE,
        ),
        *_lane_descriptors(
            "f64x2",
            _f64_result(),
            _f64_operand("value"),
            _LANE_I64X2_IMMEDIATE,
            _SCHEDULE_SIMD_F64X2,
            _OP_F64X2_SPLAT,
            _OP_F64X2_EXTRACT_LANE,
            _OP_F64X2_REPLACE_LANE,
        ),
        *(
            _simd_compare_descriptor(instruction)
            for instruction in WASM_SIMD_COMPARE_INSTRUCTIONS
        ),
        *(
            _integer_simd_arithmetic_descriptor(instruction)
            for instruction in WASM_INTEGER_ARITHMETIC_INSTRUCTIONS
        ),
        _integer_simd_arithmetic_descriptor(
            WasmIntegerArithmeticInstruction(
                "i32x4", 32, "dot_i16x8_s", "dot.signed.i16", 0xBA, 2
            )
        ),
        *(
            _integer_simd_extension_descriptor(instruction)
            for instruction in WASM_INTEGER_EXTENSION_INSTRUCTIONS
        ),
        *WASM_VECTOR_FLOAT_CONVERSIONS.values(),
        *(
            _integer_simd_narrowing_descriptor(instruction)
            for instruction in WASM_INTEGER_NARROWING_INSTRUCTIONS
        ),
        *(
            Descriptor(
                key=f"wasm.i16x8.extmul_{half}_i8x16_u",
                mnemonic=f"i16x8.extmul_{half}_i8x16_u",
                semantic_tag=f"vector.extmul.unsigned.{half}.i8x16.i16x8",
                encoding_id=encoding_id,
                operands=(
                    _v128_result(),
                    _v128_operand("lhs"),
                    _v128_operand("rhs"),
                ),
                asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
                schedule_class=_SCHEDULE_SIMD_I32X4,
                flags=(DescriptorFlag.DEAD_REMOVABLE,),
            )
            for half, encoding_id in (
                ("low", _OP_I16X8_EXTMUL_LOW_I8X16_U),
                ("high", _OP_I16X8_EXTMUL_HIGH_I8X16_U),
            )
        ),
        *(
            _float_simd_unary_descriptor(
                shape,
                schedule_class,
                operation,
                semantic,
                _simd_encoding_id(subopcode),
            )
            for shape, schedule_class, subopcodes in (
                (
                    "f32x4",
                    _SCHEDULE_SIMD_F32X4,
                    (0xE0, 0xE1, 0x67, 0x68, 0x69, 0x6A, 0xE3),
                ),
                (
                    "f64x2",
                    _SCHEDULE_SIMD_F64X2,
                    (0xEC, 0xED, 0x74, 0x75, 0x7A, 0x94, 0xEF),
                ),
            )
            for (operation, semantic), subopcode in zip(
                _FLOAT_UNARY_OPERATIONS,
                subopcodes,
                strict=True,
            )
        ),
        *(
            _float_simd_binary_descriptor(
                shape,
                schedule_class,
                operation,
                semantic,
                _simd_encoding_id(base_subopcode + offset),
            )
            for shape, schedule_class, base_subopcode in (
                ("f32x4", _SCHEDULE_SIMD_F32X4, 0xE4),
                ("f64x2", _SCHEDULE_SIMD_F64X2, 0xF0),
            )
            for offset, (operation, semantic) in enumerate(
                _FLOAT_BINARY_OPERATIONS[:-1]
            )
        ),
        Descriptor(
            key="wasm.v128.not",
            mnemonic="v128.not",
            semantic_tag="vector.not.v128",
            encoding_id=_OP_V128_NOT,
            operands=(_v128_result(), _v128_operand("input")),
            asm_forms=_asm(results=("dst",), operands=("input",)),
            schedule_class=_SCHEDULE_SIMD_I32X4,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        *(
            Descriptor(
                key=f"wasm.v128.{operation}",
                mnemonic=f"v128.{operation}",
                semantic_tag=f"vector.{operation}.v128",
                encoding_id=encoding_id,
                operands=(
                    _v128_result(),
                    _v128_operand("lhs"),
                    _v128_operand("rhs"),
                ),
                asm_forms=_asm(results=("dst",), operands=("lhs", "rhs")),
                schedule_class=_SCHEDULE_SIMD_I32X4,
                flags=(DescriptorFlag.DEAD_REMOVABLE,),
            )
            for operation, encoding_id in (
                ("and", _OP_V128_AND),
                ("or", _OP_V128_OR),
                ("xor", _OP_V128_XOR),
            )
        ),
        Descriptor(
            key="wasm.v128.bitselect",
            mnemonic="v128.bitselect",
            semantic_tag="vector.select.v128",
            encoding_id=_OP_V128_BITSELECT,
            operands=(
                _v128_result(),
                _v128_operand("true_value"),
                _v128_operand("false_value"),
                _v128_predicate("condition"),
            ),
            asm_forms=_asm(
                results=("dst",),
                operands=("true_value", "false_value", "condition"),
            ),
            schedule_class=_SCHEDULE_SIMD_I32X4,
            flags=(DescriptorFlag.DEAD_REMOVABLE,),
        ),
        *(
            descriptor
            for type_name, register_class, width_bits, load_opcode, store_opcode in (
                ("i32", _REG_I32, 32, _OP_I32_LOAD, _OP_I32_STORE),
                ("i64", _REG_I64, 64, _OP_I64_LOAD, _OP_I64_STORE),
                ("f32", _REG_F32, 32, _OP_F32_LOAD, _OP_F32_STORE),
                ("f64", _REG_F64, 64, _OP_F64_LOAD, _OP_F64_STORE),
            )
            for descriptor in _memory_descriptors(
                type_name, register_class, width_bits, load_opcode, store_opcode
            )
        ),
        *(
            descriptor
            for width_bits, load_opcode, store_opcode in (
                (8, _OP_I32_LOAD8_U, _OP_I32_STORE8),
                (16, _OP_I32_LOAD16_U, _OP_I32_STORE16),
            )
            for descriptor in _memory_descriptors(
                "i32",
                _REG_I32,
                width_bits,
                load_opcode,
                store_opcode,
                load_suffix=f"{width_bits}_u",
                store_suffix=str(width_bits),
            )
        ),
        *(
            descriptor
            for transfer in WASM_VECTOR_TRANSFERS.values()
            for descriptor in transfer
        ),
        Descriptor(
            key="wasm.br",
            mnemonic="br",
            semantic_tag="control.branch",
            encoding_format_id=WasmEncodingFormat.CONTROL,
            encoding_id=_OP_BR,
            operands=(),
            immediates=(_TARGET_BLOCK_IMMEDIATE,),
            asm_forms=_asm(immediates=("target_block",)),
            effects=(_CONTROL_EFFECT,),
            schedule_class=_SCHEDULE_CONTROL,
            flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
        ),
        Descriptor(
            key="wasm.br_if.i32",
            mnemonic="br_if",
            semantic_tag="control.cond_branch.i32",
            encoding_format_id=WasmEncodingFormat.CONTROL,
            encoding_id=_OP_BR_IF,
            operands=(_i32_predicate("cond"),),
            immediates=(_TARGET_BLOCK_IMMEDIATE,),
            asm_forms=_asm(operands=("cond",), immediates=("target_block",)),
            effects=(_CONTROL_EFFECT,),
            schedule_class=_SCHEDULE_CONTROL,
            flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
        ),
        Descriptor(
            key="wasm.return.v128",
            mnemonic="return",
            semantic_tag="control.return.v128",
            encoding_format_id=WasmEncodingFormat.CONTROL,
            encoding_id=_OP_RETURN,
            operands=(_v128_operand("value"),),
            asm_forms=_asm(operands=("value",)),
            effects=(_CONTROL_EFFECT,),
            schedule_class=_SCHEDULE_CONTROL,
            flags=(DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR),
        ),
    ),
)
