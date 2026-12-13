# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Doubleword scalar and vector contracts for AMD XDNA AIE2P."""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from loom.dialect.scalar import arithmetic as scalar_arithmetic
from loom.dialect.scalar import bitwise as scalar_bitwise
from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.amd.xdna.aie import word_pairs
from loom.target.arch.amd.xdna.aie.lanes import view_extracts
from loom.target.arch.amd.xdna.aie2p.contracts.integer_division import (
    append_runtime_unsigned_division_steps,
)
from loom.target.arch.amd.xdna.aie2p.contracts.predicate_words import complete_low_word
from loom.target.arch.amd.xdna.aie2p.contracts.scalar_program import ScalarProgram
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_I1 = Scalar("i1")
_I64 = Scalar("i64")
_F64 = Scalar("f64")
_INDEX = Scalar("index")
_I64_VECTOR = Vector("i64", minimum_static_elements=1, maximum_static_elements=8)
_F64_VECTOR = Vector("f64", minimum_static_elements=1, maximum_static_elements=8)


class _PairVectorConstantCarrier(Enum):
    NATIVE = "native"
    WIDE = "wide"
    ACCUMULATOR = "accumulator"


AIE2P_PAIR_VECTOR_TYPES = (_I64_VECTOR, _F64_VECTOR)


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, key)


def _typed_guards(
    fields: Sequence[str], type_pattern: TypePattern
) -> tuple[Guard, ...]:
    return tuple(Guard.value_type(field, type_pattern) for field in fields)


def _concat_pair(
    low: ValueRef, high: ValueRef, result_name: str = "result"
) -> EmitRegisterConcat:
    return EmitRegisterConcat(
        sources=(low, high),
        result=ValueRef.result(result_name),
    )


def _pair_word_join_rule(source_op: Op, low: str, high: str) -> DescriptorRule:
    """Disjoint bitwise word fields need only register composition."""
    low_word = ValueRef.temporary("low_word")
    high_word = ValueRef.temporary("high_word")
    return DescriptorRule(
        source_op=source_op,
        priority=1,
        guards=(
            *_typed_guards(("lhs", "rhs", "result"), _I64),
            Guard.value_i64_range(low, 0, 2**32 - 1),
            Guard.value_divisible_by(high, 2**32),
        ),
        emit=(
            EmitRegisterSlice(
                source=ValueRef.operand(low), result=low_word, unit_count=1
            ),
            EmitRegisterSlice(
                source=ValueRef.operand(high),
                result=high_word,
                unit_offset=1,
                unit_count=1,
            ),
            _concat_pair(low_word, high_word),
        ),
    )


def _pair_vector_binary_rule(source_op: Op, descriptor_key: str) -> DescriptorRule:
    descriptor = _descriptor(descriptor_key)
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=_typed_guards(("lhs", "rhs", "result"), _I64_VECTOR),
        emit=(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands={
                    "s1": ValueRef.operand("lhs"),
                    "s2": ValueRef.operand("rhs"),
                },
                results={"d": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


def _pair_vector_xor_rule() -> DescriptorRule:
    bitwise_or = _descriptor("amd.xdna.aie2p.or.bits512")
    bitwise_and = _descriptor("amd.xdna.aie2p.and.bits512")
    subtract = _descriptor("amd.xdna.aie2p.sub.i32x16")
    return DescriptorRule(
        source_op=vector.vector_xori,
        descriptor=subtract,
        guards=_typed_guards(("lhs", "rhs", "result"), _I64_VECTOR),
        emit=(
            EmitDescriptorOp(
                descriptor=bitwise_or,
                operands={
                    "s1": ValueRef.operand("lhs"),
                    "s2": ValueRef.operand("rhs"),
                },
                results={"d": ValueRef.temporary("union")},
                result_types={"d": ValueRef.operand("lhs")},
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                descriptor=bitwise_and,
                operands={
                    "s1": ValueRef.operand("lhs"),
                    "s2": ValueRef.operand("rhs"),
                },
                results={"d": ValueRef.temporary("intersection")},
                result_types={"d": ValueRef.operand("lhs")},
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                descriptor=subtract,
                operands={
                    "s1": ValueRef.temporary("union"),
                    "s2": ValueRef.temporary("intersection"),
                },
                results={"d": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


def _pair_add_sub_rule(
    source_op: Op,
    low_operation: str,
    high_operation: str,
    *,
    value_result: str = "result",
    flag_result: str | None = None,
) -> DescriptorRule:
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    rhs_emits, rhs_low, rhs_high = word_pairs.split(ValueRef.operand("rhs"), "rhs")
    low_descriptor = _descriptor(f"amd.xdna.aie2p.{low_operation}")
    high_descriptor = _descriptor(f"amd.xdna.aie2p.{high_operation}")
    result_low = ValueRef.temporary("result_low")
    result_high = ValueRef.temporary("result_high")
    carry_low = ValueRef.temporary("carry_low")
    carry_high = ValueRef.temporary("carry_high")
    flag_guard: tuple[Guard, ...] = ()
    flag_materialization: tuple[EmitDescriptorOp, ...] = ()
    if flag_result is not None:
        carry_to_scalar = _descriptor("amd.xdna.aie2p.move.carry-to-scalar")
        flag_guard = (Guard.value_type(flag_result, _I1),)
        flag_materialization = (
            EmitDescriptorOp(
                descriptor=carry_to_scalar,
                results={"dst": ValueRef.result(flag_result)},
                form=DescriptorEmitForm.OP,
            ),
        )
    return DescriptorRule(
        source_op=source_op,
        descriptor=high_descriptor,
        guards=(
            *_typed_guards(("lhs", "rhs", value_result), _I64),
            *flag_guard,
        ),
        emit=(
            *lhs_emits,
            *rhs_emits,
            EmitDescriptorOp(
                descriptor=low_descriptor,
                operands={"s0": lhs_low, "s1": rhs_low},
                results={"d0": result_low, "carry_out": carry_low},
                result_types={
                    "d0": DescriptorResultType(),
                    "carry_out": DescriptorResultType(),
                },
            ),
            EmitDescriptorOp(
                descriptor=high_descriptor,
                operands={"s0": lhs_high, "s1": rhs_high, "carry_in": carry_low},
                results={"d0": result_high, "carry_out": carry_high},
                result_types={
                    "d0": DescriptorResultType(),
                    "carry_out": DescriptorResultType(),
                },
            ),
            _concat_pair(result_low, result_high, value_result),
            *flag_materialization,
        ),
    )


def _pair_vector_constant_rule(
    result_type: TypePattern,
    source_op: Op,
    exact_guard: Guard,
    carrier: _PairVectorConstantCarrier,
) -> DescriptorRule:
    descriptor = _descriptor("amd.xdna.aie2p.splat.i64x8")
    packet = (
        ValueRef.result("result")
        if carrier is _PairVectorConstantCarrier.NATIVE
        else ValueRef.temporary("packet")
    )
    scalar = ValueRef.temporary("scalar")
    emits = list(
        word_pairs.literal(
            _descriptor("amd.xdna.aie2p.constant.i32"), result_type.element, scalar
        )
    )
    emits.append(
        EmitDescriptorOp(
            descriptor=descriptor,
            operands={"src": scalar},
            results={"dst": packet},
            result_types={"dst": DescriptorResultType()},
            form=DescriptorEmitForm.OP,
        )
    )
    if carrier is _PairVectorConstantCarrier.WIDE:
        emits.append(
            EmitRegisterConcat(
                sources=(packet, packet),
                result=ValueRef.result("result"),
            )
        )
    elif carrier is _PairVectorConstantCarrier.ACCUMULATOR:
        accumulator_unit = ValueRef.temporary("accumulator_unit")
        emits.extend(
            (
                EmitDescriptorOp(
                    descriptor=_descriptor(
                        "amd.xdna.aie2p.move.vector512.to.accumulator512"
                    ),
                    operands={"src": packet},
                    results={"dst": accumulator_unit},
                    result_types={"dst": DescriptorResultType()},
                    form=DescriptorEmitForm.OP,
                ),
                EmitRegisterConcat(
                    sources=(accumulator_unit,) * 4,
                    result=ValueRef.result("result"),
                ),
            )
        )
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=(
            Guard.value_type("result", result_type),
            exact_guard,
        ),
        emit=tuple(emits),
    )


def _pair_vector_constant_rules() -> tuple[DescriptorRule, ...]:
    rules = []
    for native_type, source_op, exact_guard in (
        (_I64_VECTOR, vector.vector_splati, Guard.value_exact_i64),
        (_F64_VECTOR, vector.vector_splatf, Guard.value_exact_float),
    ):
        for result_type, carrier in (
            (native_type, _PairVectorConstantCarrier.NATIVE),
            (
                Vector(
                    native_type.element,
                    minimum_static_elements=9,
                    maximum_static_elements=16,
                ),
                _PairVectorConstantCarrier.WIDE,
            ),
        ):
            rules.append(
                _pair_vector_constant_rule(
                    result_type,
                    source_op,
                    exact_guard("result"),
                    carrier,
                )
            )
    rules.append(
        _pair_vector_constant_rule(
            Vector("i64", lanes=32),
            vector.vector_splati,
            Guard.value_exact_i64("result"),
            _PairVectorConstantCarrier.ACCUMULATOR,
        )
    )
    return tuple(rules)


def _pair_multiply_rule() -> DescriptorRule:
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    rhs_emits, rhs_low, rhs_high = word_pairs.split(ValueRef.operand("rhs"), "rhs")
    program = ScalarProgram()
    mask16 = program.constant("mask16", 0xFFFF)
    shift_right_16 = program.constant("shift_right_16", -16)

    lhs_low16 = program.binary("lhs_low16", "and.i32", lhs_low, mask16)
    lhs_high16 = program.binary("lhs_high16", "lshl.i32", lhs_low, shift_right_16)
    rhs_low16 = program.binary("rhs_low16", "and.i32", rhs_low, mask16)
    rhs_high16 = program.binary("rhs_high16", "lshl.i32", rhs_low, shift_right_16)

    low_product = program.binary("result_low", "mul.i32", lhs_low, rhs_low)
    word_zero = program.binary("word_zero", "mul.i32", lhs_low16, rhs_low16)
    word_zero_high = program.binary(
        "word_zero_high", "lshl.i32", word_zero, shift_right_16
    )
    middle = program.multiply_add("middle", word_zero_high, lhs_high16, rhs_low16)
    middle_low = program.binary("middle_low", "and.i32", middle, mask16)
    next_word = program.multiply_add("next_word", middle_low, lhs_low16, rhs_high16)
    middle_high = program.binary("middle_high", "lshl.i32", middle, shift_right_16)
    high_product = program.multiply_add(
        "high_product", middle_high, lhs_high16, rhs_high16
    )
    next_word_high = program.binary(
        "next_word_high", "lshl.i32", next_word, shift_right_16
    )
    high_with_carry = program.binary(
        "high_with_carry", "add.i32", high_product, next_word_high
    )
    high_with_lhs_cross = program.multiply_add(
        "high_with_lhs_cross", high_with_carry, lhs_low, rhs_high
    )
    result_high = program.multiply_add(
        "result_high", high_with_lhs_cross, lhs_high, rhs_low
    )

    return DescriptorRule(
        source_op=scalar_arithmetic.scalar_muli,
        descriptor=_descriptor("amd.xdna.aie2p.madd.i32"),
        guards=_typed_guards(("lhs", "rhs", "result"), _I64),
        emit=(
            *lhs_emits,
            *rhs_emits,
            *program.emits,
            _concat_pair(low_product, result_high),
        ),
    )


def _pair_unsigned_division_by_word_rule(
    source_op: Op, *, divisor_maximum: int
) -> DescriptorRule:
    """Continues the native divider state across both dividend words."""
    has_quotient = source_op != scalar_arithmetic.scalar_remui
    has_remainder = source_op != scalar_arithmetic.scalar_divui
    paired = source_op == scalar_arithmetic.scalar_divremui
    result_names = ("quotient", "remainder") if paired else ("result",)
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    divisor = ValueRef.temporary("divisor")
    zero = ValueRef.temporary("zero")
    move_to_state = _descriptor("amd.xdna.aie2p.move.to.division-state")
    move_from_state = _descriptor("amd.xdna.aie2p.move.from.division-state")
    divide_step = _descriptor("amd.xdna.aie2p.divide.step.unsigned.i32")
    zero_descriptor = _descriptor("amd.xdna.aie2p.constant.i32.short")
    emits: list[EmitRegisterSlice | EmitDescriptorOp | EmitRegisterConcat] = [
        *lhs_emits,
        EmitRegisterSlice(source=ValueRef.operand("rhs"), result=divisor, unit_count=1),
        EmitDescriptorOp(
            descriptor=zero_descriptor,
            results={"dst": zero},
            result_types={"dst": DescriptorResultType()},
            immediates={"i": 0},
            form=DescriptorEmitForm.CONST,
        ),
    ]

    remainder = zero
    for word_name, word in (("high", lhs_high), ("low", lhs_low)):
        state = ValueRef.temporary(f"{word_name}_division_state_0")
        emits.append(
            EmitDescriptorOp(
                descriptor=move_to_state,
                operands={"src": word},
                results={"dst": state},
                result_types={"dst": DescriptorResultType()},
                form=DescriptorEmitForm.OP,
            )
        )
        state, remainder, quotient_correction = append_runtime_unsigned_division_steps(
            emits,
            initial_state=state,
            initial_remainder=remainder,
            divisor=divisor,
            temporary_prefix=f"{word_name}_division_",
            full_remainder=word_name == "low" and divisor_maximum > 2**31,
            return_quotient=has_quotient,
        )
        if has_quotient:
            quotient_name = f"quotient_{word_name}"
            raw_quotient = ValueRef.temporary(
                f"raw_{quotient_name}" if quotient_correction else quotient_name
            )
            emits.append(
                EmitDescriptorOp(
                    descriptor=move_from_state,
                    operands={"src": state},
                    results={"dst": raw_quotient},
                    result_types={"dst": DescriptorResultType()},
                    form=DescriptorEmitForm.OP,
                )
            )
            if quotient_correction:
                program = ScalarProgram()
                program.binary(
                    quotient_name, "or.i32", raw_quotient, quotient_correction
                )
                emits.extend(program.emits)
    if has_quotient:
        emits.append(
            EmitRegisterConcat(
                sources=(
                    ValueRef.temporary("quotient_low"),
                    ValueRef.temporary("quotient_high"),
                ),
                result=ValueRef.result("quotient" if paired else "result"),
            )
        )
    if has_remainder:
        emits.append(
            EmitRegisterConcat(
                sources=(remainder, zero),
                result=ValueRef.result("remainder" if paired else "result"),
            )
        )
    return DescriptorRule(
        source_op=source_op,
        descriptor=divide_step,
        priority=2 if divisor_maximum <= 2**31 else 1,
        guards=(
            *_typed_guards(("lhs", "rhs", *result_names), _I64),
            Guard.value_i64_range("rhs", 1, divisor_maximum),
        ),
        emit=tuple(emits),
    )


def _pair_word_shift_rule(source_op: Op) -> DescriptorRule:
    """A whole-word shift selects one word and supplies only its fill."""
    is_left = source_op is scalar_bitwise.scalar_shli
    word = ValueRef.temporary("word")
    program = ScalarProgram()
    if source_op is scalar_bitwise.scalar_shrsi:
        sign_count = program.constant("sign_count", -31)
        fill = program.binary("sign_fill", "ashl.i32", word, sign_count)
    else:
        fill = program.constant("zero", 0)
    return DescriptorRule(
        source_op=source_op,
        descriptor=program.emits[-1].descriptor,
        priority=3,
        guards=(
            *_typed_guards(("lhs", "rhs", "result"), _I64),
            Guard.value_i64_range("rhs", 32, 32),
        ),
        emit=(
            EmitRegisterSlice(
                source=ValueRef.operand("lhs"),
                result=word,
                unit_offset=0 if is_left else 1,
                unit_count=1,
            ),
            *program.emits,
            _concat_pair(fill, word) if is_left else _concat_pair(word, fill),
        ),
    )


def _pair_bounded_left_shift_rule(word_index: int) -> DescriptorRule:
    """Uses retained count ranges to select one split-word shift regime."""
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    shift_count = ValueRef.temporary("shift_count")
    shift_count_emit = EmitRegisterSlice(
        source=ValueRef.operand("rhs"),
        result=shift_count,
        unit_count=1,
    )
    program = ScalarProgram()
    cross_count = program.add_immediate("cross_count", shift_count, -32)
    if word_index == 0:
        result_low = program.binary("result_low", "lshl.i32", lhs_low, shift_count)
        high_base = program.binary("high_base", "lshl.i32", lhs_high, shift_count)
        # This regime excludes zero: LSHL by -32 wraps to a zero-bit shift.
        low_cross = program.binary("low_cross", "lshl.i32", lhs_low, cross_count)
        result_high = program.binary("result_high", "or.i32", high_base, low_cross)
    else:
        result_low = program.constant("result_low", 0)
        result_high = program.binary("result_high", "lshl.i32", lhs_low, cross_count)
    return DescriptorRule(
        source_op=scalar_bitwise.scalar_shli,
        descriptor=_descriptor("amd.xdna.aie2p.lshl.i32"),
        priority=1,
        guards=(
            *_typed_guards(("lhs", "rhs", "result"), _I64),
            Guard.value_i64_range("rhs", max(1, word_index * 32), word_index * 32 + 31),
        ),
        emit=(
            *lhs_emits,
            shift_count_emit,
            *program.emits,
            _concat_pair(result_low, result_high),
        ),
    )


def _pair_left_shift_rule() -> DescriptorRule:
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    shift_count = ValueRef.temporary("shift_count")
    shift_count_emit = EmitRegisterSlice(
        source=ValueRef.operand("rhs"),
        result=shift_count,
        unit_count=1,
    )
    program = ScalarProgram()
    zero = program.constant("zero", 0)
    mask31 = program.constant("mask31", 31)
    word_bits = program.constant("word_bits", 32)
    masked_count = program.binary("masked_count", "and.i32", shift_count, mask31)
    # A right shift by 32 cannot be represented by one LSHL: its magnitude
    # wraps to zero. Splitting the carry shift into 1 + (31 - count) preserves
    # a zero carry for count zero without a predicate or fixed select register.
    right_one = program.constant("right_one", -1)
    low_upper = program.binary("low_upper", "lshl.i32", lhs_low, right_one)
    cross_count = program.add_immediate("cross_count", masked_count, -31)
    low_if_small = program.binary("low_if_small", "lshl.i32", lhs_low, masked_count)
    high_base = program.binary("high_base", "lshl.i32", lhs_high, masked_count)
    low_cross = program.binary("low_cross", "lshl.i32", low_upper, cross_count)
    high_if_small = program.binary("high_if_small", "or.i32", high_base, low_cross)
    high_if_large = program.binary("high_if_large", "lshl.i32", lhs_low, masked_count)
    is_small = program.binary("is_small", "cmp.ult.i32", shift_count, word_bits)
    result_low = program.select("result_low", low_if_small, zero, is_small)
    result_high = program.select("result_high", high_if_small, high_if_large, is_small)
    return DescriptorRule(
        source_op=scalar_bitwise.scalar_shli,
        descriptor=_descriptor("amd.xdna.aie2p.lshl.i32"),
        guards=_typed_guards(("lhs", "rhs", "result"), _I64),
        emit=(
            *lhs_emits,
            shift_count_emit,
            *program.emits,
            _concat_pair(result_low, result_high),
        ),
    )


def _pair_right_shift_rule(
    source_op: Op, high_shift: str, count_range: tuple[int, int] | None
) -> DescriptorRule:
    program = ScalarProgram()
    lhs_emits, lhs_low, lhs_high = word_pairs.split(ValueRef.operand("lhs"), "lhs")
    shift_count = program.temporary("shift_count")
    if count_range == (32, 63):
        word_bits = program.constant("word_bits", 32)
        right_count = program.binary("right_count", "sub.i32", word_bits, shift_count)
    else:
        zero = program.constant("zero", 0)
        within_word_count = shift_count
        if count_range is None:
            mask31 = program.constant("mask31", 31)
            within_word_count = program.binary(
                "within_word_count", "and.i32", shift_count, mask31
            )
        right_count = program.binary("right_count", "sub.i32", zero, within_word_count)
    shifted_high = program.binary("shifted_high", high_shift, lhs_high, right_count)
    if count_range == (32, 63):
        result_low = shifted_high
    else:
        if count_range == (1, 31):
            cross_source = lhs_high
            cross_count = program.add_immediate("cross_count", right_count, 32)
        else:
            # A single left shift by 32 wraps to zero bits. Splitting the
            # carry into 1 + (31-count) makes count zero preserve the low word.
            one = program.constant("one", 1)
            cross_source = program.binary("high_lower", "lshl.i32", lhs_high, one)
            cross_count = program.add_immediate("cross_count", right_count, 31)
        high_cross = program.binary("high_cross", "lshl.i32", cross_source, cross_count)
        low_base = program.binary("low_base", "lshl.i32", lhs_low, right_count)
        result_low = program.binary("low_if_small", "or.i32", low_base, high_cross)
    result_high = shifted_high
    if count_range is None or count_range == (32, 63):
        if source_op is scalar_bitwise.scalar_shrsi:
            sign_count = program.constant("sign_count", -31)
            fill = program.binary("sign_fill", "ashl.i32", lhs_high, sign_count)
        else:
            fill = program.constant("zero", 0) if count_range == (32, 63) else zero
        if count_range == (32, 63):
            result_high = fill
        else:
            word_bits = program.constant("word_bits", 32)
            is_small = program.binary("is_small", "cmp.ult.i32", shift_count, word_bits)
            result_low = program.select(
                "result_low", result_low, shifted_high, is_small
            )
            result_high = program.select("result_high", shifted_high, fill, is_small)
    return DescriptorRule(
        source_op=source_op,
        descriptor=_descriptor(f"amd.xdna.aie2p.{high_shift}"),
        guards=(
            *_typed_guards(("lhs", "rhs", "result"), _I64),
            *((Guard.value_i64_range("rhs", *count_range),) if count_range else ()),
        ),
        priority=2 if count_range == (1, 31) else 1 if count_range else 0,
        emit=(
            *lhs_emits,
            EmitRegisterSlice(
                source=ValueRef.operand("rhs"), result=shift_count, unit_count=1
            ),
            *program.emits,
            _concat_pair(result_low, result_high),
        ),
    )


def _pair_insert_rule(
    scalar_type: TypePattern,
    vector_type: TypePattern,
    *,
    dynamic: bool,
    zero: bool = False,
) -> DescriptorRule:
    descriptor = _descriptor(
        "amd.xdna.aie2p.insert.i64.zero"
        if zero
        else "amd.xdna.aie2p.insert.i64.register"
    )
    index_emits: tuple[EmitDescriptorOp, ...] = ()
    if dynamic:
        index_guards = (
            Guard.value_type("indices", _INDEX),
            Guard.operand_segment_count("indices", 1),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices",
                element=0,
                minimum=-(2**63),
                maximum=-(2**63),
            ),
        )
        index = ValueRef.operand("indices")
    elif zero:
        index_guards = (
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices", element=0, minimum=0, maximum=0
            ),
        )
        index = None
    else:
        index_guards = (
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices", element=0, minimum=1, maximum=7
            ),
        )
        index = ValueRef.temporary("index")
        constant = _descriptor("amd.xdna.aie2p.constant.i32.short")
        index_emits = (
            EmitDescriptorOp(
                descriptor=constant,
                results={"dst": index},
                result_types={"dst": DescriptorResultType()},
                immediates={
                    "i": AttrProject.i64_array_element("static_indices", element=0)
                },
                form=DescriptorEmitForm.CONST,
            ),
        )
    operands = {
        "s1": ValueRef.operand("dest"),
        "src": ValueRef.operand("value"),
    }
    if index is not None:
        operands["idx"] = index
    return DescriptorRule(
        source_op=vector.vector_insert,
        descriptor=descriptor,
        guards=(
            Guard.value_type("value", scalar_type),
            Guard.value_type("dest", vector_type),
            Guard.value_type("result", vector_type),
            *index_guards,
        ),
        emit=(
            *index_emits,
            EmitDescriptorOp(
                descriptor=descriptor,
                operands=operands,
                results={"dst": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
                copy_operands=(() if zero else ("idx",)),
            ),
        ),
    )


def _pair_splat_rule(
    scalar_type: TypePattern,
    vector_type: TypePattern,
) -> DescriptorRule:
    descriptor = _descriptor("amd.xdna.aie2p.splat.i64x8")
    return DescriptorRule(
        source_op=vector.vector_splat,
        descriptor=descriptor,
        guards=(
            Guard.value_type("scalar", scalar_type),
            Guard.value_type("result", vector_type),
        ),
        emit=(
            EmitDescriptorOp(
                descriptor=descriptor,
                operands={"src": ValueRef.operand("scalar")},
                results={"dst": ValueRef.result("result")},
                form=DescriptorEmitForm.OP,
            ),
        ),
    )


AIE2P_I64_RULES = (
    *word_pairs.rules(
        move=_descriptor("amd.xdna.aie2p.constant.i32"),
        bit_and=_descriptor("amd.xdna.aie2p.and.i32"),
        bit_or=_descriptor("amd.xdna.aie2p.or.i32"),
        bit_xor=_descriptor("amd.xdna.aie2p.xor.i32"),
        compare=lambda mode: _descriptor(f"amd.xdna.aie2p.cmp.{mode}.i32"),
        select=_descriptor("amd.xdna.aie2p.select.nonzero.i32"),
    ),
    *_pair_vector_constant_rules(),
    _pair_vector_binary_rule(vector.vector_andi, "amd.xdna.aie2p.and.bits512"),
    _pair_vector_binary_rule(vector.vector_ori, "amd.xdna.aie2p.or.bits512"),
    _pair_vector_xor_rule(),
    *(
        _pair_word_join_rule(source_op, low, high)
        for source_op in (scalar_bitwise.scalar_ori, scalar_bitwise.scalar_xori)
        for low, high in (("lhs", "rhs"), ("rhs", "lhs"))
    ),
    _pair_add_sub_rule(
        scalar_arithmetic.scalar_addi,
        "add.carry_out.i32",
        "add.carry.i32",
    ),
    _pair_add_sub_rule(
        scalar_arithmetic.scalar_addcarryui,
        "add.carry_out.i32",
        "add.carry.i32",
        value_result="sum",
        flag_result="carry",
    ),
    *(
        _pair_unsigned_division_by_word_rule(source_op, divisor_maximum=divisor_maximum)
        for source_op in (
            scalar_arithmetic.scalar_divui,
            scalar_arithmetic.scalar_remui,
            scalar_arithmetic.scalar_divremui,
        )
        for divisor_maximum in (2**31, 2**32 - 1)
    ),
    _pair_multiply_rule(),
    *(
        _pair_word_shift_rule(source_op)
        for source_op in (
            scalar_bitwise.scalar_shli,
            scalar_bitwise.scalar_shrui,
            scalar_bitwise.scalar_shrsi,
        )
    ),
    *(_pair_bounded_left_shift_rule(word_index) for word_index in range(2)),
    _pair_left_shift_rule(),
    *(
        _pair_right_shift_rule(source_op, high_shift, count_range)
        for source_op, high_shift in (
            (scalar_bitwise.scalar_shrui, "lshl.i32"),
            (scalar_bitwise.scalar_shrsi, "ashl.i32"),
        )
        for count_range in ((1, 31), (0, 31), (32, 63), None)
    ),
    _pair_add_sub_rule(
        scalar_arithmetic.scalar_subi,
        "sub.borrow_out.i32",
        "sub.borrow.i32",
    ),
    _pair_add_sub_rule(
        scalar_arithmetic.scalar_subborrowui,
        "sub.borrow_out.i32",
        "sub.borrow.i32",
        value_result="difference",
        flag_result="borrow",
    ),
    # AIE2P exposes logical predicates as register pairs. Intermediate
    # word masks never leave a packet and fit in one scalar register.
    *word_pairs.vector_rules(
        1,
        8,
        words=word_pairs.WordMask(
            eqz=_descriptor("amd.xdna.aie2p.cmp.eqz.i32x16.native"),
            lt=_descriptor("amd.xdna.aie2p.cmp.lt.unsigned.i32x16.native"),
            select=_descriptor("amd.xdna.aie2p.select.i32x16"),
        ),
        lanes=word_pairs.WordMask(
            eqz=_descriptor("amd.xdna.aie2p.cmp.eqz.i32x16.el.low32"),
            lt=_descriptor("amd.xdna.aie2p.cmp.lt.unsigned.i32x16.el.low32"),
            select=_descriptor("amd.xdna.aie2p.select.i32x16.mask64"),
        ),
        move=_descriptor("amd.xdna.aie2p.constant.i32.short"),
        move_sign=_descriptor("amd.xdna.aie2p.constant.i32"),
        splat_word=_descriptor("amd.xdna.aie2p.splat.i32x16"),
        splat_pair=_descriptor("amd.xdna.aie2p.splat.i64x8"),
        difference=_descriptor("amd.xdna.aie2p.sub.i32x16"),
        select_half=_descriptor("amd.xdna.aie2p.select.i16x32.native"),
        eqz_half=_descriptor("amd.xdna.aie2p.cmp.eqz.i16x32.native"),
        ge_lane=_descriptor("amd.xdna.aie2p.cmp.ge.unsigned.i32x16.el.low32"),
        complete=complete_low_word,
    ),
    *(
        rule
        for vector_type, scalar_type in (
            (_I64_VECTOR, _I64),
            (_F64_VECTOR, _F64),
        )
        for rule in (
            *view_extracts(
                vector_type,
                scalar_type,
                8,
                _descriptor("amd.xdna.aie2p.extract.i64.immediate"),
                _descriptor("amd.xdna.aie2p.extract.i64.register"),
            ),
            _pair_insert_rule(scalar_type, vector_type, dynamic=False, zero=True),
            _pair_insert_rule(scalar_type, vector_type, dynamic=False),
            _pair_insert_rule(scalar_type, vector_type, dynamic=True),
        )
    ),
    *(
        _pair_splat_rule(scalar_type, vector_type)
        for scalar_type, vector_type in (
            (_I64, _I64_VECTOR),
            (_F64, _F64_VECTOR),
        )
    ),
)
