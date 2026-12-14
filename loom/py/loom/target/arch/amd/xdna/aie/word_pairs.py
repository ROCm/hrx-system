# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License, Version 2.0, with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""64-bit payloads and predicates on scalar and vector AIE word pairs."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from loom.dialect.scalar import arithmetic, bitwise, comparison, conversion
from loom.dialect.scf import defs as scf
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    SourceValueKind,
    ValueProject,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor, OperandRole

_I64 = Scalar("i64")
_RESULT = ValueRef.result("result")


def split(
    source: ValueRef, prefix: str
) -> tuple[tuple[EmitRegisterSlice, EmitRegisterSlice], ValueRef, ValueRef]:
    """Expose the word aliases of a pair in increasing significance."""
    low = ValueRef.temporary(f"{prefix}_low")
    high = ValueRef.temporary(f"{prefix}_high")
    return (
        (
            EmitRegisterSlice(source, low, unit_count=1),
            EmitRegisterSlice(source, high, unit_offset=1, unit_count=1),
        ),
        low,
        high,
    )


def _join(low: ValueRef, high: ValueRef, result: ValueRef) -> EmitRegisterConcat:
    return EmitRegisterConcat(
        sources=(low, high),
        result=result,
        unit_count=2 if result.kind is SourceValueKind.TEMPORARY else None,
    )


def literal(
    move: Descriptor, element: str, result: ValueRef
) -> tuple[EmitDescriptorOp, EmitDescriptorOp, EmitRegisterConcat]:
    """Materialize the two words of a scalar constant or vector splat."""
    project = {
        "i64": ValueProject.exact_i64_i32_word,
        "f64": ValueProject.float_as_f64_i32_word,
    }[element]
    low, high = ValueRef.temporary("constant_low"), ValueRef.temporary("constant_high")
    return (
        constant(move, low, project("result", word_index=0)),
        constant(move, high, project("result", word_index=1)),
        _join(low, high, result),
    )


def select_words(
    select: Descriptor,
    words: int,
    result: ValueRef,
    on_true: ValueRef,
    on_false: ValueRef,
    condition: ValueRef,
) -> tuple[EmitDescriptorOp | EmitRegisterSlice | EmitRegisterConcat, ...]:
    """Select a scalar or both words of a pair with the same predicate."""

    def select_word(dst, lhs, rhs):
        return register_op(
            select,
            dst,
            lhs,
            rhs,
            condition,
            copy_operands=(select.operands[-1].field_name,),
        )

    if words == 1:
        return (select_word(result, on_true, on_false),)
    prefix = result.field
    left, left_low, left_high = split(on_true, f"{prefix}_true")
    right, right_low, right_high = split(on_false, f"{prefix}_false")
    low, high = (
        ValueRef.temporary(f"{prefix}_low"),
        ValueRef.temporary(f"{prefix}_high"),
    )
    return (
        *left,
        *right,
        select_word(low, left_low, right_low),
        select_word(high, left_high, right_high),
        _join(low, high, result),
    )


def carry_chains(
    *,
    add: Descriptor,
    add_carry: Descriptor,
    subtract: Descriptor,
    subtract_borrow: Descriptor,
    read_flag: Descriptor,
) -> Iterator[DescriptorRule]:
    """Chain the low and high word through the one native carry register."""
    left, left_low, left_high = split(ValueRef.operand("lhs"), "lhs")
    right, right_low, right_high = split(ValueRef.operand("rhs"), "rhs")
    low, high = ValueRef.temporary("result_low"), ValueRef.temporary("result_high")
    carry_low = ValueRef.temporary("carry_low")
    carry_high = ValueRef.temporary("carry_high")
    results = {"d0": DescriptorResultType(), "carry_out": DescriptorResultType()}
    for first, second, ordinary, flagged, value_name, flag_name in (
        (
            add,
            add_carry,
            arithmetic.scalar_addi,
            arithmetic.scalar_addcarryui,
            "sum",
            "carry",
        ),
        (
            subtract,
            subtract_borrow,
            arithmetic.scalar_subi,
            arithmetic.scalar_subborrowui,
            "difference",
            "borrow",
        ),
    ):
        chain = (
            *left,
            *right,
            EmitDescriptorOp(
                first,
                operands={"s0": left_low, "s1": right_low},
                results={"d0": low, "carry_out": carry_low},
                result_types=results,
                form=DescriptorEmitForm.OP,
            ),
            EmitDescriptorOp(
                second,
                operands={"s0": left_high, "s1": right_high, "carry_in": carry_low},
                results={"d0": high, "carry_out": carry_high},
                result_types=results,
                form=DescriptorEmitForm.OP,
            ),
        )
        guards = (Guard.value_type("lhs", _I64),)
        yield DescriptorRule(
            source_op=ordinary,
            descriptor=second,
            guards=guards,
            emit=(*chain, _join(low, high, _RESULT)),
        )
        # AIE2P reads the status register implicitly. An explicit state
        # operand carries the same dependency through the AIE4 register map.
        flag_inputs = tuple(
            carry_high
            for field in read_flag.operands
            if field.role is OperandRole.OPERAND
        )
        yield DescriptorRule(
            source_op=flagged,
            descriptor=second,
            guards=guards,
            emit=(
                *chain,
                _join(low, high, ValueRef.result(value_name)),
                register_op(read_flag, ValueRef.result(flag_name), *flag_inputs),
            ),
        )


def rules(
    *,
    move: Descriptor,
    bit_and: Descriptor,
    bit_or: Descriptor,
    bit_xor: Descriptor,
    compare: Callable[[str], Descriptor],
    select: Descriptor,
) -> Iterator[DescriptorRule]:
    for kind, guard in (
        ("i64", Guard.value_exact_i64),
        ("f64", Guard.value_exact_float),
    ):
        yield DescriptorRule(
            source_op=conversion.scalar_constant,
            descriptor=move,
            guards=(Guard.value_type("result", Scalar(kind)), guard("result")),
            emit=literal(move, kind, _RESULT),
        )

    yield DescriptorRule(
        source_op=scf.scf_select,
        descriptor=select,
        guards=(Guard.value_type("true_value", Scalar(("i64", "f64"))),),
        emit=select_words(
            select,
            2,
            _RESULT,
            ValueRef.operand("true_value"),
            ValueRef.operand("false_value"),
            ValueRef.operand("condition"),
        ),
    )

    left, left_low, left_high = split(ValueRef.operand("lhs"), "lhs")
    right, right_low, right_high = split(ValueRef.operand("rhs"), "rhs")
    low, high = ValueRef.temporary("low"), ValueRef.temporary("high")
    for source, descriptor in (
        (bitwise.scalar_andi, bit_and),
        (bitwise.scalar_ori, bit_or),
        (bitwise.scalar_xori, bit_xor),
    ):
        yield DescriptorRule(
            source_op=source,
            descriptor=descriptor,
            guards=(Guard.value_type("result", _I64),),
            emit=(
                *left,
                *right,
                register_op(descriptor, low, left_low, right_low),
                register_op(descriptor, high, left_high, right_high),
                _join(low, high, _RESULT),
            ),
        )

    def predicate(name, emit):
        return DescriptorRule(
            source_op=comparison.scalar_cmpi,
            descriptor=emit[-1].descriptor,
            guards=(
                Guard.enum_attr_equals("predicate", name),
                Guard.value_type("lhs", _I64),
            ),
            emit=(*left, *right, *emit),
        )

    for relation, combine in (("eq", bit_and), ("ne", bit_or)):
        test = compare(relation)
        yield predicate(
            relation,
            (
                register_op(test, low, left_low, right_low),
                register_op(test, high, left_high, right_high),
                register_op(combine, _RESULT, low, high),
            ),
        )

    # Compare the words in parallel. High words decide strictly with the
    # requested signedness. On a tie, use the unsigned low word relation.
    # Keep the equality operands in source order so all eight orders share it.
    tied = ValueRef.temporary("tied")
    for order in ("s", "u"):
        for relation in ("lt", "le", "gt", "ge"):
            highs = (left_high, right_high)
            lows = (left_low, right_low)
            if relation in ("gt", "ge"):
                highs, lows = highs[::-1], lows[::-1]
            low_order = "ult"
            if relation in ("le", "ge"):
                low_order, lows = "uge", lows[::-1]
            yield predicate(
                order + relation,
                (
                    register_op(compare(order + "lt"), high, *highs),
                    register_op(compare(low_order), low, *lows),
                    register_op(compare("eq"), tied, left_high, right_high),
                    *select_words(select, 1, _RESULT, low, high, tied),
                ),
            )


@dataclass(frozen=True, slots=True)
class WordMask:
    """Instructions exchanging a packed mask and a vector of 32-bit words."""

    # Test each word against zero.
    eqz: Descriptor
    # Compare words as unsigned integers.
    lt: Descriptor
    # Choose one source word per set bit.
    select: Descriptor


def vector_rules(
    first: int,
    last: int,
    *,
    words: WordMask,
    lanes: WordMask,
    move: Descriptor,
    move_sign: Descriptor,
    splat_word: Descriptor,
    splat_pair: Descriptor,
    difference: Descriptor,
    select_half: Descriptor,
    eqz_half: Descriptor,
    ge_lane: Descriptor,
    complete: Callable[[ValueRef, ValueRef], EmitDescriptorOp] | None = None,
) -> Iterator[DescriptorRule]:
    """Compare adjacent words and keep one public predicate bit per lane.

    The payload holds two words per lane. Marking each word with a halfword
    compresses two decisions into one unsigned score. The score's high half
    orders the high words, leaving the low half to break ties. Conversely a
    selection expands one decision into two by testing both halves of a mark.
    """
    integer = Vector("i64", minimum_static_elements=first, maximum_static_elements=last)
    lhs, rhs = ValueRef.operand("lhs"), ValueRef.operand("rhs")
    zero, zeros, all_set, ones = map(
        ValueRef.temporary, ("zero", "zeros", "all_set", "ones")
    )
    setup = (
        constant(move, zero, 0),
        register_op(splat_word, zeros, zero),
        constant(move, all_set, -1),
        register_op(splat_word, ones, all_set),
    )
    result = ValueRef.temporary("logical_mask") if complete else _RESULT
    finish = (complete(result, _RESULT),) if complete else ()

    def compare(predicate, steps):
        emit = (*setup, *steps, *finish)
        return DescriptorRule(
            source_op=vector.vector_cmpi,
            descriptor=emit[-1].descriptor,
            guards=(
                Guard.enum_attr_equals("predicate", predicate),
                Guard.value_type("lhs", integer),
            ),
            emit=emit,
        )

    # Both XOR and wrapping word subtraction have two useful properties:
    # zero denotes equal words, and a 0x80000000 operand flips just the sign.
    delta, equal, different = map(ValueRef.temporary, ("delta", "equal", "different"))
    equality = (
        register_op(difference, delta, lhs, rhs),
        register_op(words.eqz, equal, delta),
        register_op(select_half, different, ones, zeros, equal),
    )
    yield compare("eq", (*equality, register_op(lanes.eqz, result, different)))
    yield compare("ne", (*equality, register_op(lanes.lt, result, zeros, different)))

    sign, bias, signs, biased_lhs, biased_rhs = map(
        ValueRef.temporary, ("sign", "bias", "signs", "biased_lhs", "biased_rhs")
    )
    signed = (
        constant(move_sign, sign, -(1 << 31)),
        _join(zero, sign, bias),
        register_op(splat_pair, signs, bias),
        register_op(difference, biased_lhs, lhs, signs),
        register_op(difference, biased_rhs, rhs, signs),
    )
    left, right = map(ValueRef.temporary, ("left", "right"))
    for order, a, b, prefix in (
        ("s", biased_lhs, biased_rhs, signed),
        ("u", lhs, rhs, ()),
    ):
        steps = list(prefix)
        for score, x, y in ((left, a, b), (right, b, a)):
            win = ValueRef.temporary(score.field + "_win")
            steps.append(register_op(words.lt, win, y, x))
            steps.append(register_op(select_half, score, zeros, ones, win))
        for name, op, x, y in (
            ("lt", lanes.lt, left, right),
            ("le", ge_lane, right, left),
            ("gt", lanes.lt, right, left),
            ("ge", ge_lane, left, right),
        ):
            yield compare(order + name, (*steps, register_op(op, result, x, y)))

    # Select a zero word on true. Testing its two halfwords for zero then
    # sets both predicate bits for the corresponding doubleword.
    selected, mask = map(ValueRef.temporary, ("selected", "word_mask"))
    payload = Vector(
        ("i64", "f64"), minimum_static_elements=first, maximum_static_elements=last
    )
    yield DescriptorRule(
        source_op=vector.vector_select,
        descriptor=words.select,
        guards=(Guard.value_type("result", payload),),
        emit=(
            *setup,
            register_op(
                lanes.select, selected, ones, zeros, ValueRef.operand("condition")
            ),
            register_op(eqz_half, mask, selected),
            register_op(
                words.select,
                _RESULT,
                ValueRef.operand("false_value"),
                ValueRef.operand("true_value"),
                mask,
            ),
        ),
    )
