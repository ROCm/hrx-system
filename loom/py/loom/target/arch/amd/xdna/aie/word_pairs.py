# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License, Version 2.0, with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""64-bit payloads and predicates on scalar and vector AIE word pairs."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product

from loom.dialect.scalar import arithmetic, bitwise, comparison, conversion
from loom.dialect.scf import defs as scf
from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import (
    constant,
    increment,
    register_op,
    trailing_zero_steps,
)
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterCopy,
    EmitRegisterSlice,
    Guard,
    Scalar,
    SourceNode,
    SourceValueKind,
    ValueProject,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor, OperandRole

_I64 = Scalar("i64")
_RESULT = ValueRef.result("result")


def _word_product_inputs(word, move, broadcast):
    """Supply the low word of each factor after separate range checks."""
    fields = ("lhs", "rhs")
    yield (
        fields,
        tuple(Guard.exact_lane_origin_type(field, word) for field in fields),
        (),
        tuple(ValueRef.exact_lane_origin_operand(field) for field in fields),
    )

    # Keep the broadcast on the same physical port for either source order.
    scalar, splat = map(ValueRef.temporary, ("factor", "factors"))
    expand = register_op(broadcast, splat, scalar)
    for lanes, factor in (fields, fields[::-1]):
        guard = Guard.exact_lane_origin_type(lanes, word)
        inputs = (ValueRef.exact_lane_origin_operand(lanes), splat)
        bits = ValueProject.exact_i64_i32_word(factor, word_index=0)
        low = EmitRegisterSlice(
            ValueRef.uniform_element_origin_operand(factor), scalar, unit_count=1
        )
        for origin, materialize in (
            (Guard.value_exact_i64(factor), constant(move, scalar, bits)),
            (Guard.uniform_element_origin_type(factor, _I64), low),
        ):
            yield (lanes, factor), (guard, origin), (materialize, expand), inputs


def packed_word_rules(
    multiply,
    project,
    *,
    move: Descriptor,
    broadcast: Descriptor,
    minimum_wrapping_lanes: int,
) -> Iterator[DescriptorRule]:
    """Select packed word products and projections of doubleword lanes."""
    # The low word is independent of how the two inputs are signed. For
    # short vectors, unrolled scalar products cost less than packing.
    words = Vector(
        "i32",
        minimum_static_elements=minimum_wrapping_lanes,
        maximum_static_elements=16,
    )
    operation, emits = multiply(
        (ValueRef.operand("lhs"), ValueRef.operand("rhs")),
        (False, False),
        wide=True,
        low_word=True,
    )
    yield DescriptorRule(
        source_op=vector.vector_muli,
        descriptor=operation,
        guards=(Guard.value_type("result", words),),
        emit=emits,
        report_key="integer_product.wrapping",
    )
    for first, last in ((1, 8), (9, 16)):
        wide = last > 8
        word = Vector(
            "i32", minimum_static_elements=first, maximum_static_elements=last
        )
        pair = Vector(
            "i64", minimum_static_elements=first, maximum_static_elements=last
        )
        # The range in the extended domain chooses the sign on each port.
        for fields, origins, setup, inputs in _word_product_inputs(
            word, move, broadcast
        ):
            for signs in product((False, True), repeat=2):
                guards = [Guard.value_type("result", pair), *origins]
                for field, signed in zip(fields, signs, strict=True):
                    bounds = (
                        (-(1 << 31), (1 << 31) - 1) if signed else (0, (1 << 32) - 1)
                    )
                    guards.append(Guard.value_i64_range(field, *bounds))
                operation, emits = multiply(inputs, signs, wide)
                yield DescriptorRule(
                    source_op=vector.vector_muli,
                    descriptor=operation,
                    guards=tuple(guards),
                    emit=(*setup, *emits),
                    report_key="integer_product.widening",
                )

        guards = (Guard.value_type("input", pair), Guard.value_type("result", word))
        # Either shift by one word followed by truncation extracts the
        # original high bits. The product itself may have any number of users.
        emits = project(ValueRef.operand("lhs", source_node="shift"), wide, True)
        for shift in (vector.vector_shrui, vector.vector_shrsi):
            yield DescriptorRule(
                source_op=vector.vector_trunci,
                descriptor=emits[-1].descriptor,
                priority=1,
                guards=guards,
                source_nodes=(
                    SourceNode.exclusive_definition(
                        "shift",
                        source_op=shift,
                        parent_operand=ValueRef.operand("input"),
                        node_result=_RESULT,
                        guards=(Guard.value_i64_range("rhs", 32, 32),),
                    ),
                ),
                emit=emits,
                report_key="integer_projection.high_word",
            )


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


class _Words:
    """Collect scalar instructions over temporary words in a generated rule."""

    def __init__(self, move: Descriptor):
        self.move = move
        self.steps: list[EmitDescriptorOp] = []

    def literal(self, name: str, bits: int) -> ValueRef:
        value = ValueRef.temporary(name)
        self.steps.append(constant(self.move, value, bits))
        return value

    def apply(self, name: str, descriptor: Descriptor, *inputs: ValueRef) -> ValueRef:
        value = ValueRef.temporary(name)
        self.steps.append(register_op(descriptor, value, *inputs))
        return value


def multiply(
    *,
    move: Descriptor,
    halfword: Descriptor,
    shift: Descriptor,
    product: Descriptor,
    accumulate: Descriptor,
    add: Descriptor,
) -> DescriptorRule:
    """Form the wrapping product from two low words and two cross products."""
    left, left_low, left_high = split(ValueRef.operand("lhs"), "lhs")
    right, right_low, right_high = split(ValueRef.operand("rhs"), "rhs")
    words = _Words(move)
    down = words.literal("down", -16)
    a = words.apply("left_low16", halfword, left_low)
    b = words.apply("left_high16", shift, left_low, down)
    c = words.apply("right_low16", halfword, right_low)
    d = words.apply("right_high16", shift, right_low, down)
    low = words.apply("low", product, left_low, right_low)

    # In base 2^16 the middle column is b*c + a*d + (a*c >> 16).
    # Each MAC fits a word if we peel off the carry before adding a*d.
    ac = words.apply("ac", product, a, c)
    carry = words.apply("carry", shift, ac, down)
    first = words.apply("first", accumulate, carry, b, c)
    residue = words.apply("residue", halfword, first)
    second = words.apply("second", accumulate, residue, a, d)
    first_carry = words.apply("first_carry", shift, first, down)
    upper = words.apply("upper", accumulate, first_carry, b, d)
    cross = words.apply("cross", accumulate, upper, left_low, right_high)
    both = words.apply("both", accumulate, cross, left_high, right_low)
    second_carry = words.apply("second_carry", shift, second, down)
    high = words.apply("high", add, both, second_carry)
    return DescriptorRule(
        source_op=arithmetic.scalar_muli,
        descriptor=product,
        guards=(Guard.value_type("result", _I64),),
        emit=(*left, *right, *words.steps, _join(low, high, _RESULT)),
    )


def shifts(
    *,
    move: Descriptor,
    logical: Descriptor,
    signed: Descriptor,
    subtract: Descriptor,
    add_immediate: Descriptor,
    bit_and: Descriptor,
    bit_or: Descriptor,
    less_than: Descriptor,
    select: Descriptor,
) -> Iterator[DescriptorRule]:
    """Mirror the same two-word shift around the word supplying the fill."""
    slices, low, high = split(ValueRef.operand("lhs"), "lhs")
    count = ValueRef.temporary("count")
    read_count = EmitRegisterSlice(ValueRef.operand("rhs"), count, unit_count=1)
    cross = ValueRef.temporary("cross_count")
    for op in (bitwise.scalar_shli, bitwise.scalar_shrui, bitwise.scalar_shrsi):
        left = op is bitwise.scalar_shli
        shift = signed if op is bitwise.scalar_shrsi else logical
        # Bits pass from the primary word to its neighbor. Only the primary
        # shift can sign-extend, and only when shifting right.
        primary, neighbor = (low, high) if left else (high, low)
        for bounds, priority in (
            ((32, 32), 3),
            ((1, 31), 2),
            ((0, 31), 1),
            ((32, 63), 1),
            (None, 0),
        ):
            words = _Words(move)
            guards = (Guard.value_type("result", _I64),)
            if bounds:
                guards += (Guard.value_i64_range("rhs", *bounds),)
            whole = bounds is not None and bounds[0] == 32
            inputs = (slices[0 if left else 1],) if whole else slices
            if bounds != (32, 32):
                inputs += (read_count,)
            if bounds is None or whole:
                if shift is signed:
                    sign = words.literal("sign", -31)
                    fill = words.apply("fill", signed, primary, sign)
                else:
                    fill = words.literal("fill", 0)
            if whole:
                source, destination = fill, primary
                if bounds != (32, 32):
                    if left:
                        words.steps.append(increment(add_immediate, cross, count, -32))
                    else:
                        width = words.literal("width", 32)
                        words.steps.append(register_op(subtract, cross, width, count))
                    destination = words.apply("shifted", shift, primary, cross)
            else:
                distance = count
                if bounds is None:
                    mask = words.literal("mask", 31)
                    distance = words.apply("distance", bit_and, count, mask)
                if not left:
                    zero = words.literal("zero", 0)
                    distance = words.apply("negative", subtract, zero, distance)
                shifted = words.apply("shifted", shift, primary, distance)
                base = words.apply("base", logical, neighbor, distance)
                crossing = primary
                delta = -32 if left else 32
                if bounds != (1, 31):
                    # A single LSHL by 32 wraps. Split the crossing shift
                    # into 1 + (31 - distance) so count zero contributes zero.
                    unit = -1 if left else 1
                    first = words.literal("first", unit)
                    crossing = words.apply("partial", logical, primary, first)
                    delta -= unit
                words.steps.append(increment(add_immediate, cross, distance, delta))
                bits = words.apply("crossing", logical, crossing, cross)
                merged = words.apply("merged", bit_or, base, bits)
                source, destination = shifted, merged
                if bounds is None:
                    width = words.literal("width", 32)
                    small = words.apply("small", less_than, count, width)
                    source = ValueRef.temporary("source")
                    destination = ValueRef.temporary("destination")
                    words.steps.extend(
                        select_words(select, 1, source, shifted, fill, small)
                    )
                    words.steps.extend(
                        select_words(select, 1, destination, merged, shifted, small)
                    )
            result = (
                _join(source, destination, _RESULT)
                if left
                else _join(destination, source, _RESULT)
            )
            yield DescriptorRule(
                source_op=op,
                descriptor=words.steps[-1].descriptor,
                priority=priority,
                guards=guards,
                emit=(*inputs, *words.steps, result),
            )


def counts(
    *,
    move: Descriptor,
    leading: Descriptor,
    population: Descriptor,
    add: Descriptor,
    add_immediate: Descriptor,
    bit_xor: Descriptor,
    bit_and: Descriptor,
    select: Descriptor,
) -> Iterator[DescriptorRule]:
    slices, low, high = split(ValueRef.operand("input"), "input")
    zero = ValueRef.temporary("zero")
    count = ValueRef.temporary("count")
    first, second = ValueRef.temporary("first"), ValueRef.temporary("second")
    extended = ValueRef.temporary("extended")
    active = ValueRef.temporary("active")
    # Native counts issue independently. Trailing zeros take a sequence of
    # word operations, so choose the word first and count just once.
    for op, steps in (
        (
            bitwise.scalar_ctpopi,
            (
                register_op(population, first, low),
                register_op(population, second, high),
                register_op(add, count, first, second),
            ),
        ),
        (
            bitwise.scalar_ctlzi,
            (
                register_op(leading, first, low),
                register_op(leading, second, high),
                increment(add_immediate, extended, first, 32),
                *select_words(select, 1, count, second, extended, high),
            ),
        ),
        (
            bitwise.scalar_cttzi,
            (
                *select_words(select, 1, active, low, high, low),
                *trailing_zero_steps(
                    active, first, move, add_immediate, bit_xor, bit_and, population
                ),
                increment(add_immediate, extended, first, 32),
                *select_words(select, 1, count, first, extended, low),
            ),
        ),
    ):
        yield DescriptorRule(
            source_op=op,
            descriptor=steps[-1].descriptor,
            guards=(Guard.value_type("result", _I64),),
            emit=(
                *slices,
                constant(move, zero, 0),
                *steps,
                _join(count, zero, _RESULT),
            ),
            report_key="integer_count.scalar.i64_words",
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

    # Widening and shifting a word leave disjoint payloads. The value facts
    # make OR and XOR of those fields a register composition with no ALU work.
    for op in (bitwise.scalar_ori, bitwise.scalar_xori):
        for bottom, top in (("lhs", "rhs"), ("rhs", "lhs")):
            yield DescriptorRule(
                source_op=op,
                priority=1,
                guards=(
                    Guard.value_type("result", _I64),
                    # Reject overlapping words with a divisibility fact before
                    # the low range can trigger symbolic proofs through selects.
                    Guard.value_divisible_by(top, 2**32),
                    Guard.value_i64_range(bottom, 0, 2**32 - 1),
                ),
                emit=(
                    EmitRegisterSlice(ValueRef.operand(bottom), low, unit_count=1),
                    EmitRegisterSlice(
                        ValueRef.operand(top), high, unit_offset=1, unit_count=1
                    ),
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


def vector_extrema(
    first: int,
    last: int,
    *,
    unsigned_lt: Descriptor,
    signed_lt: Descriptor,
    unsigned_ge: Descriptor,
    signed_ge: Descriptor,
    select: Descriptor,
    move: Descriptor,
    move_long: Descriptor,
    add: Descriptor,
    bit_or: Descriptor,
    bit_and: Descriptor,
    shift: Descriptor,
) -> Iterator[DescriptorRule]:
    """Select both words of a winning lane directly with a native word mask."""
    integer = Vector("i64", minimum_static_elements=first, maximum_static_elements=last)
    lhs, rhs = ValueRef.operand("lhs"), ValueRef.operand("rhs")
    word_lt = ValueRef.temporary("unsigned_lt")
    low_lt = ValueRef.temporary("low_lt")
    high_le = ValueRef.temporary("high_le")
    odd = ValueRef.temporary("odd")
    right = ValueRef.temporary("right")
    aligned = ValueRef.temporary("aligned")
    either = ValueRef.temporary("either")
    allowed = ValueRef.temporary("allowed")
    high = ValueRef.temporary("high")
    low = ValueRef.temporary("low")
    both = ValueRef.temporary("both")
    for minimum, maximum, less, at_least in (
        (vector.vector_minsi, vector.vector_maxsi, signed_lt, signed_ge),
        (vector.vector_minui, vector.vector_maxui, None, unsigned_ge),
    ):
        # Odd mask bits describe high words. Low words always compare
        # unsigned and only break ties between equal high words.
        steps = [
            register_op(unsigned_lt, word_lt, lhs, rhs),
            EmitRegisterCopy(word_lt, low_lt, result_type=Scalar("i32")),
        ]
        high_lt = low_lt
        if less is not None:
            high_lt = ValueRef.temporary("high_lt")
            steps.append(register_op(less, high_lt, lhs, rhs))
        # (high_lt | (low_lt << 1)) & high_le decides each odd bit.
        # Copy it down to its even neighbor so both words move together.
        steps.extend(
            (
                register_op(at_least, high_le, rhs, lhs),
                constant(move_long, odd, ~0x55555555),
                constant(move, right, -1),
                register_op(add, aligned, low_lt, low_lt),
                register_op(
                    bit_or,
                    either,
                    high_lt,
                    aligned,
                    copy_operands=("s0",) if less is not None else (),
                ),
                register_op(bit_and, allowed, high_le, odd, copy_operands=("s0",)),
                register_op(bit_and, high, either, allowed),
                register_op(shift, low, high, right),
                register_op(bit_or, both, high, low),
            )
        )
        for source, on_true, on_false in ((minimum, lhs, rhs), (maximum, rhs, lhs)):
            yield DescriptorRule(
                source_op=source,
                descriptor=select,
                guards=(Guard.value_type("result", integer),),
                emit=(
                    *steps,
                    register_op(
                        select, _RESULT, on_false, on_true, both, copy_operands=("sel",)
                    ),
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
