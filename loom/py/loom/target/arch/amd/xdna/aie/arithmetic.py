# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Word arithmetic and register operations shared by the AIE core contracts."""

from collections.abc import Callable, Iterator

from loom.dialect.index import defs as index
from loom.dialect.scalar import arithmetic as integer
from loom.dialect.scalar import bitwise, conversion
from loom.dialect.scf import defs as scf
from loom.dsl import Op
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    GuardDiagnostic,
    Scalar,
    SourceValueKind,
    TypePattern,
    ValueProject,
    ValueRef,
    ValueTypeProject,
    i64_attr_range_diagnostic,
)
from loom.target.low_descriptors import Descriptor, OperandRole

_INDEX = Scalar("index")
_OFFSET = Scalar("offset")
_I1 = Scalar("i1")
_I32_MAX = (1 << 31) - 1


def constant(
    descriptor: Descriptor,
    result: ValueRef,
    bits: int | ValueProject | AttrProject | ValueTypeProject,
) -> EmitDescriptorOp:
    (immediate,) = descriptor.immediates
    return EmitDescriptorOp(
        descriptor=descriptor,
        results={"dst": result},
        result_types={"dst": DescriptorResultType()},
        immediates={immediate.field_name: bits},
        form=DescriptorEmitForm.CONST,
    )


def register_op(
    descriptor: Descriptor,
    result: ValueRef,
    *operands: ValueRef,
    copy_operands: tuple[str, ...] = (),
) -> EmitDescriptorOp:
    output = descriptor.operands[0].field_name
    fields = (
        o.field_name for o in descriptor.operands if o.role is OperandRole.OPERAND
    )
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands=dict(zip(fields, operands, strict=True)),
        copy_operands=copy_operands,
        results={output: result},
        result_types={output: DescriptorResultType()}
        if result.kind is SourceValueKind.TEMPORARY
        else None,
        form=DescriptorEmitForm.OP,
    )


def word_constants(short: Descriptor, word: Descriptor) -> Iterator[DescriptorRule]:
    """Preserves scalar payload bits, preferring the short signed move."""

    def rule(descriptor, guards, bits):
        return DescriptorRule(
            source_op=conversion.scalar_constant,
            descriptor=descriptor,
            guards=guards,
            emit=(
                EmitDescriptorOp(
                    descriptor=descriptor,
                    results={"dst": ValueRef.result("result")},
                    immediates={"i": bits},
                    form=DescriptorEmitForm.CONST,
                ),
            ),
        )

    yield rule(
        short,
        (
            Guard.value_type("result", _I1),
            Guard.value_exact_i64("result"),
            Guard.value_i64_range("result", 0, 1),
        ),
        ValueProject.exact_i64("result"),
    )
    for width in (8, 16, 32):
        limit = 1 << (width - 1)
        for descriptor in (short, word):
            (field,) = descriptor.immediates
            minimum, maximum = (
                max(-limit, field.signed_min),
                min(limit - 1, field.unsigned_max),
            )
            yield rule(
                descriptor,
                (
                    Guard.attr_kind("value", "i64"),
                    Guard.value_type("result", Scalar(f"i{width}")),
                    Guard.i64_range("value", minimum, maximum),
                ),
                AttrProject.direct("value"),
            )
            if minimum == -limit and maximum == limit - 1:
                break
    for element in ("f8E4M3", "f8E5M2", "f16", "bf16", "f32"):
        yield rule(
            word,
            (
                Guard.attr_kind("value", "f64"),
                Guard.value_type("result", Scalar(element)),
                Guard.value_exact_float("result"),
            ),
            ValueProject.float_as_f32_i32("result")
            if element == "f32"
            else ValueProject.float_bits("result"),
        )


def word_select(descriptor: Descriptor, element: TypePattern) -> DescriptorRule:
    """Constrains the condition to the fixed predicate register."""
    return DescriptorRule(
        source_op=scf.scf_select,
        descriptor=descriptor,
        guards=(
            Guard.value_type("condition", _I1),
            *(
                Guard.value_type(field, element)
                for field in ("true_value", "false_value", "result")
            ),
        ),
        emit=(
            register_op(
                descriptor,
                ValueRef.result("result"),
                ValueRef.operand("true_value"),
                ValueRef.operand("false_value"),
                ValueRef.operand("condition"),
                copy_operands=(descriptor.operands[-1].field_name,),
            ),
        ),
    )


def address_constants(short: Descriptor, word: Descriptor) -> Iterator[DescriptorRule]:
    """Uses short signed moves first and preserves all 32 bits of an offset."""
    (small,) = short.immediates
    index_range = (-1 - _I32_MAX, _I32_MAX)
    offset_range = (0, (1 << 32) - 1)
    # A short encoding competes for selection. A rejected source literal
    # needs the range of the carrier, regardless of which encoding failed.
    for descriptor, element, encoding_range, carrier_range in (
        (short, _INDEX, (small.signed_min, small.unsigned_max), index_range),
        (short, _OFFSET, (0, small.unsigned_max), offset_range),
        (word, _INDEX, index_range, index_range),
        (word, _OFFSET, offset_range, offset_range),
    ):
        bits = (
            ValueProject.exact_i64_i32_word("result", word_index=0)
            if descriptor is word and element == _OFFSET
            else AttrProject.direct("value")
        )
        yield DescriptorRule(
            source_op=index.index_constant,
            descriptor=descriptor,
            guards=(
                Guard.attr_kind("value", "i64"),
                Guard.value_type("result", element),
                Guard.i64_range(
                    "value",
                    *encoding_range,
                    diagnostic=GuardDiagnostic(
                        ref=i64_attr_range_diagnostic("value", *carrier_range)
                    ),
                ),
            ),
            emit=(
                EmitDescriptorOp(
                    descriptor=descriptor,
                    results={"dst": ValueRef.result("result")},
                    immediates={"i": bits},
                    form=DescriptorEmitForm.CONST,
                ),
            ),
        )


def binary(
    source_op: Op, element: TypePattern, descriptor: Descriptor
) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=tuple(
            Guard.value_type(field, element) for field in ("lhs", "rhs", "result")
        ),
        emit=(
            register_op(
                descriptor,
                ValueRef.result("result"),
                ValueRef.operand("lhs"),
                ValueRef.operand("rhs"),
            ),
        ),
    )


def increment(
    descriptor: Descriptor, result: ValueRef, value: ValueRef, delta: int
) -> EmitDescriptorOp:
    """Add an encodable literal to an intermediate word without writing carry."""
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands={"s0": value},
        results={"dst": result},
        result_types={"dst": DescriptorResultType()},
        immediates={"imm": delta},
        form=DescriptorEmitForm.OP,
    )


def trailing_zero_steps(
    value: ValueRef,
    result: ValueRef,
    move: Descriptor,
    add_immediate: Descriptor,
    bit_xor: Descriptor,
    bit_and: Descriptor,
    popcount: Descriptor,
) -> tuple[EmitDescriptorOp, ...]:
    """(~x & (x - 1)) has one bit per trailing zero, including all 32 at zero."""
    ones, inverted, previous, mask = (
        ValueRef.temporary(name)
        for name in ("all_ones", "inverted", "previous", "mask")
    )
    return (
        constant(move, ones, -1),
        register_op(bit_xor, inverted, value, ones),
        increment(add_immediate, previous, value, -1),
        register_op(bit_and, mask, inverted, previous),
        register_op(popcount, result, mask),
    )


def trailing_zeros(
    op: Op,
    element: TypePattern,
    move: Descriptor,
    add_immediate: Descriptor,
    bit_xor: Descriptor,
    bit_and: Descriptor,
    popcount: Descriptor,
) -> DescriptorRule:
    return DescriptorRule(
        source_op=op,
        descriptor=popcount,
        guards=(Guard.value_type("result", element),),
        emit=trailing_zero_steps(
            ValueRef.operand("input"),
            ValueRef.result("result"),
            move,
            add_immediate,
            bit_xor,
            bit_and,
            popcount,
        ),
    )


def right_shift_rules(
    op: Op,
    element: TypePattern,
    shift: Descriptor,
    *,
    move: Descriptor,
    subtract: Descriptor,
) -> tuple[DescriptorRule, DescriptorRule]:
    """A negative AIE shift count shifts right. Fold a literal at generation."""
    lhs, rhs = ValueRef.operand("lhs"), ValueRef.operand("rhs")
    count = ValueRef.temporary("negative_shift")
    zero = ValueRef.temporary("zero")
    guards = tuple(Guard.value_type(f, element) for f in ("lhs", "rhs", "result"))
    apply = register_op(shift, ValueRef.result("result"), lhs, count)
    return (
        DescriptorRule(
            source_op=op,
            descriptor=shift,
            priority=1,
            guards=(
                *guards,
                Guard.value_exact_i64("rhs"),
                Guard.value_i64_range("rhs", 0, 31),
            ),
            emit=(constant(move, count, ValueProject.exact_i64_negate("rhs")), apply),
        ),
        DescriptorRule(
            source_op=op,
            descriptor=shift,
            guards=guards,
            emit=(
                constant(move, zero, 0),
                register_op(subtract, count, zero, rhs),
                apply,
            ),
        ),
    )


def word_arithmetic(
    *,
    move: Descriptor,
    add: Descriptor,
    subtract: Descriptor,
    multiply: Descriptor,
    accumulate: Descriptor,
    bit_and: Descriptor,
    bit_or: Descriptor,
    bit_xor: Descriptor,
) -> Iterator[DescriptorRule]:
    """Operations whose low result bits depend only on the low operand bits."""
    for op, descriptor in ((index.index_add, add), (index.index_sub, subtract)):
        for element in (_INDEX, _OFFSET):
            yield binary(op, element, descriptor)
    yield binary(index.index_mul, _INDEX, multiply)
    yield multiply_add(index.index_madd, _INDEX, accumulate)
    yield DescriptorRule(
        source_op=index.index_scale,
        descriptor=multiply,
        guards=(
            Guard.value_type("index", _INDEX),
            Guard.value_type("stride", _OFFSET),
            Guard.value_type("result", _OFFSET),
            Guard.value_unsigned_bit_count("result", 32),
        ),
        emit=(
            register_op(
                multiply,
                ValueRef.result("result"),
                ValueRef.operand("index"),
                ValueRef.operand("stride"),
            ),
        ),
    )

    payload = Scalar(("i8", "i16", "i32"))
    for op, descriptor, predicate in (
        (integer.scalar_addi, add, bit_xor),
        (integer.scalar_subi, subtract, bit_xor),
        (integer.scalar_muli, multiply, bit_and),
    ):
        yield binary(op, payload, descriptor)
        # Select and branch test the whole register. Arithmetic modulo two
        # must leave a canonical zero or one, even for true + true.
        yield binary(op, _I1, predicate)
    yield multiply_add(integer.scalar_fmai, payload, accumulate)
    zero = ValueRef.temporary("zero")
    yield DescriptorRule(
        source_op=integer.scalar_negi,
        descriptor=subtract,
        guards=(Guard.value_type("input", payload),),
        emit=(
            constant(move, zero, 0),
            register_op(
                subtract, ValueRef.result("result"), zero, ValueRef.operand("input")
            ),
        ),
    )
    for address_op, scalar_op, descriptor in (
        (index.index_andi, bitwise.scalar_andi, bit_and),
        (index.index_ori, bitwise.scalar_ori, bit_or),
        (index.index_xori, bitwise.scalar_xori, bit_xor),
    ):
        yield binary(address_op, _INDEX, descriptor)
        yield binary(scalar_op, Scalar(("i1", "i8", "i16", "i32")), descriptor)


def multiply_add(
    source_op: Op, element: TypePattern, descriptor: Descriptor
) -> DescriptorRule:
    return DescriptorRule(
        source_op=source_op,
        descriptor=descriptor,
        guards=tuple(
            Guard.value_type(field, element) for field in ("a", "b", "c", "result")
        ),
        emit=(
            register_op(
                descriptor,
                ValueRef.result("result"),
                *(ValueRef.operand(field) for field in ("c", "a", "b")),
                copy_operands=("a0",),
            ),
        ),
    )


def word_comparisons(
    source_op: Op,
    elements: tuple[TypePattern, ...],
    select: Callable[[str], Descriptor],
) -> Iterator[DescriptorRule]:
    """Tests a known zero directly and reverses operands for LE and GT."""

    def compare(element, predicate, native, fields, zero=None):
        descriptor = select(native)
        guards = (
            Guard.enum_attr_equals("predicate", predicate),
            Guard.value_type("lhs", element),
            Guard.value_type("rhs", element),
            Guard.value_type("result", _I1),
        )
        if zero:
            guards += (Guard.value_exact_i64(zero), Guard.value_i64_range(zero, 0, 0))
        return DescriptorRule(
            source_op=source_op,
            descriptor=descriptor,
            guards=guards,
            emit=(
                register_op(
                    descriptor,
                    ValueRef.result("result"),
                    *(ValueRef.operand(f) for f in fields),
                ),
            ),
        )

    for element in elements:
        for predicate in ("eq", "ne"):
            for value, zero in (("lhs", "rhs"), ("rhs", "lhs")):
                yield compare(element, predicate, predicate + "z", (value,), zero)
    for element in elements:
        for predicate in ("eq", "ne"):
            yield compare(element, predicate, predicate, ("lhs", "rhs"))
        for sign in ("s", "u"):
            for predicate, native, swap in (
                ("lt", "lt", False),
                ("le", "ge", True),
                ("gt", "lt", True),
                ("ge", "ge", False),
            ):
                fields = ("rhs", "lhs") if swap else ("lhs", "rhs")
                yield compare(element, sign + predicate, sign + native, fields)
