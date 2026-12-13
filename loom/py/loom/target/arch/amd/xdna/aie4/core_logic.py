# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Integer vector arithmetic, packed predicates, and selection on AIE4."""

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie import word_pairs
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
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
    ValueProject,
    ValueRef,
    Vector,
)

_RESULT = ValueRef.result("result")
_LHS = ValueRef.operand("lhs")
_RHS = ValueRef.operand("rhs")
_CONDITION = ValueRef.operand("condition")


def _shapes(width, *, wide=False):
    """A narrow byte payload still reads or writes a two-word native mask."""
    first = 1
    for bank in ("y",) if wide else ("x", "y"):
        capacity = (512 if bank == "x" else 1024) // width
        if first <= 32 and capacity == 64:
            yield bank, first, 32, True
            first = 33
        yield bank, first, capacity, False
        first = capacity + 1


def _compares(descriptor, width):
    for bank, first, last, trim in _shapes(width):
        value = Vector(
            f"i{width}", minimum_static_elements=first, maximum_static_elements=last
        )
        mask = ValueRef.temporary("native_mask") if trim else _RESULT
        for predicate in (
            "eq",
            "ne",
            "slt",
            "sle",
            "sgt",
            "sge",
            "ult",
            "ule",
            "ugt",
            "uge",
        ):
            emits = []
            if predicate in ("eq", "ne"):
                # XOR differs from zero exactly where the lane bit patterns differ.
                delta = ValueRef.temporary("difference")
                emits.append(
                    register_op(descriptor(f"vbxor.{bank}"), delta, _LHS, _RHS)
                )
                if predicate == "eq":
                    compare = descriptor(f"veqz.{width}.{bank}")
                    emits.append(register_op(compare, mask, delta))
                else:
                    # An unsigned lane is nonzero exactly when it exceeds zero.
                    zero = ValueRef.temporary("zero")
                    zeros = ValueRef.temporary("zeros")
                    compare = descriptor(f"vlt.u{width}.{bank}")
                    emits.extend(
                        (
                            constant(descriptor("mov.r"), zero, 0),
                            register_op(
                                descriptor(f"vbroadcast.32.{bank}"), zeros, zero
                            ),
                            register_op(compare, mask, zeros, delta),
                        )
                    )
            else:
                order, relation = predicate[0], predicate[1:]
                lhs, rhs = (_RHS, _LHS) if relation in ("gt", "le") else (_LHS, _RHS)
                op = "lt" if relation in ("lt", "gt") else "ge"
                compare = descriptor(f"v{op}.{order}{width}.{bank}")
                emits.append(register_op(compare, mask, lhs, rhs))
            if trim:
                emits.append(EmitRegisterSlice(mask, _RESULT))
            yield DescriptorRule(
                source_op=vector.vector_cmpi,
                descriptor=compare,
                guards=(
                    Guard.enum_attr_equals("predicate", predicate),
                    Guard.value_type("lhs", value),
                ),
                emit=tuple(emits),
            )


def _doubleword_predicates(descriptor):
    def mask(bank):
        return word_pairs.WordMask(
            eqz=descriptor(f"veqz.32.{bank}"),
            lt=descriptor(f"vlt.u32.{bank}"),
            select=descriptor(f"vsel.32.{bank}"),
        )

    # One X holds all sixteen decisions even when the payload occupies a Y.
    for bank, first, last, _ in _shapes(64):
        yield from word_pairs.vector_rules(
            first,
            last,
            words=mask(bank),
            lanes=mask("x"),
            move=descriptor("mov.r"),
            move_sign=descriptor("mov.r.long"),
            splat_word=descriptor("vbroadcast.32.x"),
            splat_pair=descriptor(f"vbroadcast.64.{bank}"),
            difference=descriptor(f"vbxor.{bank}"),
            select_half=descriptor("vsel.16.x"),
            eqz_half=descriptor("veqz.16.x"),
            ge_lane=descriptor("vge.u32.x"),
        )


def _word_pair(op):
    # A 33-64 lane predicate occupies adjacent R registers. Scalar bitwise
    # instructions address the two words independently.
    emits = []
    words = []
    for part in range(2):
        lhs = ValueRef.temporary(f"lhs_{part}")
        rhs = ValueRef.temporary(f"rhs_{part}")
        word = ValueRef.temporary(f"result_{part}")
        emits.extend(
            (
                EmitRegisterSlice(_LHS, lhs, unit_offset=part, unit_count=1),
                EmitRegisterSlice(_RHS, rhs, unit_offset=part, unit_count=1),
                register_op(op, word, lhs, rhs),
            )
        )
        words.append(word)
    return (*emits, EmitRegisterConcat(sources=words, result=_RESULT))


def _result_rule(source, width, first, last, op, emit):
    shape = Vector(
        f"i{width}", minimum_static_elements=first, maximum_static_elements=last
    )
    return DescriptorRule(
        source_op=source,
        descriptor=op,
        guards=(Guard.value_type("result", shape),),
        emit=emit,
    )


def _predicate_splats(descriptor):
    # Negating a zero/one bit fills a word with that bit. Repeat the word
    # only when the predicate spans a register pair or an X register.
    word, zero = map(ValueRef.temporary, ("word", "zero"))
    move = descriptor("mov.r")
    subtract = descriptor("sub.r")
    for first, last, place in (
        (1, 32, EmitRegisterCopy(word, _RESULT)),
        (33, 64, EmitRegisterConcat(sources=(word, word), result=_RESULT)),
        (65, 128, register_op(descriptor("vbroadcast.32.x"), _RESULT, word)),
    ):
        shape = Guard.value_type(
            "result",
            Vector("i1", minimum_static_elements=first, maximum_static_elements=last),
        )
        yield DescriptorRule(
            source_op=vector.vector_splati,
            descriptor=move,
            guards=(shape, Guard.value_exact_i64("result")),
            emit=(constant(move, word, ValueProject.exact_i64_negate("result")), place),
        )
        yield DescriptorRule(
            source_op=vector.vector_splat,
            descriptor=subtract,
            guards=(shape,),
            emit=(
                constant(move, zero, 0),
                register_op(subtract, word, zero, ValueRef.operand("scalar")),
                place,
            ),
        )


def _bitwise(descriptor, name, source):
    # Data logic treats each bit independently, including both halves of
    # each i64 lane. A Y instruction covers two adjacent X registers.
    x, y = (descriptor(f"vb{name}.{bank}") for bank in ("x", "y"))
    single = (register_op(x, _RESULT, _LHS, _RHS),)
    double = (register_op(y, _RESULT, _LHS, _RHS),)
    for width in (8, 16, 32, 64):
        lanes = 512 // width
        yield _result_rule(source, width, 1, lanes, x, single)
        yield _result_rule(source, width, lanes + 1, 2 * lanes, y, double)

    # The ALU can use all R registers even when a comparison produced the
    # mask in the high half. Keep the restricted class at the mask boundary.
    word = descriptor(f"{name}.r")
    value = ValueRef.temporary("word")
    scalar = (
        register_op(word, value, _LHS, _RHS, copy_operands=("s0", "s1")),
        EmitRegisterCopy(value, _RESULT),
    )
    yield _result_rule(source, 1, 1, 32, word, scalar)
    yield _result_rule(source, 1, 33, 64, word, _word_pair(word))
    yield _result_rule(source, 1, 65, 128, x, single)


def _extremum(op):
    # Min and max write a second, fixed comparison result. Even when the
    # source only observes the data, that live range protects overlapping
    # registers during allocation and packet scheduling.
    data, mask, lhs, rhs = (o.field_name for o in op.operands)
    return EmitDescriptorOp(
        descriptor=op,
        form=DescriptorEmitForm.OP,
        results={data: _RESULT, mask: ValueRef.temporary("comparison")},
        result_types={data: DescriptorResultType(), mask: DescriptorResultType()},
        operands={lhs: _LHS, rhs: _RHS},
    )


def _doubleword_sum(descriptor, op, bank):
    # Signed X and the 32x32 product mode select independent 64-bit
    # accumulator lanes. Disable saturation to wrap at bit 64.
    control, saturation = map(ValueRef.temporary, ("control", "saturation"))
    yield constant(descriptor("mov.rv8"), control, (1 << 9) | (3 << 3))
    yield constant(descriptor("mov.vecsat"), saturation, 0)
    if bank == "y":
        yield register_op(op, _RESULT, _LHS, _RHS, control, saturation)
    else:
        # Only the low X of each Y pair is observable.
        left, right, wide = map(ValueRef.temporary, ("left", "right", "wide"))
        prefix = descriptor("vmov.y.low")
        yield register_op(prefix, left, _LHS)
        yield register_op(prefix, right, _RHS)
        yield register_op(op, wide, left, right, control, saturation)
        yield EmitRegisterSlice(wide, _RESULT)


def _doubleword_extremum(descriptor, select, bank, order, minimum):
    # Each doubleword occupies two adjacent 32-bit lanes. Odd bits
    # describe high words. Low words break ties using unsigned order.
    unsigned_lt = ValueRef.temporary("unsigned_lt")
    low_lt = ValueRef.temporary("low_lt")
    high_le = ValueRef.temporary("high_le")
    yield register_op(descriptor(f"vlt.u32.{bank}"), unsigned_lt, _LHS, _RHS)
    yield EmitRegisterCopy(unsigned_lt, low_lt, result_type=Scalar("i32"))
    high_lt = low_lt
    if order == "s":
        high_lt = ValueRef.temporary("high_lt")
        yield register_op(descriptor(f"vlt.s32.{bank}"), high_lt, _LHS, _RHS)
    yield register_op(descriptor(f"vge.{order}32.{bank}"), high_le, _RHS, _LHS)

    # At each odd bit, (high_lt | (low_lt << 1)) & high_le takes the
    # low word into account only when the high words match. Replicate
    # each winning odd bit to its even neighbor so both words move together.
    odd = ValueRef.temporary("odd")
    right = ValueRef.temporary("right")
    aligned = ValueRef.temporary("aligned")
    either = ValueRef.temporary("either")
    allowed = ValueRef.temporary("allowed")
    high = ValueRef.temporary("high")
    low = ValueRef.temporary("low")
    both = ValueRef.temporary("both")
    yield constant(descriptor("mov.r.long"), odd, ~0x55555555)
    yield constant(descriptor("mov.r"), right, -1)
    yield register_op(descriptor("add.r"), aligned, low_lt, low_lt)
    yield register_op(
        descriptor("or.r"), either, high_lt, aligned, copy_operands=("s0",)
    )
    yield register_op(descriptor("and.r"), allowed, high_le, odd, copy_operands=("s0",))
    yield register_op(descriptor("and.r"), high, either, allowed)
    yield register_op(descriptor("lshl.r"), low, high, right)
    yield register_op(descriptor("or.r"), both, high, low)
    less, other = (_LHS, _RHS) if minimum else (_RHS, _LHS)
    yield register_op(select, _RESULT, other, less, both, copy_operands=("sel",))


def _arithmetic(descriptor, width):
    lanes = 512 // width
    for bank, first, last in (("x", 1, lanes), ("y", lanes + 1, 2 * lanes)):
        for source, name in (
            (vector.vector_addi, "vadd"),
            (vector.vector_subi, "vsub"),
        ):
            if width == 64:
                op = descriptor(f"{name}.int.y")
                emit = tuple(_doubleword_sum(descriptor, op, bank))
            else:
                op = descriptor(f"{name}.{width}.{bank}")
                emit = (register_op(op, _RESULT, _LHS, _RHS),)
            yield _result_rule(source, width, first, last, op, emit)
        for source, name, order in (
            (vector.vector_maxsi, "max", "s"),
            (vector.vector_maxui, "max", "u"),
            (vector.vector_minsi, "min", "s"),
            (vector.vector_minui, "min", "u"),
        ):
            if width == 64:
                op = descriptor(f"vsel.32.{bank}")
                emit = tuple(
                    _doubleword_extremum(descriptor, op, bank, order, name == "min")
                )
            else:
                op = descriptor(f"v{name}.{order}{width}.{bank}")
                emit = (_extremum(op),)
            yield _result_rule(source, width, first, last, op, emit)


def logic_rules(descriptor):
    yield from _predicate_splats(descriptor)
    for name, op in (
        ("and", vector.vector_andi),
        ("or", vector.vector_ori),
        ("xor", vector.vector_xori),
    ):
        yield from _bitwise(descriptor, name, op)
    for width, elements in (
        (8, ("i8", "f8E4M3", "f8E5M2")),
        (16, ("i16", "f16", "bf16")),
        (32, ("i32",)),
    ):
        yield from _arithmetic(descriptor, width)
        yield from _compares(descriptor, width)
        yield from _selects(descriptor, width, elements)
    yield from _arithmetic(descriptor, 64)
    yield from _doubleword_predicates(descriptor)
    # F32 arithmetic keeps its live payload in a Y pair even for short vectors.
    yield from _selects(descriptor, 32, ("f32",), wide=True)


def _selects(descriptor, width, elements, *, wide=False):
    for bank, first, last, extend in _shapes(width, wide=wide):
        select = descriptor(f"vsel.{width}.{bank}")
        emits = []
        mask = _CONDITION
        if extend:
            # Inactive high lanes never escape the result's logical shape.
            mask = ValueRef.temporary("native_mask")
            emits.append(
                EmitRegisterConcat(
                    sources=(_CONDITION, _CONDITION), result=mask, unit_count=2
                )
            )
        emits.append(
            register_op(
                select,
                _RESULT,
                ValueRef.operand("false_value"),
                ValueRef.operand("true_value"),
                mask,
                copy_operands=("sel",) if extend or last == 128 else (),
            )
        )
        yield DescriptorRule(
            source_op=vector.vector_select,
            descriptor=select,
            guards=(
                Guard.value_type(
                    "result",
                    Vector(
                        elements,
                        minimum_static_elements=first,
                        maximum_static_elements=last,
                    ),
                ),
            ),
            emit=tuple(emits),
        )
