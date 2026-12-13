# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Integer vector arithmetic, packed predicates, and selection on AIE4."""

from loom.dialect.vector import defs as vector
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


def _bitwise(descriptor, name, source, mask_aliases):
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
    pair = _word_pair(word)
    for mask_op in (source, *mask_aliases):
        yield _result_rule(mask_op, 1, 1, 32, word, scalar)
        yield _result_rule(mask_op, 1, 33, 64, word, pair)
        yield _result_rule(mask_op, 1, 65, 128, x, single)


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


def _arithmetic(descriptor, width):
    lanes = 512 // width
    for bank, first, last in (("x", 1, lanes), ("y", lanes + 1, 2 * lanes)):
        for source, name in (
            (vector.vector_addi, "vadd"),
            (vector.vector_subi, "vsub"),
        ):
            op = descriptor(f"{name}.{width}.{bank}")
            emit = (register_op(op, _RESULT, _LHS, _RHS),)
            yield _result_rule(source, width, first, last, op, emit)
        for source, name in (
            (vector.vector_maxsi, "vmax.s"),
            (vector.vector_maxui, "vmax.u"),
            (vector.vector_minsi, "vmin.s"),
            (vector.vector_minui, "vmin.u"),
        ):
            op = descriptor(f"{name}{width}.{bank}")
            yield _result_rule(source, width, first, last, op, (_extremum(op),))


def logic_rules(descriptor):
    # Signed i1 orders true (-1) below false. Addition and subtraction
    # wrap modulo two, independently in each packed predicate bit.
    for name, op, aliases in (
        ("and", vector.vector_andi, (vector.vector_minui, vector.vector_maxsi)),
        ("or", vector.vector_ori, (vector.vector_maxui, vector.vector_minsi)),
        ("xor", vector.vector_xori, (vector.vector_addi, vector.vector_subi)),
    ):
        yield from _bitwise(descriptor, name, op, aliases)
    for width, elements in (
        (8, ("i8", "f8E4M3", "f8E5M2")),
        (16, ("i16", "f16", "bf16")),
        (32, ("i32",)),
    ):
        yield from _arithmetic(descriptor, width)
        yield from _compares(descriptor, width)
        yield from _selects(descriptor, width, elements)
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
