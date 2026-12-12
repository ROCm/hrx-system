# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Read and update scalar lanes in native vector views."""

from collections.abc import Iterator

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import constant, register_op
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    TypePattern,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor

_RESULT = ValueRef.result("result")
_SOURCE = ValueRef.operand("source")
_INDEX = ValueRef.operand("indices")


def extract_immediate(
    op: Descriptor, source: ValueRef, lane: int | AttrProject
) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=op,
        results={"dst": _RESULT},
        operands={"s1": source},
        immediates={"idx": lane},
        form=DescriptorEmitForm.OP,
    )


def _static(op, types, first, count, setup, source):
    lane = (
        AttrProject.i64_array_element_plus_literal(
            "static_indices", element=0, literal=-first
        )
        if first
        else AttrProject.i64_array_element("static_indices", element=0)
    )
    return DescriptorRule(
        source_op=vector.vector_extract,
        descriptor=op,
        guards=(
            *types,
            Guard.operand_segment_count("indices", 0),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range(
                "static_indices", 0, first, first + count - 1
            ),
        ),
        emit=(*setup, extract_immediate(op, source, lane)),
    )


def _dynamic(op, types, emit):
    dynamic = -(1 << 63)
    return DescriptorRule(
        source_op=vector.vector_extract,
        descriptor=op,
        guards=(
            *types,
            Guard.value_type("indices", Scalar("index")),
            Guard.operand_segment_count("indices", 1),
            Guard.i64_array_count("static_indices", 1),
            Guard.i64_array_element_range("static_indices", 0, dynamic, dynamic),
        ),
        emit=tuple(emit),
    )


def view_extracts(
    source_type: TypePattern,
    result_type: TypePattern,
    lanes: int,
    immediate: Descriptor,
    register: Descriptor | None = None,
    *,
    low_view: bool = False,
) -> Iterator[DescriptorRule]:
    """Index the live view, including a short vector carried in a pair."""
    types = (
        Guard.value_type("source", source_type),
        Guard.value_type("result", result_type),
    )
    source = _SOURCE
    setup = ()
    if low_view:
        source = ValueRef.temporary("low")
        setup = (
            EmitRegisterSlice(
                _SOURCE, source, unit_count=immediate.operands[1].unit_count
            ),
        )
    yield _static(immediate, types, 0, lanes, setup, source)
    if register is not None:
        yield _dynamic(
            register, types, (*setup, register_op(register, _RESULT, source, _INDEX))
        )


def view_inserts(
    scalar_type: TypePattern,
    vector_type: TypePattern,
    lanes: int,
    zero: Descriptor,
    indexed: Descriptor,
    move: Descriptor,
) -> Iterator[DescriptorRule]:
    """Lane zero is immediate. Every other position uses the index register."""
    guards = (
        Guard.value_type("value", scalar_type),
        Guard.value_type("dest", vector_type),
        Guard.value_type("result", vector_type),
    )
    dest, value = ValueRef.operand("dest"), ValueRef.operand("value")
    index_field = indexed.operands[2].field_name

    def rule(op, count, first, last, emit):
        return DescriptorRule(
            source_op=vector.vector_insert,
            descriptor=op,
            guards=(
                *guards,
                Guard.operand_segment_count("indices", count),
                Guard.i64_array_count("static_indices", 1),
                Guard.i64_array_element_range("static_indices", 0, first, last),
            ),
            emit=emit,
        )

    def insert(position):
        return register_op(
            indexed, _RESULT, dest, position, value, copy_operands=(index_field,)
        )

    yield rule(zero, 0, 0, 0, (register_op(zero, _RESULT, dest, value),))
    position = ValueRef.temporary("index")
    yield rule(
        indexed,
        0,
        1,
        lanes - 1,
        (
            constant(
                move,
                position,
                AttrProject.i64_array_element("static_indices", element=0),
            ),
            insert(position),
        ),
    )
    dynamic = -(1 << 63)
    yield rule(indexed, 1, dynamic, dynamic, (insert(_INDEX),))


def pair_extracts(
    source_type: TypePattern,
    result_type: TypePattern,
    lanes: int,
    immediate: Descriptor,
    register: Descriptor,
    *,
    move: Descriptor,
    bitwise_and: Descriptor,
    select: Descriptor,
) -> Iterator[DescriptorRule]:
    """Extract from either X. A constant lane addresses just its own view."""
    types = (
        Guard.value_type("source", source_type),
        Guard.value_type("result", result_type),
    )
    unit_count = register.operands[1].unit_count
    halves = ValueRef.temporary("low_half"), ValueRef.temporary("high_half")
    emit = []
    for i, half in enumerate(halves):
        view = EmitRegisterSlice(
            _SOURCE, half, unit_offset=i * unit_count, unit_count=unit_count
        )
        yield _static(immediate, types, i * lanes, lanes, (view,), half)
        emit.append(view)

    # Extract the same local lane in both views. Their scalar results
    # share one selector, even when the scalar occupies two registers.
    mask, half_bit = ValueRef.temporary("mask"), ValueRef.temporary("half_bit")
    position, high = ValueRef.temporary("position"), ValueRef.temporary("high")
    lo, hi = ValueRef.temporary("lo"), ValueRef.temporary("hi")
    emit.extend(
        (
            constant(move, mask, lanes - 1),
            constant(move, half_bit, lanes),
            register_op(bitwise_and, position, _INDEX, mask),
            register_op(bitwise_and, high, _INDEX, half_bit),
            register_op(register, lo, halves[0], position),
            register_op(register, hi, halves[1], position),
        )
    )
    words = register.operands[0].unit_count
    selected = []
    for i in range(words):
        left, right, result = lo, hi, _RESULT
        if words > 1:
            left, right = ValueRef.temporary(f"lo_{i}"), ValueRef.temporary(f"hi_{i}")
            emit.extend(
                (
                    EmitRegisterSlice(lo, left, unit_offset=i, unit_count=1),
                    EmitRegisterSlice(hi, right, unit_offset=i, unit_count=1),
                )
            )
            result = ValueRef.temporary(f"selected_{i}")
            selected.append(result)
        emit.append(
            register_op(
                select,
                result,
                right,
                left,
                high,
                copy_operands=(select.operands[-1].field_name,),
            )
        )
    if selected:
        emit.append(EmitRegisterConcat(sources=selected, result=_RESULT))
    yield _dynamic(register, types, emit)
