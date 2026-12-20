# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed Wasm SIMD128 integer lane-extension contract rules."""

from collections.abc import Callable

from loom.dialect.vector import defs as vector
from loom.target.arch.wasm.simd_program import SimdProgram
from loom.target.contracts import (
    DescriptorRule,
    Guard,
    TypePattern,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor

_INTEGER_WIDTHS = (8, 16, 32, 64)


def extend_low_lanes(
    program: SimdProgram,
    result_name: str | None,
    source_bit_count: int,
    result_bit_count: int,
    signedness: str,
) -> ValueRef:
    """Doubles the width of the input's low lanes at each step."""
    value = ValueRef.operand("input")
    width = source_bit_count
    while width < result_bit_count:
        next_width = width * 2
        value = program.operation(
            result_name if next_width == result_bit_count else f"i{next_width}",
            f"wasm.i{next_width}x{128 // next_width}.extend_low_"
            f"i{width}x{128 // width}_{signedness}",
            {"input": value},
        )
        width = next_width
    return value


def _extension_rule(
    descriptor_lookup: Callable[[str], Descriptor],
    type_guard: Callable[[str, TypePattern], Guard],
    source_bit_count: int,
    result_bit_count: int,
    signedness: str,
) -> DescriptorRule:
    source_type = Vector(
        f"i{source_bit_count}",
        minimum_lanes=1,
        maximum_lanes=128 // result_bit_count,
    )
    result_type = Vector(
        f"i{result_bit_count}",
        minimum_lanes=1,
        maximum_lanes=128 // result_bit_count,
    )
    program = SimdProgram(descriptor_lookup)
    extend_low_lanes(program, None, source_bit_count, result_bit_count, signedness)
    return DescriptorRule(
        source_op=(vector.vector_extsi if signedness == "s" else vector.vector_extui),
        descriptor=program.emits[-1].descriptor,
        guards=(
            type_guard("input", source_type),
            type_guard("result", result_type),
            Guard.value_static_element_count_eq("input", "result"),
        ),
        emit=tuple(program.emits),
        report_key=(
            "wasm.integer_extension.native"
            if len(program.emits) == 1
            else "wasm.integer_extension.composed"
        ),
    )


def integer_extension_rules(
    descriptor_lookup: Callable[[str], Descriptor],
    type_guard: Callable[[str, TypePattern], Guard],
) -> tuple[DescriptorRule, ...]:
    """Returns every packed integer widening pair supported by SIMD128."""

    return tuple(
        _extension_rule(
            descriptor_lookup,
            type_guard,
            source_bit_count,
            result_bit_count,
            signedness,
        )
        for source_index, source_bit_count in enumerate(_INTEGER_WIDTHS[:-1])
        for result_bit_count in _INTEGER_WIDTHS[source_index + 1 :]
        for signedness in ("s", "u")
    )
