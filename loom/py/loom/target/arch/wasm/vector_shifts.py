# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed Wasm SIMD128 integer shift contract rules."""

from collections.abc import Callable, Iterable

from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.wasm.descriptors import WASM_CORE_SIMD128_DESCRIPTOR_SET
from loom.target.arch.wasm.simd_program import SimdProgram
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    TypePattern,
    ValueProject,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

_I32 = Scalar("i32")
_I64 = Scalar("i64")

_INTEGER_SHIFT_SHAPES = (
    (8, "i8x16", Scalar("i8")),
    (16, "i16x8", Scalar("i16")),
    (32, "i32x4", _I32),
    (64, "i64x2", _I64),
)

_INTEGER_SHIFT_OPERATIONS: tuple[tuple[Op, str], ...] = (
    (vector.vector_shli, "shl"),
    (vector.vector_shrsi, "shr_s"),
    (vector.vector_shrui, "shr_u"),
)


def uniform_shift_rules() -> Iterable[DescriptorRule]:
    constant = descriptor_by_key(WASM_CORE_SIMD128_DESCRIPTOR_SET, "wasm.i32.const")
    wrap = descriptor_by_key(WASM_CORE_SIMD128_DESCRIPTOR_SET, "wasm.i32.wrap_i64")
    for bit_count, shape_name, scalar_type in _INTEGER_SHIFT_SHAPES:
        vector_type = Vector(
            f"i{bit_count}", minimum_lanes=1, maximum_lanes=128 // bit_count
        )
        origin = ValueRef.uniform_element_origin_operand("rhs")
        count = ValueRef.temporary("count")
        runtime_setup = (
            (
                EmitDescriptorOp(
                    descriptor=wrap,
                    operands={"input": origin},
                    results={"dst": count},
                    result_types={"dst": Scalar("i32")},
                ),
            )
            if bit_count == 64
            else ()
        )
        for source_op, operation in _INTEGER_SHIFT_OPERATIONS:
            descriptor = descriptor_by_key(
                WASM_CORE_SIMD128_DESCRIPTOR_SET,
                f"wasm.{shape_name}.{operation}",
            )
            for count_guards, count_value, setup, priority in (
                (
                    # Project the exact count into a scalar i32 immediate.
                    (
                        Guard.value_exact_i64("rhs"),
                        Guard.value_i64_range("rhs", 0, bit_count - 1),
                    ),
                    count,
                    (
                        EmitDescriptorOp(
                            descriptor=constant,
                            results={"dst": count},
                            result_types={"dst": Scalar("i32")},
                            immediates={"i32_value": ValueProject.exact_i64("rhs")},
                            form=DescriptorEmitForm.CONST,
                        ),
                    ),
                    1,
                ),
                (
                    # Native shifts mask the scalar count to the lane width,
                    # just as the varying paths do. Wrapping i64 to i32
                    # preserves every count bit the instruction consumes.
                    (Guard.uniform_element_origin_type("rhs", scalar_type),),
                    count if runtime_setup else origin,
                    runtime_setup,
                    2,
                ),
            ):
                yield DescriptorRule(
                    source_op=source_op,
                    descriptor=descriptor,
                    guards=(*count_guards, Guard.value_type("result", vector_type)),
                    emit=(
                        *setup,
                        EmitDescriptorOp(
                            descriptor=descriptor,
                            operands={
                                "value": ValueRef.operand("lhs"),
                                "count": count_value,
                            },
                            results={"dst": ValueRef.result("result")},
                            form=DescriptorEmitForm.OP,
                        ),
                    ),
                    priority=priority,
                    report_key="wasm.integer_shift.uniform.native",
                )


def _barrel_shift(program: SimdProgram, bits: int, shape: str, operation: str) -> None:
    """Applies one packed shift and select per bit of the lane count."""

    # Keep independent constants together so the same masks and scalar
    # counts can be reused by any other shift of this shape.
    stages = [
        (
            program.constant(f"mask{index}", 1 << index, lane_bits=bits),
            program.scalar_constant(f"count{index}", 1 << index),
        )
        for index in range(bits.bit_length() - 1)
    ]
    current = ValueRef.operand("lhs")
    counts = ValueRef.operand("rhs")
    for index, (mask, count) in enumerate(stages):
        selected = program.binary(f"bit{index}", "wasm.v128.and", counts, mask)
        active = program.binary(f"active{index}", f"wasm.{shape}.eq", selected, mask)
        shifted = program.shift(
            f"shifted{index}", f"wasm.{shape}.{operation}", current, count
        )
        result = None if index + 1 == len(stages) else f"result{index}"
        current = program.select(result, shifted, current, active)


def _lane_shift(
    program: SimdProgram, bits: int, shape: str, operation: str, lanes: int
) -> None:
    """Shifts only the live lanes, keeping both operands packed until Low."""

    extract = f"wasm.{shape}.extract_lane" + ("_u" if bits < 32 else "")
    scalar_shift = f"wasm.i{max(bits, 32)}.{operation}"
    # i32 shifts only mask the low five bits. Restore narrower count
    # domains explicitly, and only restore a sign for arithmetic shifts.
    mask = program.scalar_constant("mask", bits - 1) if bits < 32 else None
    for lane in range(lanes):
        value = program.operation(
            f"value{lane}", extract, {"source": ValueRef.operand("lhs")}, lane=lane
        )
        if bits < 32 and operation == "shr_s":
            value = program.operation(
                f"signed{lane}", f"wasm.i32.extend{bits}_s", {"input": value}
            )
        count = program.operation(
            f"count{lane}", extract, {"source": ValueRef.operand("rhs")}, lane=lane
        )
        if mask is not None:
            count = program.binary(f"masked{lane}", "wasm.i32.and", count, mask)
        shifted = program.binary(f"shifted{lane}", scalar_shift, value, count)
        result = None if lane + 1 == lanes else f"packet{lane}"
        if lane == 0:
            packet = program.operation(
                result, f"wasm.{shape}.splat", {"value": shifted}
            )
        else:
            packet = program.operation(
                result,
                f"wasm.{shape}.replace_lane",
                {"dest": packet, "value": shifted},
                lane=lane,
            )


def varying_shift_rules(
    descriptor_lookup: Callable[[str], Descriptor],
    type_guard: Callable[[str, TypePattern], Guard],
) -> Iterable[DescriptorRule]:
    """Chooses an independent-count sequence from the logical packet shape."""

    for bits, shape, _ in _INTEGER_SHIFT_SHAPES:
        capacity = 128 // bits
        # Four narrow lanes amortize the fixed three or four packed stages.
        # Word and doubleword packets never amortize five or six stages.
        for source_op, operation in _INTEGER_SHIFT_OPERATIONS:
            for first in range(1, min(capacity, 4) + 1):
                program = SimdProgram(descriptor_lookup)
                if bits < 32 and first == 4:
                    last = capacity
                    mechanism = "barrel"
                    _barrel_shift(program, bits, shape, operation)
                else:
                    last = first
                    mechanism = "lanes"
                    _lane_shift(program, bits, shape, operation, first)
                # The verifier establishes SameType(lhs, rhs, result).
                packet = Vector(f"i{bits}", minimum_lanes=first, maximum_lanes=last)
                yield DescriptorRule(
                    source_op=source_op,
                    descriptor=program.emits[-1].descriptor,
                    guards=(type_guard("result", packet),),
                    emit=program.emits,
                    report_key=f"wasm.integer_shift.varying.{mechanism}",
                )
