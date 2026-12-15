# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Scalar integer widening through Wasm's i32 and i64 carriers."""

from collections.abc import Callable

from loom.dialect.scalar import conversion
from loom.dsl import Op
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    Scalar,
    SourceValueKind,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor


def normalize_i32(
    descriptor_lookup: Callable[[str], Descriptor],
    bit_count: int,
    signedness: str,
    result: ValueRef,
) -> tuple[EmitDescriptorOp, ...]:
    """Extends a narrow input from its low bits, ignoring unused carrier bits."""

    result_types = (
        {"dst": Scalar("i32")} if result.kind is SourceValueKind.TEMPORARY else None
    )
    value = ValueRef.operand("input")
    if signedness == "s" and bit_count != 1:
        return (
            EmitDescriptorOp(
                descriptor=descriptor_lookup(f"wasm.i32.extend{bit_count}_s"),
                operands={"input": value},
                results={"dst": result},
                result_types=result_types,
            ),
        )

    # Signed i1 denotes 0 or -1. Move its single bit to the sign position
    # before broadcasting it. Unsigned inputs just need their low bits.
    signed_bit = signedness == "s"
    constant = ValueRef.temporary("normalization")
    emits = [
        EmitDescriptorOp(
            descriptor=descriptor_lookup("wasm.i32.const"),
            results={"dst": constant},
            result_types={"dst": Scalar("i32")},
            immediates={"i32_value": 31 if signed_bit else (1 << bit_count) - 1},
            form=DescriptorEmitForm.CONST,
        )
    ]
    if signed_bit:
        positioned = ValueRef.temporary("positioned")
        emits.append(
            EmitDescriptorOp(
                descriptor=descriptor_lookup("wasm.i32.shl"),
                operands={"lhs": value, "rhs": constant},
                results={"dst": positioned},
                result_types={"dst": Scalar("i32")},
            )
        )
        value = positioned
    emits.append(
        EmitDescriptorOp(
            descriptor=descriptor_lookup(
                "wasm.i32.shr_s" if signed_bit else "wasm.i32.and"
            ),
            operands={"lhs": value, "rhs": constant},
            results={"dst": result},
            result_types=result_types,
        )
    )
    return tuple(emits)


def _extension_rule(
    descriptor_lookup: Callable[[str], Descriptor],
    source_bit_count: int,
    result_bit_count: int,
    source_op: Op,
    signedness: str,
) -> DescriptorRule:
    current = ValueRef.operand("input")
    emits: list[EmitDescriptorOp] = []
    if source_bit_count < 32:
        current = (
            ValueRef.temporary("normalized")
            if result_bit_count == 64
            else ValueRef.result("result")
        )
        emits.extend(
            normalize_i32(descriptor_lookup, source_bit_count, signedness, current)
        )
    if result_bit_count == 64:
        emits.append(
            EmitDescriptorOp(
                descriptor=descriptor_lookup(f"wasm.i64.extend_i32_{signedness}"),
                operands={"input": current},
                results={"dst": ValueRef.result("result")},
            )
        )
    return DescriptorRule(
        source_op=source_op,
        descriptor=emits[-1].descriptor,
        guards=(
            Guard.value_type("input", Scalar(f"i{source_bit_count}")),
            Guard.value_type("result", Scalar(f"i{result_bit_count}")),
        ),
        emit=tuple(emits),
    )


def scalar_integer_extension_rules(
    descriptor_lookup: Callable[[str], Descriptor],
) -> tuple[DescriptorRule, ...]:
    """Keeps every non-predicate integer extension semantic until Low emission."""

    return tuple(
        _extension_rule(
            descriptor_lookup, source_bits, result_bits, source_op, signedness
        )
        for source_bits in (8, 16, 32)
        for result_bits in (16, 32, 64)
        if source_bits < result_bits
        for source_op, signedness in (
            (conversion.scalar_extsi, "s"),
            (conversion.scalar_extui, "u"),
        )
    )
