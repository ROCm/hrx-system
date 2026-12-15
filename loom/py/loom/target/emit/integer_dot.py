# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed integer dot programs shared by SIMD instruction selectors."""

from collections.abc import Callable, Iterator
from dataclasses import replace

from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    Guard,
    TypePattern,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor


def integer_dot_cases() -> Iterator[tuple[int, Op, str, bool, bool]]:
    """Expands the vector dialect's left and right unsigned bits."""
    for bits, source_op, kinds in (
        (8, vector.vector_dot4i, vector.IntegerDot4Kind),
        (4, vector.vector_dot8i4, vector.IntegerDot8I4Kind),
    ):
        for kind in kinds.cases:
            yield (
                bits,
                source_op,
                kind.keyword,
                not (kind.value & 1),
                not (kind.value & 2),
            )


def dot_accumulator_rules(rule: DescriptorRule) -> Iterator[DescriptorRule]:
    """Binds the product directly when a final wrapping add contributes zero.

    Only programs ending in product + acc opt in. A fused or destructive
    accumulator still needs its seed. Keep the guarded form adjacent to the
    general rule at the same priority so native instructions keep precedence.
    """
    *prefix, product, add = rule.emit
    if isinstance(product, EmitRegisterConcat):
        temporary = product.result
        result = replace(product, result=ValueRef.result("result"), result_type=None)
    elif isinstance(product, EmitDescriptorOp):
        ((field, temporary),) = product.results.items()
        result = replace(
            product, results={field: ValueRef.result("result")}, result_types=None
        )
    else:
        raise ValueError("expected an integer dot product or joined packets")
    if (
        not isinstance(add, EmitDescriptorOp)
        or tuple(add.operands.values()) != (temporary, ValueRef.operand("acc"))
        or tuple(add.results.values()) != (ValueRef.result("result"),)
    ):
        raise ValueError("expected a terminal add of the dot product and accumulator")
    yield replace(
        rule,
        guards=(*rule.guards, Guard.value_i64_range("acc", 0, 0)),
        emit=(*prefix, result),
        target_query=False,
    )
    yield rule


def halfword_dot_rules(
    product: Descriptor,
    result_type: TypePattern,
    build: Callable[[int, bool, bool], list[EmitDescriptorOp]],
) -> Iterator[DescriptorRule]:
    """Selects pairwise signed halfword products on one physical carrier."""
    for bits, source_op, kind, lhs_signed, rhs_signed in integer_dot_cases():
        yield from dot_accumulator_rules(
            DescriptorRule(
                source_op=source_op,
                descriptor=product,
                guards=(
                    Guard.enum_attr_equals("kind", kind),
                    Guard.value_type("result", result_type),
                ),
                emit=tuple(build(bits, lhs_signed, rhs_signed)),
            )
        )


def emit_halfword_dot(
    bits: int,
    lhs_signed: bool,
    rhs_signed: bool,
    *,
    shift: Callable[[str, str, ValueRef, int], ValueRef],
    product: Callable[[str, ValueRef, ValueRef], ValueRef],
    add: Callable[[str | None, ValueRef, ValueRef], ValueRef],
) -> None:
    """Partitions each word into pairs at the same offset in its halfwords."""

    def field(name: str, signed: bool, offset: int) -> ValueRef:
        value = ValueRef.operand(name)
        tag = f"{name}_{offset}"
        # Align either interpretation at the top of its halfword. The
        # two interpretations share the alignment and need no mask.
        if left := 16 - bits - offset:
            value = shift(f"{tag}_top", "shl", value, left)
        return shift(tag, "shr_s" if signed else "shr_u", value, 16 - bits)

    # Even unsigned fields fit in a signed halfword. Each native pair
    # multiplication and sum therefore computes an exact i32 partial.
    products = [
        product(
            f"pair_{offset}",
            field("lhs", lhs_signed, offset),
            field("rhs", rhs_signed, offset),
        )
        for offset in range(0, 16, bits)
    ]
    low = add("low", products[0], products[1])
    if bits == 4:
        high = add("high", products[2], products[3])
        low = add("sum", low, high)
    add(None, low, ValueRef.operand("acc"))


def nibble_dot_inputs(
    lhs_signed: bool,
    rhs_signed: bool,
    *,
    mask: Callable[[str, ValueRef, int], ValueRef],
    shift: Callable[[str, ValueRef, int], ValueRef],
) -> tuple[tuple[ValueRef, ValueRef], tuple[ValueRef, ValueRef], int]:
    """Separates a packed word into even and odd fields for two byte dots."""

    # A signed nibble in the high half of a byte is already sign-extended
    # at scale 16. Unsigned fields fit unscaled in either byte interpretation.
    # The sum of eight products fits in i32 even with both inputs scaled.
    def split(name: str, signed: bool) -> tuple[ValueRef, ValueRef]:
        word = ValueRef.operand(name)
        moved = shift(f"{name}_shift", word, 4 if signed else -4)
        even, odd = (moved, word) if signed else (word, moved)
        byte = 0xF0 if signed else 0x0F
        return mask(f"{name}_even", even, byte), mask(f"{name}_odd", odd, byte)

    return (
        split("lhs", lhs_signed),
        split("rhs", rhs_signed),
        4 * (lhs_signed + rhs_signed),
    )
