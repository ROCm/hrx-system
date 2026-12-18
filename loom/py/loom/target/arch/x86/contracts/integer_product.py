# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed modular products without a native lane-width multiply."""

from collections.abc import Iterator

from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.rule_builders import (
    DescriptorLookup,
    SimdProgram,
    value_type_guards,
    vector_carriers,
)
from loom.target.arch.x86.vector_families import (
    AVX2_CARRIER_VECTOR_BIT_WIDTHS,
    AVX512_VECTOR_BIT_WIDTHS,
    INTEGER_ELEMENTS,
)
from loom.target.contracts import DescriptorRule, ValueRef


def byte_product(
    program: SimdProgram,
    name: str | None,
    lhs: ValueRef,
    rhs: ValueRef,
    *,
    uniform_rhs: bool = False,
) -> ValueRef:
    # Only even bytes of a word product are independent of the adjacent
    # lane. Shift odd inputs into that position for a second word product.
    # A broadcast already has the odd multiplier in the even byte too.
    odd_lhs = program.shift("odd_lhs", "vpsrlw", lhs, 8)
    odd_rhs = rhs if uniform_rhs else program.shift("odd_rhs", "vpsrlw", rhs, 8)
    odd = program.binary("odd_product", "vpmullw", odd_lhs, odd_rhs)
    even = program.binary("word_product", "vpmullw", lhs, rhs)
    even = program.shift("even_high", "vpsllw", even, 8)
    even = program.shift("even_bytes", "vpsrlw", even, 8)
    odd = program.shift("odd_bytes", "vpsllw", odd, 8)
    return program.binary(name, "vpord" if program.width == 512 else "vpor", even, odd)


def avx2_qword_product(
    program: SimdProgram, name: str | None, lhs: ValueRef, rhs: ValueRef
) -> ValueRef:
    # VPMULUDQ takes the low dword of each qword and preserves its full
    # unsigned product. The product of both high halves starts at bit 64.
    high_lhs = program.shift("high_lhs", "vpsrlq", lhs, 32)
    first = program.binary("high_low", "vpmuludq", high_lhs, rhs)
    high_rhs = program.shift("high_rhs", "vpsrlq", rhs, 32)
    low = program.binary("low", "vpmuludq", lhs, rhs)
    second = program.binary("low_high", "vpmuludq", lhs, high_rhs)
    cross = program.binary("cross", "vpaddq", first, second)
    high = program.shift("high", "vpsllq", cross, 32)
    return program.binary(name, "vpaddq", low, high)


def composed_product_rules(
    lookup: DescriptorLookup, *, evex: bool
) -> Iterator[DescriptorRule]:
    """AVX-512VL's direct qword products take priority over the AVX2 recipe."""
    widths = AVX512_VECTOR_BIT_WIDTHS if evex else AVX2_CARRIER_VECTOR_BIT_WIDTHS
    products = [(INTEGER_ELEMENTS[0], byte_product)]
    if not evex:
        products.append((INTEGER_ELEMENTS[3], avx2_qword_product))
    for element, multiply in products:
        # A lone lane can use one scalar multiply.
        packed_widths = tuple(width for width in widths if width > element.bit_width)
        for carrier in vector_carriers(element, packed_widths):
            program = SimdProgram(lookup, carrier.register_bit_width)
            multiply(program, None, ValueRef.operand("lhs"), ValueRef.operand("rhs"))
            yield DescriptorRule(
                source_op=vector.vector_muli,
                guards=value_type_guards(("lhs", "rhs", "result"), carrier.value_type),
                emit=program.emits,
            )
