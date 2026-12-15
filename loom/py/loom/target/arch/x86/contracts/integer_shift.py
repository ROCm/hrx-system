# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed integer shifts without a matching single x86 instruction."""

from collections.abc import Iterator

from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.rule_builders import (
    DescriptorLookup,
    SimdProgram,
    VectorCarrier,
    value_type_guards,
    vector_carriers,
)
from loom.target.arch.x86.vector_families import (
    AVX2_CARRIER_VECTOR_BIT_WIDTHS,
    INTEGER_ELEMENTS,
)
from loom.target.contracts import (
    DescriptorRule,
    Guard,
    Scalar,
    ValueProject,
    ValueRef,
)


def _signed_qwords(
    lookup: DescriptorLookup, carrier: VectorCarrier
) -> Iterator[DescriptorRule]:
    # Complementing the negative lanes turns their sign fill into zero fill.
    # At a distance of 63 the sign mask itself is the result.
    source = ValueRef.operand("lhs")
    types = value_type_guards(("lhs", "rhs", "result"), carrier.value_type)
    program = SimdProgram(lookup, carrier.register_bit_width)
    program.binary(None, "vpcmpgtq", program.zero(), source)
    yield DescriptorRule(
        source_op=vector.vector_shrsi,
        guards=(Guard.value_i64_range("rhs", 63, 63), *types),
        emit=program.emits,
    )
    for form in ("immediate", "uniform", "varying"):
        program = SimdProgram(lookup, carrier.register_bit_width)
        sign = program.binary("sign", "vpcmpgtq", program.zero(), source)
        value = program.binary("value", "vpxor", source, sign)
        if form == "immediate":
            guards = (Guard.value_exact_i64("rhs"), Guard.value_i64_range("rhs", 0, 63))
            shifted = program.shift(
                "shifted", "vpsrlq", value, ValueProject.exact_i64("rhs")
            )
        elif form == "uniform":
            guards = (Guard.uniform_element_origin_type("rhs", Scalar("i64")),)
            count = program.emit(
                "count",
                lookup("x86.avx2.vmovq.xmm.gpr64"),
                {"input": ValueRef.uniform_element_origin_operand("rhs")},
            )
            shifted = program.emit(
                "shifted",
                program.instruction("vpsrlq.count"),
                {"source": value, "count": count},
            )
        else:
            guards = ()
            shifted = program.binary(
                "shifted", "vpsrlvq", value, ValueRef.operand("rhs")
            )
        program.binary(None, "vpxor", shifted, sign)
        yield DescriptorRule(
            source_op=vector.vector_shrsi,
            guards=(*guards, *types),
            emit=program.emits,
        )


def _varying_words(
    lookup: DescriptorLookup, carrier: VectorCarrier
) -> Iterator[DescriptorRule]:
    # A dword instruction shifts every other word. Clear the neighbor that
    # can feed bits into each result, then interleave the two live halves.
    source = ValueRef.operand("lhs")
    count = ValueRef.operand("rhs")
    for op, mnemonic in (
        (vector.vector_shli, "vpsllvd"),
        (vector.vector_shrsi, "vpsravd"),
        (vector.vector_shrui, "vpsrlvd"),
    ):
        program = SimdProgram(lookup, carrier.register_bit_width)
        low = program.literal("low", b"\xff\xff\x00\x00" * (program.width // 32))
        even_count = program.binary("even_count", "vpand", count, low)
        odd_count = program.shift("odd_count", "vpsrld", count, 16)
        even = odd = source
        if op is vector.vector_shli:
            # Reuse the low mask and any live low words from a right shift.
            low_words = program.binary("low_words", "vpand", source, low)
            odd = program.binary("odd", "vpxor", source, low_words)
        elif op is vector.vector_shrui:
            even = program.binary("even", "vpand", source, low)
        else:
            # Make bit 15 the sign bit of the dword until after the shift.
            even = program.shift("even", "vpslld", source, 16)
        even = program.binary("even_shifted", mnemonic, even, even_count)
        odd = program.binary("odd_shifted", mnemonic, odd, odd_count)
        if op is vector.vector_shrsi:
            even = program.shift("aligned", "vpsrld", even, 16)
        program.emit(
            None,
            program.instruction("vpblendvb"),
            {"false_value": odd, "true_value": even, "mask": low},
        )
        yield DescriptorRule(
            source_op=op,
            guards=value_type_guards(("lhs", "rhs", "result"), carrier.value_type),
            emit=program.emits,
        )


def avx2_composed_shift_rules(lookup: DescriptorLookup) -> Iterator[DescriptorRule]:
    """Follows native uniform shifts. AVX512VL native forms take priority."""
    for carrier in vector_carriers(INTEGER_ELEMENTS[3], AVX2_CARRIER_VECTOR_BIT_WIDTHS):
        yield from _signed_qwords(lookup, carrier)
    for carrier in vector_carriers(INTEGER_ELEMENTS[1], AVX2_CARRIER_VECTOR_BIT_WIDTHS):
        yield from _varying_words(lookup, carrier)
