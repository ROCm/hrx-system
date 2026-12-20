# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed integer products and word projections on AMD XDNA AIE2P."""

from collections.abc import Iterator
from itertools import product

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie import word_pairs
from loom.target.arch.amd.xdna.aie2p.contracts.data_path import halfword_product_control
from loom.target.arch.amd.xdna.aie2p.contracts.packet_program import (
    PacketProgram,
    narrow_integer_packet,
)
from loom.target.arch.amd.xdna.aie2p.core_descriptors import AIE2P_CORE_DESCRIPTOR_SET
from loom.target.contracts import (
    DescriptorRule,
    EmitRegisterConcat,
    EmitRegisterSlice,
    Guard,
    Scalar,
    ValueProject,
    ValueRef,
    Vector,
    descriptor_by_key,
)

_PRODUCT = descriptor_by_key(
    AIE2P_CORE_DESCRIPTOR_SET, "amd.xdna.aie2p.multiply.i16x32.acc64.configured"
)


def _wrapping_halfword_product() -> DescriptorRule:
    program = PacketProgram(16)
    mode = program.constant(
        "mode",
        halfword_product_control(sign_x=True, sign_y=True),
        descriptor_key="amd.xdna.aie2p.constant.i32.mova",
    )
    shift = program.shift(0)
    product = program.operation(
        "product",
        "multiply.i16x32.configured",
        "dst",
        s1=ValueRef.operand("lhs"),
        s2=ValueRef.operand("rhs"),
        acc=mode,
    )
    program.state("rounding", 0)
    program.state("srs-mode", 1)
    program.state("saturation", 0)
    program.operation(None, "narrow.trunc.signed.i16x32", "dst", src=product, su=shift)
    halves = Vector("i16", minimum_static_elements=1, maximum_static_elements=32)
    return DescriptorRule(
        source_op=vector.vector_muli,
        descriptor=program.emits[-1].descriptor,
        guards=(Guard.value_type("result", halves),),
        emit=program.emits,
    )


def _widening_halfword_product(
    first: int, last: int, sources: tuple[str, str], signs: tuple[bool, bool]
) -> DescriptorRule:
    program = PacketProgram(32)
    words = Vector("i32", minimum_static_elements=first, maximum_static_elements=last)
    halves = Vector("i16", minimum_static_elements=first, maximum_static_elements=last)
    guards = [Guard.value_type("result", words)]
    inputs = []
    # The origin supplies the bits. The range of the extended value tells
    # the multiply how to interpret those bits on each port independently.
    for field, source, signed in zip(("lhs", "rhs"), sources, signs, strict=True):
        if source == "lanes":
            guards.append(Guard.exact_lane_origin_type(field, halves))
            value = ValueRef.exact_lane_origin_operand(field)
        elif source == "scalar":
            guards.append(Guard.uniform_element_origin_type(field, Scalar("i32")))
            value = program.operation(
                field,
                "splat.i16x32",
                "dst",
                src=ValueRef.uniform_element_origin_operand(field),
            )
        else:
            guards.append(Guard.value_exact_i64(field))
            value = program.splat(field, ValueProject.exact_i64(field), element_bits=16)
        bounds = (-32768, 32767) if signed else (0, 65535)
        guards.append(Guard.value_i64_range(field, *bounds))
        inputs.append(value)

    mode = program.constant(
        "mode", halfword_product_control(sign_x=signs[0], sign_y=signs[1])
    )
    result = program.operation(
        "product",
        "multiply.i16x32.acc64.configured",
        "dst",
        s1=inputs[0],
        s2=inputs[1],
        acc=mode,
    )
    # With saturation off and a zero shift, SRS copies each low word
    # exactly, including unsigned products with bit 31 set.
    shift = program.shift(0)
    parts = []
    for i in range(last // 16):
        acc = program.temporary(f"acc_{i}")
        program.emits.append(
            EmitRegisterSlice(result, acc, unit_offset=i * 2, unit_count=2)
        )
        parts.append(
            narrow_integer_packet(
                program,
                f"words_{i}" if last > 16 else None,
                acc,
                shift,
                signedness="signed",
            )
        )
    if last > 16:
        program.emits.append(
            EmitRegisterConcat(sources=parts, result=ValueRef.result("result"))
        )
    return DescriptorRule(
        source_op=vector.vector_muli,
        descriptor=_PRODUCT,
        guards=guards,
        emit=program.emits,
        report_key="integer_product.halfword",
    )


def _project_parts(program, parts, high):
    mode = program.constant("unzip", 4 + high)
    program.operation(
        None, "shuffle.x.configured", "dst", s1=parts[0], s2=parts[1], mod=mode
    )


def _word_multiply(inputs, signs, wide, *, low_word=False):
    program = PacketProgram(32)
    # T16_32x2_lo/hi collect the low and high halfwords on each port.
    modes = tuple(program.constant(f"unzip_{i}", 2 + i) for i in (0, 1))
    halves = [
        tuple(
            program.operation(
                f"{field}_{i}",
                "shuffle.x.configured",
                "dst",
                s1=value,
                s2=value,
                mod=mode,
            )
            for i, mode in enumerate(modes)
        )
        for field, value in zip(("lhs", "rhs"), inputs, strict=True)
    ]
    # Only the high halves inherit the signs of the operands. Bit 10
    # shifts the previous accumulator by 16 before the multiply-add.
    # The high-high term is a multiple of 2^32. A wrapping product
    # starts with the two cross terms in the same place.
    terms = ((1, 0), (0, 1), (0, 0))
    if not low_word:
        terms = ((1, 1), *terms)
    product = None
    place = sum(terms[0])
    for left, right in terms:
        shift = place - (left + right)
        place = left + right
        control = halfword_product_control(
            sign_x=bool(left and signs[0]),
            sign_y=bool(right and signs[1]),
        ) | (shift << 10)
        mode = program.constant(f"mode_{left}_{right}", control)
        seed = {"acc1": product} if product else {}
        operation = "accumulate" if product else "multiply"
        product = program.operation(
            f"product_{left}_{right}",
            f"{operation}.i16x32.acc64.configured",
            "dst",
            **seed,
            s1=halves[0][left],
            s2=halves[1][right],
            acc=mode,
        )
    parts = []
    for i in range(2 if wide else 1):
        acc = program.temporary(f"acc_{i}")
        program.emits.append(
            EmitRegisterSlice(product, acc, unit_offset=i, unit_count=1)
        )
        parts.append(
            program.operation(
                f"part_{i}" if wide else None,
                "move.accumulator512.to.vector512",
                "dst",
                src=acc,
            )
        )
    if low_word:
        _project_parts(program, parts, high=False)
    elif wide:
        program.emits.append(
            EmitRegisterConcat(sources=parts, result=ValueRef.result("result"))
        )
    return _PRODUCT, program.emits


def _word_project(source, wide, high):
    program = PacketProgram(32)
    parts = (source, source)
    if wide:
        parts = (program.temporary("first"), program.temporary("last"))
        for i, part in enumerate(parts):
            program.emits.append(
                EmitRegisterSlice(source, part, unit_offset=i * 2, unit_count=2)
            )
    _project_parts(program, parts, high)
    return program.emits


def _widening_halfword_products(first: int, last: int) -> Iterator[DescriptorRule]:
    for sources in (
        ("lanes", "lanes"),
        ("lanes", "scalar"),
        ("scalar", "lanes"),
        ("lanes", "constant"),
        ("constant", "lanes"),
    ):
        for signs in product((True, False), repeat=2):
            yield _widening_halfword_product(first, last, sources, signs)


# Only the first interval overlaps the general word product. Match both
# wrapping forms before testing any of the wider packet's origin guards.
AIE2P_INTEGER_PRODUCT_RULES = (
    _wrapping_halfword_product(),
    *_widening_halfword_products(1, 16),
    *word_pairs.packed_word_rules(
        _word_multiply,
        _word_project,
        move=descriptor_by_key(
            AIE2P_CORE_DESCRIPTOR_SET, "amd.xdna.aie2p.constant.i32"
        ),
        broadcast=descriptor_by_key(
            AIE2P_CORE_DESCRIPTOR_SET, "amd.xdna.aie2p.splat.i32x16"
        ),
        minimum_wrapping_lanes=5,
    ),
    *_widening_halfword_products(17, 32),
)
