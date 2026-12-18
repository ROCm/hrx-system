# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""x86 vector construction and iota contract rules."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from enum import Enum

from loom.dialect.vector import defs as vector
from loom.target.arch.x86.contracts.constants import (
    floating_vector_constant_bits_rule,
    floating_vector_zero_rule,
    integer_vector_constant_rule,
    integer_vector_fixed_rule,
    integer_vector_splat_rule,
)
from loom.target.arch.x86.contracts.integer_product import byte_product
from loom.target.arch.x86.contracts.rule_builders import (
    DescriptorLookup as _DescriptorLookup,
)
from loom.target.arch.x86.contracts.rule_builders import SimdProgram, vector_carriers
from loom.target.arch.x86.contracts.rule_builders import (
    emit_descriptor_op as _op_emit,
)
from loom.target.arch.x86.contracts.rule_builders import (
    full_vector_type as _full_vector_type,
)
from loom.target.arch.x86.vector_families import (
    AVX2_CARRIER_VECTOR_BIT_WIDTHS,
    AVX2_PAYLOAD_ELEMENT_NAMES,
    AVX2_VECTOR_BIT_WIDTHS,
    AVX512_DIRECT_BROADCAST_VECTOR_BIT_WIDTHS,
    AVX512_FP16_VECTOR_BIT_WIDTHS,
    AVX512_VECTOR_BIT_WIDTHS,
    FLOAT_ELEMENTS,
    FP16_ELEMENT,
    INTEGER_ELEMENTS,
    STORAGE_ELEMENTS,
    X86_VECTOR_STORAGE_FAMILIES,
    VectorElement,
)
from loom.target.contracts import (
    AttrProject,
    ContractCase,
    DescriptorEmitForm,
    DescriptorRule,
    EmitDescriptorOp,
    Guard,
    OperandSegmentProject,
    Scalar,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor

_REGISTER_SUFFIXES = {
    8: "xmm",
    16: "xmm",
    32: "xmm",
    64: "xmm",
    128: "xmm",
    256: "ymm",
    512: "zmm",
}
_REGISTER_CLASSES = {
    64: "x86.xmm",
    128: "x86.xmm",
    256: "x86.ymm",
    512: "x86.zmm",
}
_INTEGER_BROADCAST_MNEMONICS = {
    8: "vpbroadcastb",
    16: "vpbroadcastw",
    32: "vpbroadcastd",
    64: "vpbroadcastq",
}
_FLOAT_BROADCAST_MNEMONICS = {
    32: {128: "vbroadcastss", 256: "vbroadcastss", 512: "vbroadcastss"},
    64: {128: "vmovddup", 256: "vbroadcastsd", 512: "vbroadcastsd"},
}


class _IntegerBroadcastSource(Enum):
    GPR = "gpr"
    XMM_LOW_LANE = "xmm-low-lane"


def _low_lane_move(bits: int, lookup: _DescriptorLookup) -> Descriptor:
    return lookup(
        "x86.avx2.vmovq.xmm.gpr64" if bits == 64 else "x86.avx2.vmovd.xmm.gpr32"
    )


def _integer_lane_move_descriptor(
    element_bit_width: int,
    source: _IntegerBroadcastSource,
    descriptor_lookup: _DescriptorLookup,
) -> Descriptor | None:
    if source == _IntegerBroadcastSource.GPR:
        return None
    return _low_lane_move(element_bit_width, descriptor_lookup)


def _vector_zero_rules(
    descriptor_lookup: _DescriptorLookup,
    *,
    descriptor_key_prefix: str,
    vector_bit_widths: tuple[int, ...],
) -> tuple[DescriptorRule, ...]:
    maximum_lanes = max(vector_bit_widths) // 8
    integer_vector_types = Vector(
        tuple(element.name for element in INTEGER_ELEMENTS),
        minimum_lanes=2,
        maximum_lanes=maximum_lanes,
    )
    float_vector_types = Vector(
        tuple(element.name for element in (*STORAGE_ELEMENTS, *FLOAT_ELEMENTS)),
        minimum_lanes=2,
        maximum_lanes=maximum_lanes,
    )
    rules: list[DescriptorRule] = []
    for vector_bit_width in vector_bit_widths:
        descriptor = descriptor_lookup(
            f"{descriptor_key_prefix}.vxorps.zero."
            f"{_REGISTER_SUFFIXES[vector_bit_width]}"
        )
        register_class = _REGISTER_CLASSES[vector_bit_width]
        rules.extend(
            (
                integer_vector_fixed_rule(
                    integer_vector_types,
                    descriptor,
                    value=0,
                    result_register_class=register_class,
                ),
                floating_vector_zero_rule(
                    float_vector_types,
                    descriptor,
                    result_register_class=register_class,
                ),
            )
        )
    return tuple(rules)


def _vector_ones_rules(
    descriptor_lookup: _DescriptorLookup,
    *,
    descriptor_prefix: str,
    vector_bit_widths: tuple[int, ...],
    priority: int,
) -> tuple[DescriptorRule, ...]:
    types = Vector(
        tuple(element.name for element in INTEGER_ELEMENTS),
        minimum_lanes=1,
        maximum_lanes=max(vector_bit_widths) // 8,
    )
    return tuple(
        integer_vector_fixed_rule(
            types,
            descriptor_lookup(f"{descriptor_prefix}.{_REGISTER_SUFFIXES[width]}"),
            value=-1,
            result_register_class=_REGISTER_CLASSES[width],
            priority=priority,
        )
        for width in vector_bit_widths
    )


def _uniform_vector_constant_rules(
    descriptor_lookup: _DescriptorLookup,
    *,
    descriptor_key_prefix: str,
    vector_bit_widths: tuple[int, ...],
    broadcast_source: _IntegerBroadcastSource,
    integer_elements: Sequence[VectorElement] = INTEGER_ELEMENTS,
    floating_elements: Sequence[VectorElement] = (*STORAGE_ELEMENTS, *FLOAT_ELEMENTS),
    priority: int = 0,
) -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for element in integer_elements:
        lane_type = _full_vector_type(element, 128)
        rules.extend(
            (
                integer_vector_constant_rule(
                    carrier.value_type,
                    lane_type,
                    element.bit_width,
                    descriptor_lookup(
                        "x86.scalar.movimm.gpr64"
                        if element.bit_width == 64
                        else "x86.scalar.movimm.gpr32"
                    ),
                    _integer_lane_move_descriptor(
                        element.bit_width,
                        broadcast_source,
                        descriptor_lookup,
                    ),
                    descriptor_lookup(
                        f"{descriptor_key_prefix}."
                        f"{_INTEGER_BROADCAST_MNEMONICS[element.bit_width]}."
                        f"{carrier.descriptor_suffix}"
                    ),
                    priority=priority,
                    result_register_class=carrier.register_class,
                )
            )
            for carrier in vector_carriers(element, vector_bit_widths)
        )
    for element in floating_elements:
        lane_type = _full_vector_type(element, 128)
        rules.extend(
            (
                floating_vector_constant_bits_rule(
                    carrier.value_type,
                    lane_type,
                    element.name,
                    descriptor_lookup(
                        "x86.scalar.movimm.gpr64"
                        if element.bit_width == 64
                        else "x86.scalar.movimm.gpr32"
                    ),
                    _integer_lane_move_descriptor(
                        element.bit_width,
                        broadcast_source,
                        descriptor_lookup,
                    ),
                    descriptor_lookup(
                        f"{descriptor_key_prefix}."
                        f"{_INTEGER_BROADCAST_MNEMONICS[element.bit_width]}."
                        f"{carrier.descriptor_suffix}"
                    ),
                    priority=priority,
                    result_register_class=carrier.register_class,
                )
            )
            for carrier in vector_carriers(element, vector_bit_widths)
        )
    return tuple(rules)


def _vector_splat_rules(
    descriptor_lookup: _DescriptorLookup,
    *,
    descriptor_key_prefix: str,
    integer_vector_bit_widths: tuple[int, ...],
    float_vector_bit_widths: tuple[int, ...],
    broadcast_source: _IntegerBroadcastSource,
    priority: int = 0,
) -> tuple[DescriptorRule, ...]:
    rules: list[DescriptorRule] = []
    for element in (*INTEGER_ELEMENTS, *STORAGE_ELEMENTS):
        scalar_type = Scalar(element.name)
        lane_type = _full_vector_type(element, 128)
        rules.extend(
            (
                integer_vector_splat_rule(
                    scalar_type,
                    carrier.value_type,
                    _integer_lane_move_descriptor(
                        element.bit_width,
                        broadcast_source,
                        descriptor_lookup,
                    ),
                    descriptor_lookup(
                        f"{descriptor_key_prefix}."
                        f"{_INTEGER_BROADCAST_MNEMONICS[element.bit_width]}."
                        f"{carrier.descriptor_suffix}"
                    ),
                    broadcast_operand="value",
                    lane_type=lane_type,
                    priority=priority,
                    scalar_register_class=f"x86.gpr{max(32, element.bit_width)}",
                    result_register_class=carrier.register_class,
                )
            )
            for carrier in vector_carriers(element, integer_vector_bit_widths)
        )
    for element in FLOAT_ELEMENTS:
        for carrier in vector_carriers(element, float_vector_bit_widths):
            mnemonic = _FLOAT_BROADCAST_MNEMONICS[element.bit_width][
                carrier.register_bit_width
            ]
            rules.append(
                _splat_rule(
                    Scalar(element.name),
                    carrier.value_type,
                    f"{descriptor_key_prefix}.{mnemonic}.{carrier.descriptor_suffix}",
                    descriptor_lookup,
                    result_register_class=carrier.register_class,
                )
            )
    return tuple(rules)


def _packed_integer_literal_rules(
    descriptor_lookup: _DescriptorLookup,
) -> Iterable[DescriptorRule]:
    """Moves a subregister literal through one immediate and one low XMM lane."""
    for element in INTEGER_ELEMENTS:
        for width in AVX2_CARRIER_VECTOR_BIT_WIDTHS:
            if not element.bit_width < width < 128:
                continue
            move_bits = max(32, width)
            packed = ValueRef.temporary("packed")
            yield DescriptorRule(
                source_op=vector.vector_constanti,
                guards=(Guard.value_type("result", _full_vector_type(element, width)),),
                emit=(
                    EmitDescriptorOp(
                        descriptor=descriptor_lookup(
                            f"x86.scalar.movimm.gpr{move_bits}"
                        ),
                        results={"dst": packed},
                        result_types={"dst": Scalar(f"i{move_bits}")},
                        immediates={
                            f"imm{move_bits}": AttrProject.i64_array_pack_elements(
                                "values",
                                element=0,
                                count=element.lane_count(width),
                                bit_width=element.bit_width,
                            ),
                        },
                        form=DescriptorEmitForm.CONST,
                    ),
                    _op_emit(
                        descriptor=_low_lane_move(move_bits, descriptor_lookup),
                        operands={"input": packed},
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )


def _exact_lane_vector_rules(
    descriptor_lookup: _DescriptorLookup,
    *,
    load_descriptor_prefix: str,
    vector_bit_widths: tuple[int, ...],
    priority: int = 0,
) -> Iterable[DescriptorRule]:
    """Load full packets from literal attributes or proven operand bits."""
    for family in X86_VECTOR_STORAGE_FAMILIES:
        bits = family.element_bit_width
        for width in vector_bit_widths:
            lanes = width // bits
            descriptor = descriptor_lookup(
                f"{load_descriptor_prefix}.{_REGISTER_SUFFIXES[width]}"
            )
            for source, guards, data in (
                (
                    vector.vector_constanti,
                    (Guard.value_type("result", Vector(f"i{bits}", lanes=lanes)),),
                    AttrProject.i64_array_read_only_elements("values", bit_width=bits),
                ),
                (
                    vector.vector_from_elements,
                    (
                        Guard.operand_segment_count("elements", lanes),
                        Guard.operand_segment_exact_bits("elements", bit_width=bits),
                        Guard.value_type(
                            "result", Vector(family.element_names, lanes=lanes)
                        ),
                    ),
                    OperandSegmentProject.exact_bits_read_only(
                        "elements", bit_width=bits
                    ),
                ),
            ):
                yield DescriptorRule(
                    source_op=source,
                    priority=priority,
                    descriptor=descriptor,
                    guards=guards,
                    emit=(
                        EmitDescriptorOp(
                            descriptor=descriptor,
                            results={"dst": ValueRef.result("result")},
                            immediates={"data": data},
                            form=DescriptorEmitForm.OP,
                        ),
                    ),
                )


def _vector_bitcast_alias_rules(
    vector_bit_widths: tuple[int, ...],
) -> tuple[ValueAliasRule, ...]:
    """Reinterprets any numeric payload in one native SIMD register."""
    # Verification establishes equal bit counts. Prove that the input
    # occupies a native carrier and the result uses numeric SIMD lanes.
    # Its register width then follows even if the lane count changes.
    result = Vector(
        AVX2_PAYLOAD_ELEMENT_NAMES,
        minimum_lanes=1,
        maximum_lanes=max(vector_bit_widths) // 8,
    )
    return tuple(
        ValueAliasRule(
            source_op=vector.vector_bitcast,
            source=ValueRef.operand("input"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type(
                    "input",
                    Vector(
                        family.element_names, lanes=bits // family.element_bit_width
                    ),
                ),
                Guard.value_type("result", result),
            ),
        )
        for bits in vector_bit_widths
        for family in X86_VECTOR_STORAGE_FAMILIES
        if bits >= family.element_bit_width
    )


def _splat_rule(
    scalar_type: TypePattern,
    result_type: TypePattern,
    descriptor_key: str,
    descriptor_lookup: _DescriptorLookup,
    *,
    priority: int = 0,
    result_register_class: str | None = None,
) -> DescriptorRule:
    descriptor = descriptor_lookup(descriptor_key)
    return DescriptorRule(
        source_op=vector.vector_splat,
        descriptor=descriptor,
        guards=(
            Guard.value_type("scalar", scalar_type),
            Guard.value_type("result", result_type),
            *(
                (Guard.low_value_register_class("result", result_register_class),)
                if result_register_class is not None
                else ()
            ),
        ),
        emit=(
            _op_emit(
                descriptor=descriptor,
                operands={"value": ValueRef.operand("scalar")},
                results={"dst": ValueRef.result("result")},
            ),
        ),
        priority=priority,
    )


def _concat_rules(
    descriptor_lookup: _DescriptorLookup,
    input_bit_widths: tuple[int, ...],
) -> tuple[DescriptorRule, ...]:
    rules = []
    for family in X86_VECTOR_STORAGE_FAMILIES:
        for input_bit_width in input_bit_widths:
            if input_bit_width < family.element_bit_width:
                continue
            lane_count = input_bit_width // family.element_bit_width
            inputs = tuple(ValueRef.operand("inputs", element=i) for i in range(2))
            if input_bit_width < 128:
                mnemonic = {
                    8: "vpunpcklbw",
                    16: "vpunpcklwd",
                    32: "vpunpckldq",
                    64: "vpunpcklqdq",
                }[input_bit_width]
                descriptor = descriptor_lookup(f"x86.avx2.{mnemonic}.xmm")
                operands = {"lhs": inputs[0], "rhs": inputs[1]}
            else:
                descriptor = descriptor_lookup(
                    "x86.avx2.vinsertf128.concat.ymm"
                    if input_bit_width == 128
                    else "x86.avx512.vinserti64x4.concat.zmm"
                )
                operands = {"low": inputs[0], "high": inputs[1]}
            rules.append(
                DescriptorRule(
                    source_op=vector.vector_concat,
                    descriptor=descriptor,
                    guards=(
                        Guard.i64_range("axis", 0, 0),
                        Guard.operand_segment_count("inputs", 2),
                        Guard.value_type(
                            "inputs", Vector(family.element_names, lanes=lane_count)
                        ),
                        Guard.value_type(
                            "inputs",
                            Vector(family.element_names, lanes=lane_count),
                            element=1,
                        ),
                        Guard.value_type(
                            "result", Vector(family.element_names, lanes=lane_count * 2)
                        ),
                    ),
                    emit=(
                        _op_emit(
                            descriptor=descriptor,
                            operands=operands,
                            results={"dst": ValueRef.result("result")},
                        ),
                    ),
                )
            )
    return tuple(rules)


def _iota_splat(program: SimdProgram, field: str, bits: int) -> ValueRef:
    lane = ValueRef.operand(field)
    if program.width < 512:
        lane = program.emit(
            f"{field}_lane", _low_lane_move(bits, program.lookup), {"input": lane}
        )
    return program.emit(
        f"{field}s",
        program.instruction(_INTEGER_BROADCAST_MNEMONICS[bits]),
        {"value": lane},
    )


def _avx2_qword_steps(program: SimdProgram) -> ValueRef:
    # VMOVQ clears the upper lane. Swap the halves to get [0, step],
    # then add twice the step for the high pair of a YMM register.
    step = program.emit(
        "step_lane",
        _low_lane_move(64, program.lookup),
        {"input": ValueRef.operand("step")},
    )
    pair = program.emit(
        "low",
        program.lookup("x86.avx2.vpshufd.xmm"),
        {"source": step},
        {"control": 0x4E},
    )
    if program.width == 128:
        return pair
    add = program.lookup("x86.avx2.vpaddq.xmm")
    steps = program.emit(
        "steps", program.lookup("x86.avx2.vpbroadcastq.xmm"), {"value": step}
    )
    twice = program.emit("twice", add, {"lhs": steps, "rhs": steps})
    high = program.emit("high", add, {"lhs": pair, "rhs": twice})
    return program.emit(
        "offsets",
        program.lookup("x86.avx2.vinsertf128.concat.ymm"),
        {"low": pair, "high": high},
    )


def _iota_offsets(program: SimdProgram, bits: int, unit_step: bool) -> ValueRef:
    if bits == 64 and not unit_step and program.width < 512:
        return _avx2_qword_steps(program)
    # Narrower payloads consume a prefix of the same interned carrier.
    ordinals = program.literal(
        "ordinals",
        b"".join(
            lane.to_bytes(bits // 8, "little") for lane in range(program.width // bits)
        ),
    )
    if unit_step:
        return ordinals
    steps = _iota_splat(program, "step", bits)
    if bits == 8:
        return byte_product(program, "offsets", ordinals, steps, uniform_rhs=True)
    return program.binary(
        "offsets", {16: "vpmullw", 32: "vpmulld", 64: "vpmullq"}[bits], ordinals, steps
    )


def _integer_iota_rules(
    descriptor_lookup: _DescriptorLookup, widths: tuple[int, ...]
) -> Iterable[DescriptorRule]:
    for element in INTEGER_ELEMENTS:
        bits = element.bit_width
        operands = (
            Guard.value_type("base", Scalar(element.name)),
            Guard.value_type("step", Scalar(element.name)),
        )
        if bits in widths:
            move = _low_lane_move(bits, descriptor_lookup)
            yield DescriptorRule(
                source_op=vector.vector_iota,
                guards=(
                    *operands,
                    Guard.value_type("result", Vector(element.name, lanes=1)),
                ),
                emit=(
                    _op_emit(
                        descriptor=move,
                        operands={"input": ValueRef.operand("base")},
                        results={"dst": ValueRef.result("result")},
                    ),
                ),
            )
        # A source with scalar operands chooses its own packetization.
        # Match exact payloads so an irregular iota still splits into
        # pieces that its consumers can address.
        for width in widths:
            if width <= bits:
                continue
            for unit_step in (True, False):
                program = SimdProgram(descriptor_lookup, max(128, width))
                offsets = _iota_offsets(program, bits, unit_step)
                bases = _iota_splat(program, "base", bits)
                program.binary(
                    None,
                    {8: "vpaddb", 16: "vpaddw", 32: "vpaddd", 64: "vpaddq"}[bits],
                    bases,
                    offsets,
                )
                yield DescriptorRule(
                    source_op=vector.vector_iota,
                    guards=(
                        *operands,
                        Guard.value_type("result", _full_vector_type(element, width)),
                        *((Guard.value_i64_range("step", 1, 1),) if unit_step else ()),
                    ),
                    emit=program.emits,
                    priority=int(unit_step),
                )


def avx2_vector_construction_rules(
    descriptor_lookup: _DescriptorLookup,
) -> tuple[ContractCase, ...]:
    return (
        *_concat_rules(descriptor_lookup, (8, 16, 32, 64, 128)),
        *_vector_zero_rules(
            descriptor_lookup,
            descriptor_key_prefix="x86.avx2",
            vector_bit_widths=AVX2_VECTOR_BIT_WIDTHS,
        ),
        *_vector_ones_rules(
            descriptor_lookup,
            descriptor_prefix="x86.avx2.vpcmpeqd.ones",
            vector_bit_widths=AVX2_VECTOR_BIT_WIDTHS,
            priority=2,
        ),
        *_uniform_vector_constant_rules(
            descriptor_lookup,
            descriptor_key_prefix="x86.avx2",
            vector_bit_widths=AVX2_CARRIER_VECTOR_BIT_WIDTHS,
            broadcast_source=_IntegerBroadcastSource.XMM_LOW_LANE,
        ),
        *_vector_splat_rules(
            descriptor_lookup,
            descriptor_key_prefix="x86.avx2",
            integer_vector_bit_widths=AVX2_CARRIER_VECTOR_BIT_WIDTHS,
            float_vector_bit_widths=AVX2_CARRIER_VECTOR_BIT_WIDTHS,
            broadcast_source=_IntegerBroadcastSource.XMM_LOW_LANE,
        ),
        *_packed_integer_literal_rules(descriptor_lookup),
        *_exact_lane_vector_rules(
            descriptor_lookup,
            load_descriptor_prefix="x86.avx2.vmovdqu.rodata",
            vector_bit_widths=AVX2_VECTOR_BIT_WIDTHS,
        ),
        *_vector_bitcast_alias_rules(AVX2_CARRIER_VECTOR_BIT_WIDTHS),
        *_integer_iota_rules(descriptor_lookup, AVX2_CARRIER_VECTOR_BIT_WIDTHS),
    )


def avx512_fp16_vector_construction_rules(
    descriptor_lookup: _DescriptorLookup,
) -> tuple[ContractCase, ...]:
    """Constructs FP16 vectors including the 64-bit low-XMM payload."""
    low_xmm_type = Vector(FP16_ELEMENT.name, lanes=4)
    low_xmm_bits_type = Vector("i16", lanes=4)
    splat_rules = tuple(
        _splat_rule(
            Scalar(FP16_ELEMENT.name),
            _full_vector_type(FP16_ELEMENT, vector_bit_width),
            (
                "x86.avx512_fp16.vpbroadcastw.zmm.xmm"
                if vector_bit_width == 512
                else f"x86.avx2.vpbroadcastw.{_REGISTER_SUFFIXES[vector_bit_width]}"
            ),
            descriptor_lookup,
            # The AVX-512 base fragment also has a priority-1 storage splat
            # for the ordinary GPR scalar carrier. The FP16 feature overlay
            # must select its native XMM carrier instead.
            priority=2,
        )
        for vector_bit_width in AVX512_FP16_VECTOR_BIT_WIDTHS
    )
    return (
        integer_vector_constant_rule(
            low_xmm_bits_type,
            Vector("i16", lanes=8),
            16,
            descriptor_lookup("x86.scalar.movimm.gpr32"),
            descriptor_lookup("x86.avx2.vmovd.xmm.gpr32"),
            descriptor_lookup("x86.avx2.vpbroadcastw.xmm"),
        ),
        floating_vector_constant_bits_rule(
            low_xmm_type,
            _full_vector_type(FP16_ELEMENT, 128),
            FP16_ELEMENT.name,
            descriptor_lookup("x86.scalar.movimm.gpr32"),
            descriptor_lookup("x86.avx2.vmovd.xmm.gpr32"),
            descriptor_lookup("x86.avx2.vpbroadcastw.xmm"),
        ),
        *splat_rules,
    )


def avx512_vector_construction_rules(
    descriptor_lookup: _DescriptorLookup,
) -> tuple[ContractCase, ...]:
    return (
        *_concat_rules(descriptor_lookup, (256,)),
        *_vector_zero_rules(
            descriptor_lookup,
            descriptor_key_prefix="x86.avx512",
            vector_bit_widths=AVX512_VECTOR_BIT_WIDTHS,
        ),
        *_vector_ones_rules(
            descriptor_lookup,
            descriptor_prefix="x86.avx512.vpternlogd.ones",
            vector_bit_widths=AVX512_DIRECT_BROADCAST_VECTOR_BIT_WIDTHS,
            priority=3,
        ),
        *_uniform_vector_constant_rules(
            descriptor_lookup,
            descriptor_key_prefix="x86.avx512",
            vector_bit_widths=AVX512_DIRECT_BROADCAST_VECTOR_BIT_WIDTHS,
            broadcast_source=_IntegerBroadcastSource.GPR,
            priority=1,
        ),
        *_vector_splat_rules(
            descriptor_lookup,
            descriptor_key_prefix="x86.avx512",
            integer_vector_bit_widths=AVX512_DIRECT_BROADCAST_VECTOR_BIT_WIDTHS,
            float_vector_bit_widths=AVX512_VECTOR_BIT_WIDTHS,
            broadcast_source=_IntegerBroadcastSource.GPR,
            priority=1,
        ),
        *_exact_lane_vector_rules(
            descriptor_lookup,
            load_descriptor_prefix="x86.avx512.vmovdqu64.rodata",
            vector_bit_widths=(128, 256, 512),
            priority=1,
        ),
        *_vector_bitcast_alias_rules(AVX512_VECTOR_BIT_WIDTHS),
        *_integer_iota_rules(descriptor_lookup, AVX512_VECTOR_BIT_WIDTHS),
    )
