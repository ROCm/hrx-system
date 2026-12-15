# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""x86 packed-dot source-to-low contract fragment."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

from loom.dialect.vector import ALL_VECTOR_OPS
from loom.dialect.vector import defs as vector
from loom.dsl import Op
from loom.target.arch.x86.contracts.rule_builders import (
    DescriptorLookup,
    SimdProgram,
)
from loom.target.arch.x86.descriptors import X86_AVX512_FEATURES_DESCRIPTOR_SET
from loom.target.arch.x86.packed_dot_data import (
    CONTRACT_FLAG_SATURATING,
    NUMERIC_BF16,
    NUMERIC_F16,
    NUMERIC_F32,
    NUMERIC_I8,
    NUMERIC_I32,
    NUMERIC_U8,
    X86_PACKED_DOT_DESCRIPTORS,
    PackedDotDescriptor,
    packed_dot_native_layout,
)
from loom.target.contracts import (
    ContractFragment,
    DescriptorMatrixRule,
    DescriptorRule,
    DotDescriptorCase,
    EmitDescriptorOp,
    Guard,
    GuardDiagnostic,
    TypePattern,
    ValueAliasRule,
    ValueRef,
    Vector,
    descriptor_by_key,
    dot_descriptor_rules,
)
from loom.target.emit.integer_dot import (
    dot_accumulator_rules,
    emit_halfword_dot,
    halfword_dot_rules,
    integer_dot_cases,
    nibble_dot_inputs,
)
from loom.target.low_descriptors import Descriptor

_DOT_TYPE_FIELD_NAMES = {
    "acc": "accumulator",
}

_DOT_KIND_DIAGNOSTIC = GuardDiagnostic(
    subject_role="attr",
    subject_name="kind",
    constraint_key="x86.packed_dot.kind",
)

_DOT_DESCRIPTOR_DIAGNOSTIC = GuardDiagnostic(
    subject_role="descriptor",
    subject_name="x86.packed_dot",
    constraint_key="x86.packed_dot.descriptor",
)

_DOT4I_KIND_BY_NUMERIC = {
    (NUMERIC_I8, NUMERIC_I8): "s8s8",
    (NUMERIC_U8, NUMERIC_I8): "u8s8",
    (NUMERIC_I8, NUMERIC_U8): "s8u8",
    (NUMERIC_U8, NUMERIC_U8): "u8u8",
}

_VECTOR_ELEMENT_BY_NUMERIC = {
    NUMERIC_BF16: "bf16",
    NUMERIC_F16: "f16",
    NUMERIC_F32: "f32",
    NUMERIC_I8: "i8",
    NUMERIC_I32: "i32",
    NUMERIC_U8: "i8",
}


@dataclass(frozen=True, slots=True)
class _PackedDotSourceCase:
    source_op: Op
    kind: str | None
    input_numeric_type: str


_PACKED_DOT_SOURCE_CASES = {
    **{
        (2, numeric_type, numeric_type, NUMERIC_F32, NUMERIC_F32): (
            _PackedDotSourceCase(
                source_op=vector.vector_dot2f,
                kind=None,
                input_numeric_type=numeric_type,
            )
        )
        for numeric_type in (NUMERIC_F16, NUMERIC_BF16)
    },
    **{
        (4, lhs_numeric_type, rhs_numeric_type, NUMERIC_I32, NUMERIC_I32): (
            _PackedDotSourceCase(
                source_op=vector.vector_dot4i,
                kind=kind,
                input_numeric_type=NUMERIC_I8,
            )
        )
        for (lhs_numeric_type, rhs_numeric_type), kind in _DOT4I_KIND_BY_NUMERIC.items()
    },
}


def _descriptor(key: str) -> Descriptor:
    return descriptor_by_key(X86_AVX512_FEATURES_DESCRIPTOR_SET, key)


def _vector_type(numeric_type: str, lane_count: int) -> TypePattern:
    return Vector(_VECTOR_ELEMENT_BY_NUMERIC[numeric_type], lanes=lane_count)


def _group_counts(width: int) -> tuple[int, ...]:
    # XMM also carries 32 and 64 bits. A three-group tail has no 96-bit
    # carrier and decomposes into a pair and a single group.
    return (2, 4) if width == 128 else (width // 32,)


def _integer_dot_type(element: str, groups: int) -> TypePattern:
    lanes_per_group = 4 if element == "i8" else 1
    if groups == 2:
        return Vector(
            element, minimum_lanes=lanes_per_group, maximum_lanes=2 * lanes_per_group
        )
    return Vector(element, lanes=groups * lanes_per_group)


def integer_dot_pair_rules(
    descriptor_lookup: DescriptorLookup, register_bit_width: int
) -> Iterator[DescriptorRule]:
    """Keeps complete and partial packets in SIMD registers without VNNI."""

    def build(bits: int, lhs_signed: bool, rhs_signed: bool) -> list[EmitDescriptorOp]:
        program = SimdProgram(descriptor_lookup, register_bit_width)
        shifts = {"shl": "vpsllw", "shr_s": "vpsraw", "shr_u": "vpsrlw"}
        emit_halfword_dot(
            bits,
            lhs_signed,
            rhs_signed,
            shift=lambda name, op, value, amount: program.shift(
                name, shifts[op], value, amount
            ),
            product=lambda name, x, y: program.binary(name, "vpmaddwd", x, y),
            add=lambda name, x, y: program.binary(name, "vpaddd", x, y),
        )
        return program.emits

    dot = SimdProgram(descriptor_lookup, register_bit_width).instruction("vpmaddwd")
    for groups in _group_counts(register_bit_width):
        yield from halfword_dot_rules(dot, _integer_dot_type("i32", groups), build)


def _byte_dot_program(
    data: PackedDotDescriptor, bits: int, lhs_signed: bool, rhs_signed: bool
) -> tuple[SimdProgram, bool]:
    program = SimdProgram(_descriptor, data.vector_bit_width)
    dot = _descriptor(data.key)
    mixed = data.lhs_numeric_type == NUMERIC_U8
    if bits == 4:
        lhs, rhs, scale = nibble_dot_inputs(
            lhs_signed, rhs_signed, mask=program.mask, shift=program.align
        )
        # Unscaled u4 fits in either byte interpretation. Put it on the
        # unsigned port if there is only one signed input.
        if mixed and lhs_signed and not rhs_signed:
            lhs, rhs = rhs, lhs
    else:
        lhs, rhs = (ValueRef.operand("lhs"),), (ValueRef.operand("rhs"),)
        scale = 0

    # The scaled products are exact. Add the live i32 accumulator only once
    # the dot is back in the original units.
    acc = ValueRef.operand("acc")
    initial = program.zero() if scale else acc
    final = "scaled" if scale else None

    def accumulate(
        name: str | None,
        start: ValueRef,
        left: tuple[ValueRef, ...],
        right: tuple[ValueRef, ...],
    ) -> ValueRef:
        for index, (x, y) in enumerate(zip(left, right, strict=True)):
            result = name if index == len(left) - 1 else f"{name or 'product'}_even"
            start = program.emit(result, dot, {"acc": start, "lhs": x, "rhs": y})
        return start

    # VPDPBUSD has one unsigned and one signed input. Flipping bit 7
    # changes origin by +128 on the unsigned port or -128 on the signed
    # port. Subtract a second dot with that same high bit to compensate.
    if mixed and (bits == 8 or (lhs_signed and rhs_signed)):
        high = program.constant("high", 0x80)
        xor = "vpxord" if program.width == 512 else "vpxor"
        values = lhs if lhs_signed else rhs
        biased = tuple(
            program.binary(f"biased_{i}", xor, x, high) for i, x in enumerate(values)
        )
        bias = (high,) * len(values)
        product = accumulate(
            "product",
            initial,
            biased if lhs_signed else lhs,
            rhs if lhs_signed else biased,
        )
        correction = accumulate(
            "correction",
            program.zero(),
            bias if lhs_signed else lhs,
            rhs if lhs_signed else bias,
        )
        total = program.binary(final, "vpsubd", product, correction)
    else:
        total = accumulate(final, initial, lhs, rhs)
    if scale:
        unscaled = program.shift("unscaled", "vpsrad", total, scale)
        program.binary(None, "vpaddd", unscaled, acc)
    return program, bool(scale)


def _composed_dot_rules() -> Iterator[DescriptorRule]:
    # The packed-dot-only profile supplies dots without the SIMD operations
    # needed to prepare the inputs. Require both from the selected target.
    for data in X86_PACKED_DOT_DESCRIPTORS:
        if data.mnemonic not in ("vpdpbusd", "vpdpbssd"):
            continue
        mixed = data.lhs_numeric_type == NUMERIC_U8
        for bits, op, kind, left_signed, right_signed in integer_dot_cases():
            if bits == 8 and (not mixed or left_signed != right_signed):
                continue
            program, has_final_add = _byte_dot_program(
                data, bits, left_signed, right_signed
            )
            dot = _descriptor(data.key)
            for groups in _group_counts(data.vector_bit_width):
                rule = DescriptorRule(
                    source_op=op,
                    descriptor=dot,
                    guards=(
                        Guard.enum_attr_equals("kind", kind),
                        Guard.value_type("result", _integer_dot_type("i32", groups)),
                        Guard.descriptor_available(dot),
                        Guard.descriptor_available(program.emits[0].descriptor),
                    ),
                    emit=program.emits,
                    priority=1 if mixed else 2,
                )
                if has_final_add:
                    yield from dot_accumulator_rules(rule)
                else:
                    yield rule


def _type_diagnostic(field: str) -> GuardDiagnostic:
    field_name = _DOT_TYPE_FIELD_NAMES.get(field, field)
    return GuardDiagnostic(
        subject_role="type",
        subject_name=field,
        constraint_key=f"x86.packed_dot.{field_name}_type",
    )


def _packed_dot_cases(
    descriptor_data: PackedDotDescriptor,
) -> Iterator[DotDescriptorCase]:
    native_shape = packed_dot_native_layout(descriptor_data).shape
    source_case = _PACKED_DOT_SOURCE_CASES.get(
        (
            native_shape.k,
            descriptor_data.lhs_numeric_type,
            descriptor_data.rhs_numeric_type,
            descriptor_data.accumulator_numeric_type,
            descriptor_data.result_numeric_type,
        )
    )
    if source_case is None:
        return
    descriptor = _descriptor(descriptor_data.key)
    group_counts = (
        _group_counts(descriptor_data.vector_bit_width)
        if source_case.kind
        else (native_shape.block_count,)
    )
    for groups in group_counts:
        if source_case.kind is not None:
            source_type = _integer_dot_type("i8", groups)
            result_type = _integer_dot_type("i32", groups)
        else:
            source_type = _vector_type(
                source_case.input_numeric_type,
                groups * native_shape.k,
            )
            result_type = _vector_type(
                descriptor_data.result_numeric_type,
                groups,
            )
        yield DotDescriptorCase(
            source_op=source_case.source_op,
            descriptor=descriptor,
            lhs_type=source_type,
            rhs_type=source_type,
            accumulator_type=result_type,
            result_type=result_type,
            kind=source_case.kind,
            priority=2 if source_case.kind is not None else 0,
        )


def _packed_dot_rules() -> tuple[DescriptorRule, ...]:
    cases: list[DotDescriptorCase] = []
    reversed_cases: list[DotDescriptorCase] = []
    for descriptor_data in X86_PACKED_DOT_DESCRIPTORS:
        if descriptor_data.flags & CONTRACT_FLAG_SATURATING:
            continue
        for case in _packed_dot_cases(descriptor_data):
            cases.append(case)
            # VNNI includes unsigned x signed. An instruction for the other
            # order, when available, takes precedence over reversing operands.
            if case.kind in ("u8s8", "s8u8"):
                kind = "s8u8" if case.kind == "u8s8" else "u8s8"
                reversed_cases.append(replace(case, kind=kind, priority=1))
    return tuple(
        rule
        for candidates, lhs, rhs in (
            (cases, "lhs", "rhs"),
            (reversed_cases, "rhs", "lhs"),
        )
        for rule in dot_descriptor_rules(
            candidates,
            source_lhs=lhs,
            source_rhs=rhs,
            kind_diagnostic=_DOT_KIND_DIAGNOSTIC,
            type_diagnostics={
                field: _type_diagnostic(field)
                for field in ("lhs", "rhs", "acc", "result")
            },
            descriptor_diagnostic=_DOT_DESCRIPTOR_DIAGNOSTIC,
        )
    )


def _packed_byte_alias_rules() -> tuple[ValueAliasRule, ...]:
    # The packed-dot fragment is shared by feature profiles with different
    # register widths. Verification proves the bit counts match. A bitcast
    # can alias only a packet the selected target maps to one register.
    byte_type = Vector("i8", minimum_lanes=4, maximum_lanes=64)
    word_type = Vector("i32", minimum_lanes=1, maximum_lanes=16)
    return tuple(
        ValueAliasRule(
            source_op=vector.vector_bitcast,
            source=ValueRef.operand("input"),
            result=ValueRef.result("result"),
            guards=(
                Guard.value_type("input", source_type),
                Guard.value_type("result", result_type),
                Guard.low_value_register_unit_count("input", 1),
            ),
        )
        for source_type, result_type in (
            (byte_type, word_type),
            (word_type, byte_type),
        )
    )


X86_PACKED_DOT_CONTRACT_DIALECT_OPS = {
    "vector": ALL_VECTOR_OPS,
}

X86_PACKED_DOT_CONTRACT_FRAGMENT = ContractFragment(
    name="x86.packed_dot",
    descriptor_set=X86_AVX512_FEATURES_DESCRIPTOR_SET,
    public_header="loom/target/arch/x86/contracts/packed_dot.h",
    cases=(
        *_packed_byte_alias_rules(),
        *_packed_dot_rules(),
        *_composed_dot_rules(),
        DescriptorMatrixRule(source_op=vector.vector_mma, source="vector_mma"),
    ),
)
