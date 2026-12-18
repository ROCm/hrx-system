# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared builders for x86 source-to-low contract rules."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from loom.target.arch.x86.vector_families import VectorElement
from loom.target.contracts import (
    AttrProject,
    DescriptorEmitForm,
    DescriptorResultType,
    EmitDescriptorOp,
    Guard,
    ReadOnlyDataLiteral,
    TypePattern,
    ValueProject,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor

DescriptorLookup = Callable[[str], Descriptor]

_ZMM_SWAP_256_BIT_HALVES_CONTROL = 0x4E
_ZMM_SWAP_128_BIT_QUARTERS_CONTROL = 0xB1

_VECTOR_CARRIERS = {
    8: (128, "xmm", "x86.xmm"),
    16: (128, "xmm", "x86.xmm"),
    32: (128, "xmm", "x86.xmm"),
    64: (128, "xmm", "x86.xmm"),
    128: (128, "xmm", "x86.xmm"),
    256: (256, "ymm", "x86.ymm"),
    512: (512, "zmm", "x86.zmm"),
}


@dataclass(frozen=True, slots=True)
class VectorCarrier:
    """One physical register carrier for a range of logical vector widths."""

    register_bit_width: int
    descriptor_suffix: str
    register_class: str
    value_type: TypePattern

    def arithmetic_guards(
        self, descriptor: Descriptor | None = None
    ) -> tuple[Guard, ...]:
        """Match a numeric payload shared by the inputs and result via SameType."""
        guards = [Guard.value_type("result", self.value_type)]
        # An exact numeric vector type fixes its register class. A lane range
        # can also include widths with no carrier, such as three bytes.
        if self.value_type.minimum_lanes is not None:
            guards.append(Guard.low_value_register_class("result", self.register_class))
        if descriptor is not None and descriptor.feature_mask_words:
            guards.append(Guard.descriptor_available(descriptor))
        return tuple(guards)


def emit_descriptor_op(
    *,
    descriptor: Descriptor,
    operands: Mapping[str, ValueRef] | None = None,
    results: Mapping[str, ValueRef] | None = None,
    result_types: Mapping[str, TypePattern | DescriptorResultType] | None = None,
    immediates: Mapping[str, AttrProject | ReadOnlyDataLiteral | ValueProject | int]
    | None = None,
) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands={} if operands is None else dict(operands),
        results={} if results is None else dict(results),
        result_types=None if result_types is None else dict(result_types),
        immediates={} if immediates is None else dict(immediates),
        form=DescriptorEmitForm.OP,
    )


def value_type_guards(
    fields: Iterable[str],
    type_pattern: TypePattern,
) -> tuple[Guard, ...]:
    return tuple(Guard.value_type(field, type_pattern) for field in fields)


def full_vector_type(element: VectorElement, vector_bit_width: int) -> TypePattern:
    return Vector(element.name, lanes=element.lane_count(vector_bit_width))


def vector_carriers(
    element: VectorElement, vector_bit_widths: Sequence[int]
) -> tuple[VectorCarrier, ...]:
    """Groups logical vector widths by their physical register carrier."""
    grouped_widths: dict[tuple[int, str, str], list[int]] = {}
    for vector_bit_width in vector_bit_widths:
        if vector_bit_width < element.bit_width:
            continue
        carrier = _VECTOR_CARRIERS[vector_bit_width]
        grouped_widths.setdefault(carrier, []).append(vector_bit_width)

    carriers: list[VectorCarrier] = []
    for (
        register_bit_width,
        descriptor_suffix,
        register_class,
    ), logical_widths in grouped_widths.items():
        minimum_width = min(logical_widths)
        maximum_width = max(logical_widths)
        expected_widths = [
            vector_bit_width
            for vector_bit_width, carrier in _VECTOR_CARRIERS.items()
            if carrier == (register_bit_width, descriptor_suffix, register_class)
            and minimum_width <= vector_bit_width <= maximum_width
            and vector_bit_width >= element.bit_width
        ]
        if sorted(logical_widths) != expected_widths:
            raise ValueError(
                f"non-contiguous {element.name} widths cannot share a ranged "
                f"{register_class} rule: {logical_widths}"
            )
        minimum_lanes = element.lane_count(minimum_width)
        maximum_lanes = element.lane_count(maximum_width)
        value_type = (
            Vector(element.name, lanes=minimum_lanes)
            if minimum_lanes == maximum_lanes
            else Vector(
                element.name,
                minimum_lanes=minimum_lanes,
                maximum_lanes=maximum_lanes,
            )
        )
        carriers.append(
            VectorCarrier(
                register_bit_width,
                descriptor_suffix,
                register_class,
                value_type,
            )
        )
    return tuple(carriers)


class SimdProgram:
    """Builds a sequence of operations in one physical SIMD carrier."""

    def __init__(self, descriptor_lookup: DescriptorLookup, width: int) -> None:
        self.lookup = descriptor_lookup
        self.width = width
        self.suffix = {128: "xmm", 256: "ymm", 512: "zmm"}[width]
        self.tier = "avx512" if width == 512 else "avx2"
        self.emits: list[EmitDescriptorOp] = []
        self.constants: dict[bytes, ValueRef] = {}

    def instruction(self, name: str) -> Descriptor:
        return self.lookup(f"x86.{self.tier}.{name}.{self.suffix}")

    def emit(
        self,
        name: str | None,
        descriptor: Descriptor,
        operands: dict[str, ValueRef] | None = None,
        immediates: dict[str, int | ReadOnlyDataLiteral | ValueProject] | None = None,
    ) -> ValueRef:
        result = ValueRef.result("result") if name is None else ValueRef.temporary(name)
        self.emits.append(
            emit_descriptor_op(
                descriptor=descriptor,
                operands=operands,
                results={"dst": result},
                result_types={"dst": DescriptorResultType()}
                if name is not None
                else None,
                immediates=immediates,
            )
        )
        return result

    def literal(self, name: str, data: bytes) -> ValueRef:
        if data not in self.constants:
            load = "vmovdqu64.rodata" if self.width == 512 else "vmovdqu.rodata"
            self.constants[data] = self.emit(
                name,
                self.instruction(load),
                immediates={"data": ReadOnlyDataLiteral(data)},
            )
        return self.constants[data]

    def constant(self, name: str, byte: int) -> ValueRef:
        return self.literal(name, bytes([byte]) * (self.width // 8))

    def zero(self) -> ValueRef:
        data = bytes(self.width // 8)
        if data not in self.constants:
            self.constants[data] = self.emit("zero", self.instruction("vxorps.zero"))
        return self.constants[data]

    def mask(self, name: str, value: ValueRef, byte: int) -> ValueRef:
        opcode = "vpandd" if self.width == 512 else "vpand"
        return self.binary(name, opcode, value, self.constant(f"mask_{byte}", byte))

    def align(self, name: str, value: ValueRef, amount: int) -> ValueRef:
        return self.shift(
            name, "vpslld" if amount > 0 else "vpsrld", value, abs(amount)
        )

    def binary(
        self, name: str | None, opcode: str, x: ValueRef, y: ValueRef
    ) -> ValueRef:
        return self.emit(name, self.instruction(opcode), {"lhs": x, "rhs": y})

    def shift(
        self, name: str, opcode: str, value: ValueRef, amount: int | ValueProject
    ) -> ValueRef:
        return self.emit(
            name, self.instruction(opcode), {"source": value}, {"shift": amount}
        )


def zmm_reduction_emit_chain(
    input_value: ValueRef,
    combine: Descriptor,
    element_bit_width: int,
    descriptor_lookup: DescriptorLookup,
    *,
    temporary_prefix: str = "",
) -> tuple[tuple[EmitDescriptorOp, ...], ValueRef, tuple[Descriptor, ...]]:
    """Reduces an associative, commutative ZMM value.

    The scalar result is replicated in lane zero of each XMM quarter.
    """
    shuffle = descriptor_lookup("x86.avx512.vshufi64x2.zmm")
    shift = descriptor_lookup("x86.avx512.vpsrldq.zmm")
    emits: list[EmitDescriptorOp] = []
    reduced = input_value
    for control, stage_name in (
        (_ZMM_SWAP_256_BIT_HALVES_CONTROL, "half"),
        (_ZMM_SWAP_128_BIT_QUARTERS_CONTROL, "quarter"),
    ):
        shuffled = ValueRef.temporary(f"{temporary_prefix}{stage_name}_shuffled")
        next_reduced = ValueRef.temporary(f"{temporary_prefix}{stage_name}_combined")
        emits.extend(
            (
                emit_descriptor_op(
                    descriptor=shuffle,
                    operands={"lhs": reduced, "rhs": reduced},
                    results={"dst": shuffled},
                    result_types={"dst": DescriptorResultType()},
                    immediates={"control": control},
                ),
                emit_descriptor_op(
                    descriptor=combine,
                    operands={"lhs": reduced, "rhs": shuffled},
                    results={"dst": next_reduced},
                    result_types={"dst": DescriptorResultType()},
                ),
            )
        )
        reduced = next_reduced

    shift_bytes = 8
    ordinal = 0
    while shift_bytes >= element_bit_width // 8:
        shifted = ValueRef.temporary(f"{temporary_prefix}shifted{ordinal}")
        next_reduced = ValueRef.temporary(f"{temporary_prefix}reduced{ordinal}")
        emits.extend(
            (
                emit_descriptor_op(
                    descriptor=shift,
                    operands={"source": reduced},
                    results={"dst": shifted},
                    result_types={"dst": DescriptorResultType()},
                    immediates={"bytes": shift_bytes},
                ),
                emit_descriptor_op(
                    descriptor=combine,
                    operands={"lhs": reduced, "rhs": shifted},
                    results={"dst": next_reduced},
                    result_types={"dst": DescriptorResultType()},
                ),
            )
        )
        reduced = next_reduced
        ordinal += 1
        shift_bytes //= 2

    return tuple(emits), reduced, (shuffle, shift)
