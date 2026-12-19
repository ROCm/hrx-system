# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared AIE2P vector and accumulator shapes and assembly helpers."""

from enum import Enum

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie.arithmetic import register_op
from loom.target.arch.amd.xdna.aie.vector_views import VectorViews
from loom.target.arch.amd.xdna.aie2p.core_descriptors import (
    AIE2P_CORE_DESCRIPTOR_SET,
)
from loom.target.contracts import (
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    Guard,
    TypePattern,
    ValueRef,
    Vector,
    descriptor_by_key,
)
from loom.target.low_descriptors import Descriptor

# Ordinary vectors retain one or two full X carriers independently of their
# logical extent. F32 excludes vector<32xf32>, whose accumulator contract uses
# a distinct physical representation.
BITCAST_VECTOR_CARRIER_SPECS = (
    (("i8", "f8E4M3", "f8E5M2"), 1, 128),
    (("i16", "f16", "bf16"), 2, 64),
    (("i32",), 4, 32),
    (("f32",), 4, 31),
    (("i64", "f64"), 8, 16),
)

# Index-shaped values use the same 32-bit X representation as i32 values but
# are excluded from numeric reinterpretation bitcasts.
VECTOR_CARRIER_SPECS = (
    *BITCAST_VECTOR_CARRIER_SPECS,
    (("index", "offset"), 4, 32),
)


def float_carrier_type(element: str, minimum: int, maximum: int) -> TypePattern:
    """Matches static shapes sharing the packet program's physical registers."""
    # Only the flat 32-lane F32 type takes a two-unit accumulator.
    # Ranked F32 shapes of that extent retain ordinary vector registers.
    if element == "f32" and minimum == maximum == 32:
        return Vector(element, lanes=32)
    return Vector(
        element, minimum_static_elements=minimum, maximum_static_elements=maximum
    )


class SplatCarrier(Enum):
    """Register groups filled by replicating one 512-bit broadcast."""

    X = "x"
    Y = "y"
    C = "c"
    D = "d"


def splat_emits(
    broadcast: Descriptor, scalar: ValueRef, carrier: SplatCarrier
) -> tuple[EmitDescriptorOp | EmitRegisterConcat, ...]:
    result = ValueRef.result("result")
    if carrier is SplatCarrier.X:
        return (register_op(broadcast, result, scalar),)
    packet = ValueRef.temporary("packet")
    emits = [register_op(broadcast, packet, scalar)]
    if carrier in (SplatCarrier.C, SplatCarrier.D):
        move = descriptor_by_key(
            AIE2P_CORE_DESCRIPTOR_SET, "amd.xdna.aie2p.move.vector512.to.accumulator512"
        )
        unit = ValueRef.temporary("accumulator_unit")
        emits.append(register_op(move, unit, packet))
        packet = unit
    copies = 4 if carrier is SplatCarrier.D else 2
    return (*emits, EmitRegisterConcat(sources=(packet,) * copies, result=result))


def splat_rule(
    scalar_type: TypePattern,
    result_type: TypePattern,
    descriptor_key: str,
    *,
    carrier: SplatCarrier = SplatCarrier.X,
    report_key: str = "",
) -> DescriptorRule:
    descriptor = descriptor_by_key(AIE2P_CORE_DESCRIPTOR_SET, descriptor_key)
    return DescriptorRule(
        source_op=vector.vector_splat,
        descriptor=descriptor,
        guards=(
            Guard.value_type("scalar", scalar_type),
            Guard.value_type("result", result_type),
        ),
        emit=splat_emits(descriptor, ValueRef.operand("scalar"), carrier),
        report_key=report_key,
    )


VECTOR_VIEWS = VectorViews(
    literal=descriptor_by_key(
        AIE2P_CORE_DESCRIPTOR_SET, "amd.xdna.aie2p.constant.i32.mova"
    ),
    shift=descriptor_by_key(
        AIE2P_CORE_DESCRIPTOR_SET, "amd.xdna.aie2p.shift.bytes.x.configured"
    ),
)
