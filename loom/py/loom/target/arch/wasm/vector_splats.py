# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Wasm SIMD splats for single packets and register tuples."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace

from loom.dialect.vector import defs as vector
from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    DescriptorRule,
    EmitDescriptorOp,
    EmitRegisterConcat,
    Guard,
    Scalar,
    TypePattern,
    ValueProject,
    ValueRef,
    Vector,
)
from loom.target.low_descriptors import Descriptor


def splat_result(
    emission: EmitDescriptorOp, packet_tuple: bool
) -> tuple[EmitDescriptorOp | EmitRegisterConcat, ...]:
    """Emits one v128 and reuses it for every register of a wider result."""
    if not packet_tuple:
        return (emission,)
    packet = ValueRef.temporary("packet")
    return (
        replace(
            emission,
            results={"dst": packet},
            result_types={"dst": DescriptorResultType()},
        ),
        EmitRegisterConcat(
            sources=(packet,),
            result=ValueRef.result("result"),
            unit_count=1,
            form=DescriptorEmitForm.PER_LANE_SEQUENCE,
        ),
    )


def _broadcast(instruction: Descriptor, value: ValueRef) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=instruction,
        operands={"value": value},
        results={"dst": ValueRef.result("result")},
        form=DescriptorEmitForm.OP,
    )


def _literal_packet(
    descriptor: Callable[[str], Descriptor],
    splat: Descriptor,
    carrier: str,
    lanes: int,
    value: ValueProject,
) -> tuple[tuple[EmitDescriptorOp, ...], EmitDescriptorOp]:
    if lanes == 2:
        # A 64-bit literal supplies both immediate words of v128.const.
        return (), EmitDescriptorOp(
            descriptor=descriptor("wasm.v128.const"),
            results={"dst": ValueRef.result("result")},
            immediates={"lo64": value, "hi64": value},
            form=DescriptorEmitForm.CONST,
        )
    # A scalar immediate and a splat use fewer bytes than v128.const.
    element = ValueRef.temporary("element")
    constant = EmitDescriptorOp(
        descriptor=descriptor(f"wasm.{carrier}.const"),
        results={"dst": element},
        result_types={"dst": Scalar(carrier)},
        immediates={"i32_value" if carrier == "i32" else "bits": value},
        form=DescriptorEmitForm.CONST,
    )
    return (constant,), _broadcast(splat, element)


def numeric_splat_rules(
    descriptor: Callable[[str], Descriptor],
    value_type: Callable[[str, TypePattern], Guard],
) -> Iterator[DescriptorRule]:
    # The vector carrier records a uint16 byte extent. Logical rank and the
    # number of live lanes in the final packet do not affect a splat.
    for carrier, shape, lanes, integers, floats in (
        ("i32", "i8x16", 16, ("i8",), ("f8E4M3", "f8E5M2")),
        ("i32", "i16x8", 8, ("i16",), ("f16", "bf16")),
        ("i32", "i32x4", 4, ("i32",), ()),
        ("f32", "f32x4", 4, (), ("f32",)),
        ("i64", "i64x2", 2, ("i64",), ()),
        ("f64", "f64x2", 2, (), ("f64",)),
    ):
        splat = descriptor(f"wasm.{shape}.splat")
        for minimum, maximum in ((1, lanes), (lanes + 1, 65535 // (16 // lanes))):
            packet_tuple = minimum > lanes
            bounds = {
                "minimum_static_elements": minimum,
                "maximum_static_elements": maximum,
            }
            elements = integers + floats
            yield DescriptorRule(
                source_op=vector.vector_splat,
                descriptor=splat,
                guards=(
                    value_type("scalar", Scalar(elements)),
                    value_type("result", Vector(elements, **bounds)),
                ),
                emit=splat_result(
                    _broadcast(splat, ValueRef.operand("scalar")), packet_tuple
                ),
            )
            for op, elements, value, guard in (
                (
                    vector.vector_splati,
                    integers,
                    ValueProject.exact_i64("result"),
                    Guard.value_exact_i64("result"),
                ),
                (
                    vector.vector_splatf,
                    floats,
                    ValueProject.float_bits("result"),
                    Guard.value_exact_float("result"),
                ),
            ):
                if not elements:
                    continue
                setup, packet = _literal_packet(
                    descriptor, splat, carrier, lanes, value
                )
                yield DescriptorRule(
                    source_op=op,
                    descriptor=packet.descriptor,
                    guards=(value_type("result", Vector(elements, **bounds)), guard),
                    emit=(*setup, *splat_result(packet, packet_tuple)),
                )
