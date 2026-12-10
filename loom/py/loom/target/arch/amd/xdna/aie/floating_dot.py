# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Adjacent halfword pairs consumed by two ordered native products."""

from dataclasses import dataclass

from loom.target.contracts import (
    DescriptorEmitForm,
    DescriptorResultType,
    EmitDescriptorOp,
    SourceValueKind,
    ValueRef,
)
from loom.target.low_descriptors import Descriptor, OperandRole


def constant(descriptor: Descriptor, result: ValueRef, bits: int) -> EmitDescriptorOp:
    return EmitDescriptorOp(
        descriptor=descriptor,
        results={"dst": result},
        result_types={"dst": DescriptorResultType()},
        immediates={"i": bits},
        form=DescriptorEmitForm.CONST,
    )


def register_op(
    descriptor: Descriptor, result: ValueRef, *operands: ValueRef
) -> EmitDescriptorOp:
    fields = (
        o.field_name for o in descriptor.operands if o.role is OperandRole.OPERAND
    )
    return EmitDescriptorOp(
        descriptor=descriptor,
        operands=dict(zip(fields, operands, strict=True)),
        results={"dst": result},
        result_types={"dst": DescriptorResultType()}
        if result.kind is SourceValueKind.TEMPORARY
        else None,
        form=DescriptorEmitForm.OP,
    )


@dataclass(frozen=True)
class DotTerm:
    # Shuffle selector shared by the two factors.
    selector: EmitDescriptorOp
    # Ordered halfword streams still to gather from packed operands.
    gathers: tuple[EmitDescriptorOp, ...]
    # The odd product always accumulates into the even product.
    product: EmitDescriptorOp


def dot_terms(
    move: Descriptor,
    shuffle: Descriptor,
    selectors: tuple[int, int],
    products: tuple[Descriptor, Descriptor],
    control: ValueRef,
    initial: ValueRef | None,
    result: ValueRef,
    *,
    lhs: tuple[ValueRef, ValueRef],
    rhs: tuple[ValueRef, ValueRef] | None,
) -> tuple[DotTerm, DotTerm]:
    """Splits each pair along the last axis, preserving outer coordinates.

    A packed factor names two consecutive X views. Short factors repeat
    the same view. A fused RHS interleave already supplies the two streams.
    Keeping the gathers separate lets a conversion-heavy recipe produce
    each stream at its use without changing the arithmetic order.
    """
    terms = []
    for group, selector, op in zip(("even", "odd"), selectors, products, strict=True):
        mode = ValueRef.temporary(f"{group}_control")
        gathers = []
        operands = [] if initial is None else [initial]
        for field, chunks in (("lhs", lhs), ("rhs", rhs)):
            if chunks is None:
                operands.append(ValueRef.operand(group, source_node="interleave"))
            else:
                lanes = ValueRef.temporary(f"{field}_{group}")
                gathers.append(register_op(shuffle, lanes, *chunks, mode))
                operands.append(lanes)
        initial = ValueRef.temporary("even_accumulator") if group == "even" else result
        terms.append(
            DotTerm(
                constant(move, mode, selector),
                tuple(gathers),
                register_op(op, initial, *operands, control),
            )
        )
    return terms[0], terms[1]
