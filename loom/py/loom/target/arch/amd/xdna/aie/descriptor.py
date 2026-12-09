# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Projection of machine fields onto Low instruction descriptors."""

from loom.target.arch.amd.xdna.aie.encoding import InstructionFieldEncoding
from loom.target.arch.amd.xdna.aie.machine import ImmediateEncoding
from loom.target.low_descriptors import (
    Immediate,
    ImmediateEncodingSlice,
    ImmediateFlag,
    ImmediateKind,
)


def immediate_descriptor(
    form_name: str,
    field: InstructionFieldEncoding,
    immediate: ImmediateEncoding,
    encoding_id: int,
    *,
    source_symbolic: bool = False,
    read_only_data: bool = False,
) -> Immediate:
    """Expose the unscaled value and retain the placement of its encoded bits."""
    if immediate.allows_symbol_reference or source_symbolic:
        kind = ImmediateKind.ORDINAL
        flags = (ImmediateFlag.SYMBOLIC,) if source_symbolic else ()
    elif immediate.is_signed:
        kind = ImmediateKind.SIGNED
        flags = ()
    else:
        kind = ImmediateKind.UNSIGNED
        flags = ()
    if read_only_data:
        flags = (*flags, ImmediateFlag.READ_ONLY_DATA)
    fixed_zero_bits = immediate.step.bit_length() - 1
    if immediate.is_negative:
        minimum = -(1 << (immediate.encoded_width_bits + fixed_zero_bits))
        maximum = -immediate.step
    elif immediate.is_signed:
        semantic_bits = immediate.encoded_width_bits + fixed_zero_bits
        minimum = -(1 << (semantic_bits - 1))
        maximum = (1 << (semantic_bits - 1)) - immediate.step
    else:
        minimum = 0
        maximum = (
            1 << (immediate.encoded_width_bits + fixed_zero_bits)
        ) - immediate.step
    if len(field.mappings) != immediate.encoded_width_bits:
        raise ValueError(
            f"{form_name}.{field.name}: immediate width differs from the physical field"
        )
    slices = ()
    if len(field.ranges) > 1:
        slices = tuple(
            ImmediateEncodingSlice(part.placement, part.value_bit, part.bit_count)
            for part in field.ranges
        )
    return Immediate(
        field_name=field.name,
        kind=kind,
        flags=flags,
        bit_width=immediate.semantic_width_bits,
        value_step=immediate.step,
        encoding_field_id=0 if slices else field.placement,
        encoding_slices=slices,
        encoding_id=encoding_id,
        signed_min=minimum,
        unsigned_max=maximum,
    )
