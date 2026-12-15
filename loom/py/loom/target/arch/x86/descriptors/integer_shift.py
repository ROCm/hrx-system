# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Packed shifts with one immediate or XMM count for the entire register."""

from collections.abc import Iterator

from loom.target.arch.x86 import native_vector as native
from loom.target.arch.x86.vector_families import (
    AVX2_UNIFORM_SHIFT_FAMILIES,
    AVX512_UNIFORM_SHIFT_FAMILIES,
    AVX512VL_UNIFORM_SHIFT_FAMILIES,
)
from loom.target.low_descriptors import (
    Descriptor,
    DescriptorFlag,
    Immediate,
    ImmediateKind,
)

from .common import (
    _asm,
    _avx512_descriptor,
    _vector_i32_schedule_class,
    _vector_operand,
    _vector_result,
    _vex_descriptor,
    _xmm_operand,
)

_REGISTER_SUFFIXES = {128: "xmm", 256: "ymm", 512: "zmm"}


def uniform_shift_descriptors(*, evex: bool) -> Iterator[Descriptor]:
    """Shares the count shape across VEX and EVEX register widths."""
    prefix = "avx512" if evex else "avx2"
    widths = (128, 256, 512) if evex else (128, 256)
    for immediate, families, instructions in (
        (
            True,
            AVX512_UNIFORM_SHIFT_FAMILIES if evex else AVX2_UNIFORM_SHIFT_FAMILIES,
            native.AVX512_UNIFORM_SHIFT_IMMEDIATE
            if evex
            else native.AVX2_UNIFORM_SHIFT_IMMEDIATE,
        ),
        (
            False,
            AVX512VL_UNIFORM_SHIFT_FAMILIES if evex else AVX2_UNIFORM_SHIFT_FAMILIES,
            (native.VPSRAQ_COUNT,) if evex else native.AVX2_UNIFORM_SHIFT_COUNT,
        ),
    ):
        for family, instruction in zip(families, instructions, strict=True):
            for width in widths:
                suffix = _REGISTER_SUFFIXES[width]
                form = family.mnemonic if immediate else f"{family.mnemonic}.count"
                name = f"{form}.{suffix}"
                source = (_vector_result(width), _vector_operand(width, "source"))
                descriptor = Descriptor(
                    key=f"x86.{prefix}.{name}",
                    mnemonic=family.mnemonic,
                    semantic_tag=f"{family.semantic}.{family.element.name}x{family.element.lane_count(width)}",
                    operands=source if immediate else (*source, _xmm_operand("count")),
                    immediates=(
                        Immediate(
                            "shift",
                            ImmediateKind.UNSIGNED,
                            bit_width=8,
                            unsigned_max=255,
                        ),
                    )
                    if immediate
                    else (),
                    asm_forms=_asm(
                        mnemonic=f"avx512.{name}" if evex else name,
                        results=("dst",),
                        operands=("source",) if immediate else ("source", "count"),
                        immediates=("shift",) if immediate else (),
                    ),
                    schedule_class=_vector_i32_schedule_class(width),
                    flags=(DescriptorFlag.DEAD_REMOVABLE,),
                )
                yield (
                    _avx512_descriptor(descriptor, instruction, scalar=False)
                    if evex
                    else _vex_descriptor(descriptor, instruction)
                )
