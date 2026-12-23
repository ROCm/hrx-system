# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE2/Phoenix array-program instruction vocabulary.

The descriptors retain the high-level contracts produced by pipeline
realization. Native NPU1 planning and transaction serialization consume these
rows later. All coordinates are compiler-visible NPU1 coordinates (columns
0..3, compute rows 2..5). Addresses and lengths are bytes.

`lock.init` initializes one tile-local hardware semaphore before the first
group starts. `group N` declares that the next N array actions may overlap and
that all of them complete before the following instruction. `program.run`
starts one already compiled AIE2 core entry on a compute tile and completes
when the core reaches DONE. `dma.load` and `dma.store` move one statically
addressed record between an invocation binding and a compute tile's local
memory; optional word dimensions encode a strided external traversal, and
acquire_lock/release_lock name the compute tile's semaphore pair installed on
the transfer descriptor.

The descriptor set contains no AIE2P FIFO-register, BFP, block-format, or
2048-bit accumulator forms.
"""

from __future__ import annotations

from pathlib import Path

from loom.target.low_descriptors import (
    AsmForm,
    AsmImmediate,
    Descriptor,
    DescriptorFlag,
    DescriptorSet,
    Effect,
    EffectKind,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    IssueUse,
    LatencyKind,
    ModelQuality,
    Resource,
    ResourceKind,
    ScheduleClass,
)

_KEY = "amd.xdna.aie2.array"
_FIELD_BITS = {
    "column": 16,
    "row": 16,
    "storage_bytes": 32,
    "count": 32,
    "lock": 16,
    "value": 32,
    "acquire_lock": 16,
    "release_lock": 16,
    "binding_offset": 57,
    "word_d0_wrap": 32,
    "word_d1_step": 32,
    "word_d1_wrap": 32,
    "word_d2_step": 32,
    "word_d2_wrap": 32,
    "word_d3_step": 32,
}
_ENTRY = ("entry",)
_WORD_DIMENSIONS = tuple(
    field
    for axis in range(3)
    for field in (f"word_d{axis}_wrap", f"word_d{axis + 1}_step")
)
_DEFAULTS = {
    "storage_bytes": 0,
    **dict.fromkeys(_WORD_DIMENSIONS, 0),
}
_SCHEDULE = f"{_KEY}.schedule"
_CONTROL = f"{_KEY}.control"


def _operation(
    name: str, fields: tuple[str, ...], attributes: tuple[str, ...] = ()
) -> Descriptor:
    return Descriptor(
        key=f"{_KEY}.{name}",
        mnemonic=name,
        semantic_tag=f"array.{name}",
        operands=(),
        immediates=tuple(
            Immediate(
                field,
                ImmediateKind.ORDINAL,
                bit_width=32,
                unsigned_max=2**32 - 1,
                flags=(ImmediateFlag.SYMBOLIC,),
            )
            if field in _ENTRY
            else Immediate(
                field,
                ImmediateKind.UNSIGNED,
                bit_width=64,
                flags=(ImmediateFlag.DEFAULT_VALUE,) if field in _DEFAULTS else (),
                default_value=_DEFAULTS.get(field, 0),
                unsigned_max=(1 << _FIELD_BITS.get(field, 32)) - 1,
            )
            for field in fields + attributes
        ),
        asm_forms=(
            AsmForm(
                mnemonic=name,
                immediates=tuple(AsmImmediate(field) for field in fields),
            ),
        ),
        effects=(Effect(EffectKind.CALL),),
        flags=(DescriptorFlag.SIDE_EFFECTING,),
        schedule_class=_SCHEDULE,
    )


_TRANSFER = ("binding", "binding_offset", "column", "row", "tile_offset", "length")
_DMA_ATTRIBUTES = (
    "acquire_lock",
    "release_lock",
    *_WORD_DIMENSIONS,
)

AIE2_ARRAY_DESCRIPTOR_SET = DescriptorSet(
    key=_KEY,
    inline_schedule_model_key=_KEY,
    target_key="amd.xdna.aie2",
    feature_key=f"{_KEY}.v1",
    c_header_path=Path("loom/src/loom/target/arch/amd/xdna/aie2/array_descriptors.h"),
    c_source_path=Path("loom/src/loom/target/arch/amd/xdna/aie2/array_descriptors.c"),
    header_guard="LOOM_TARGET_ARCH_AMD_XDNA_AIE2_ARRAY_DESCRIPTORS_H_",
    public_header="loom/target/arch/amd/xdna/aie2/array_descriptors.h",
    function_name="loom_aie2_array_descriptor_set",
    c_table_prefix="Aie2Array",
    c_enum_prefix="AIE2_ARRAY",
    generator_version=1,
    reg_classes=(),
    resources=(Resource(_CONTROL, capacity_per_cycle=1, kind=ResourceKind.CONTROL),),
    schedule_classes=(
        ScheduleClass(
            _SCHEDULE,
            latency_kind=LatencyKind.EXACT,
            latency_cycles=1,
            issue_uses=(IssueUse(_CONTROL, cycles=1, units=1),),
            model_quality=ModelQuality.EXACT,
        ),
    ),
    descriptors=(
        _operation("program.run", ("entry", "column", "row"), ("storage_bytes",)),
        _operation("group", ("count",)),
        _operation("lock.init", ("column", "row", "lock", "value")),
        _operation("dma.load", _TRANSFER, _DMA_ATTRIBUTES),
        _operation("dma.store", _TRANSFER, _DMA_ATTRIBUTES),
    ),
    requires_explicit_asm_surface=True,
)
