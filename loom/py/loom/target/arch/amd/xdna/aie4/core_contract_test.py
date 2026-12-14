# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from loom.dialect.vector import defs as vector
from loom.target.arch.amd.xdna.aie4.core_contract import AIE4_CORE_CONTRACT_FRAGMENT
from loom.target.contracts import EmitDescriptorOp, SourceMemoryProject


def test_packet_accesses_cover_the_row_widest_first() -> None:
    element_bytes = {
        "i8": 1,
        "f8E4M3": 1,
        "f8E5M2": 1,
        "i16": 2,
        "f16": 2,
        "bf16": 2,
        "i32": 4,
        "f32": 4,
        "i64": 8,
        "f64": 8,
    }
    widths = (16, 32, 64, 128)
    for operation in (vector.vector_load, vector.vector_store):
        order = {(ty, width): [] for ty in element_bytes for width in widths}
        for rule in AIE4_CORE_CONTRACT_FRAGMENT.cases:
            if rule.source_op is not operation:
                continue
            accesses = [
                emit
                for emit in rule.emit
                if isinstance(emit, EmitDescriptorOp) and emit.descriptor.effects
            ]
            memory = accesses[0].source_memory
            width = memory.vector_lane_count * memory.element_byte_count
            if width > max(widths):  # Accumulator transfers have their own views.
                continue
            part = memory.minimum_alignment
            assert len(accesses) * part == width
            for access in accesses:
                assert access.descriptor.effects[0].width_bits == part * 8
            payload = rule.guards[-1].type_pattern
            for ty in payload.elements:
                assert payload.lanes * element_bytes[ty] == width
                order[ty, width].append(part)
            if part == width:
                continue
            offsets = [access.immediates["imm"] for access in accesses]
            if isinstance(offsets[0], SourceMemoryProject):
                (immediate,) = rule.descriptor.immediates
                assert memory.static_byte_offset_minimum == immediate.signed_min
                assert (
                    memory.static_byte_offset_maximum + width - part
                    == immediate.unsigned_max
                )
                assert offsets == [
                    SourceMemoryProject.static_byte_offset(),
                    *(
                        SourceMemoryProject.static_byte_offset_plus(i)
                        for i in range(part, width, part)
                    ),
                ]
            else:
                assert offsets == list(range(0, width, part))
            assert all(
                access.operands["ptr"] == accesses[0].operands["ptr"]
                for access in accesses
            )

        for (_, width), parts in order.items():
            assert parts == sorted(parts, reverse=True)
            assert set(parts) == {size for size in widths if size <= width}
