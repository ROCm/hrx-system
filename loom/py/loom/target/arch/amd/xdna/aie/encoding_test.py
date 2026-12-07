# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

from loom.target.arch.amd.xdna.aie import encoding


def test_wide_load_packet_obeys_target_capacity() -> None:
    # LLVM-AIE 1ebbbcbdbdb3 assembled the six-slot AIE4 load packet below.
    # nopa; vldb x0, [p0, #0]; nops; nopxm; nopv; nopv2
    # The load crosses bit 128 and the LDA slot lies entirely above it.
    slots = (
        # Slot, first packet bit, slot width, encoded operation.
        ("vec2", 2, 23, 0x1F),
        ("vec1", 25, 26, 0x85),
        ("lng", 54, 42, 0x600C),
        ("st", 96, 22, 0x1D2EB),
        ("ldb", 118, 19, 0x40027),
        ("lda", 137, 23, 0x1BD3F),
    )
    instructions = tuple(
        encoding.InstructionEncoding(slot, slot, width, (1 << width) - 1, value)
        for slot, _, width, value in slots
    )
    packet = encoding.BundleFormatEncoding(
        name="load",
        bit_count=160,
        fixed_mask=(0b111 << 51) | 0b11,
        fixed_value=0b10,
        fields=tuple(
            encoding.BundleFieldEncoding(slot, encoding.bit_range(offset, 0, width))
            for slot, offset, width, _ in slots
        ),
    )
    table = encoding.EncodingTable(instructions, (packet,))
    widths = {slot: width for slot, _, width, _ in slots}

    with pytest.raises(ValueError, match="160-bit bundle"):
        encoding.validate_encoding_table(table, widths, maximum_packet_bytes=16)
    encoding.validate_encoding_table(table, widths, maximum_packet_bytes=32)
    bundle = encoding.BundleInstance(
        packet.name, tuple(encoding.InstructionInstance(op.name) for op in instructions)
    )
    assert encoding.encode_bundle(table, bundle) == bytes.fromhex(
        "7e00000a0100000318000000ebd2c109007f7a03"
    )
