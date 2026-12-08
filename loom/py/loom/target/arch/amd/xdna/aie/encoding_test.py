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
    packed = packet.fixed_value
    for field, (_, _, width, value) in zip(packet.fields, slots, strict=True):
        offset, shift = packet.slot_window(field)
        assert offset + 8 <= packet.bit_count // 8
        assert shift + width <= 64
        packed |= value << (offset * 8 + shift)
    assert packed.to_bytes(20, "little") == encoding.encode_bundle(table, bundle)


def test_slot_window_ends_at_byte_32() -> None:
    field = encoding.BundleFieldEncoding("tail", encoding.bit_range(214, 0, 42))
    packet = encoding.BundleFormatEncoding("wide", 256, (1 << 214) - 1, 0, (field,))
    assert packet.slot_window(field) == (24, 22)


def test_slot_window_requires_one_contiguous_word() -> None:
    field = encoding.BundleFieldEncoding(
        "split", encoding.bit_range(0, 0, 2) + encoding.bit_range(4, 2, 1)
    )
    packet = encoding.BundleFormatEncoding("split", 16, 0xFFEC, 0, (field,))
    with pytest.raises(ValueError, match="slot bits must be contiguous"):
        packet.slot_window(field)
    field = encoding.BundleFieldEncoding("full", encoding.bit_range(1, 0, 64))
    packet = encoding.BundleFormatEncoding(
        "unaligned", 80, 0xFFFE0000000000000001, 0, (field,)
    )
    with pytest.raises(ValueError, match="slot exceeds a 64-bit window"):
        packet.slot_window(field)
