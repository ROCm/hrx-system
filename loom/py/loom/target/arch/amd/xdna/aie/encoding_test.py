# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest

from loom.target.arch.amd.xdna.aie import encoding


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
