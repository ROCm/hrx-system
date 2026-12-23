# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Checks for the AIE2/Phoenix array-program descriptor vocabulary."""

from loom.target.arch.amd.xdna.aie2.array_descriptors import (
    AIE2_ARRAY_DESCRIPTOR_SET,
)
from loom.target.low_descriptors import ImmediateFlag


def test_array_descriptor_set_is_aie2_specific() -> None:
    descriptor_set = AIE2_ARRAY_DESCRIPTOR_SET
    assert descriptor_set.key == "amd.xdna.aie2.array"
    assert descriptor_set.requires_explicit_asm_surface
    names = {descriptor.key: descriptor for descriptor in descriptor_set.descriptors}
    assert sorted(names) == [
        "amd.xdna.aie2.array.dma.load",
        "amd.xdna.aie2.array.dma.store",
        "amd.xdna.aie2.array.group",
        "amd.xdna.aie2.array.lock.init",
        "amd.xdna.aie2.array.program.run",
    ]
    for forbidden in ("fifo", "bfp", "fp8", "block", "acc2048"):
        assert all(forbidden not in key for key in names)


def test_array_descriptor_fields_cover_npu1_contract() -> None:
    descriptors = {
        descriptor.key: descriptor
        for descriptor in AIE2_ARRAY_DESCRIPTOR_SET.descriptors
    }
    run = descriptors["amd.xdna.aie2.array.program.run"]
    immediates = {field.field_name: field for field in run.immediates}
    assert set(immediates) == {"entry", "column", "row", "storage_bytes"}
    assert ImmediateFlag.SYMBOLIC in immediates["entry"].flags
    assert immediates["storage_bytes"].default_value == 0

    lock = descriptors["amd.xdna.aie2.array.lock.init"]
    assert [field.field_name for field in lock.immediates] == [
        "column",
        "row",
        "lock",
        "value",
    ]

    for name in ("dma.load", "dma.store"):
        dma = descriptors[f"amd.xdna.aie2.array.{name}"]
        immediate_names = [field.field_name for field in dma.immediates]
        assert immediate_names == [
            "binding",
            "binding_offset",
            "column",
            "row",
            "tile_offset",
            "length",
            "acquire_lock",
            "release_lock",
            "word_d0_wrap",
            "word_d1_step",
            "word_d1_wrap",
            "word_d2_step",
            "word_d2_wrap",
            "word_d3_step",
        ]
