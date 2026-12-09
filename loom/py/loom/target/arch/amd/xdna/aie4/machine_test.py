# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Allocation and dependency behavior of the AIE4 physical operands."""

from dataclasses import replace

import pytest

from loom.target.arch.amd.xdna.aie.machine import (
    aggregate_register_units,
    decode_immediate,
    encode_immediate,
    validate_machine_table,
)
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie4.core_machine_data import (
    CORE_MACHINE_TABLE,
    CORE_REGISTER_ENCODINGS,
)

_REGISTERS = {row.name: row for row in CORE_MACHINE_TABLE.physical_registers}
_CLASSES = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
_FORMS = {row.name: row for row in CORE_MACHINE_TABLE.forms}


def _cover(*names: str) -> set[int]:
    return {unit for name in names for unit in _REGISTERS[name].atomic_units}


def test_indexed_accumulators_decompose_in_element_order() -> None:
    for bank in ("a", "b"):
        whole = "dm" + bank
        for storage, prefix, slices in (
            ("DM", "dm", ("",)),
            ("CM", "cm", ("l", "h")),
            ("BM", "bm", ("ll", "lh", "hl", "hh")),
        ):
            direct = _CLASSES["e" + storage]
            indexed = _CLASSES["e" + storage + "Class"]
            planes = tuple(prefix + bank + part for part in slices)
            assert (
                aggregate_register_units(
                    _REGISTERS, _CLASSES["eDMClass"], indexed, whole
                )
                == planes
            )
            elements = aggregate_register_units(
                _REGISTERS, _CLASSES["eDMClass"], direct, whole
            )
            assert elements == tuple(
                f"{plane}{i}" for i in range(32) for plane in planes
            )
            assert _cover(*elements) == _cover(whole)
            for plane in planes:
                members = aggregate_register_units(_REGISTERS, indexed, direct, plane)
                assert members == tuple(f"{plane}{i}" for i in range(32))
                assert _cover(*members) == _cover(plane)
    assert _cover("dma").isdisjoint(_cover("dmb"))


@pytest.mark.parametrize("slot", ["VMOVX_swapx_mv_", "VMOV_alu_mv_mv_swapm_mv_"])
def test_panel_copies_clobber_the_active_planes(slot: str) -> None:
    for mode, planes in (
        ("z", ("z",)),
        ("i4_z", ("z", "zs", "zt")),
        ("f_z", ("z", "zs", "n")),
        ("mxf_z", ("z", "zs", "ze", "n")),
        ("mxi_z", ("z", "ze", "zg")),
        ("q_z", ("z", "zq")),
        ("qf_z", ("z", "zs", "zq", "n")),
        ("q", ("zq",)),
    ):
        copy = _FORMS[slot + mode]
        writes = _cover(*copy.implicit_defs)
        reads = _cover(*copy.implicit_uses)
        assert writes == _cover(*(plane + "b" for plane in planes))
        assert reads == _cover(*(plane + "a" for plane in planes))
        assert writes.isdisjoint(reads)
        # A later integer consumer must observe a replacement by a floating
        # or sparse data copy. Copying only sparsity leaves its data intact.
        multiply = _FORMS["MMAC_i_mmac_i_X_Z_mDM_imm"]
        assert bool(writes & _cover(*multiply.implicit_uses)) == (mode != "q")


def test_sparsity_rows_and_slices_cover_the_same_storage() -> None:
    rows = tuple(f"zqa_r{i}" for i in range(6))
    slices = tuple(f"zqa{i}" for i in range(32))
    for parts in (rows, slices):
        assert _cover(*parts) == _cover("zqa")
        assert sum(len(_cover(part)) for part in parts) == len(_cover("zqa"))
    for row in rows:
        assert all(_cover(row) & _cover(part) for part in slices)


def test_overlapping_load_destinations_cannot_be_allocation_colors() -> None:
    assert _cover("xe0") < _cover("ye0")
    classes = tuple(
        replace(row, is_allocatable=True) if row.name == "mLdaScl" else row
        for row in CORE_MACHINE_TABLE.register_classes
    )
    with pytest.raises(ValueError, match="overlap atomic unit"):
        validate_machine_table(
            replace(CORE_MACHINE_TABLE, register_classes=classes), CORE_ENCODING_TABLE
        )


def test_sparse_maps_preserve_membership_and_unmasked_values() -> None:
    maps = CORE_REGISTER_ENCODINGS
    for adapter in CORE_MACHINE_TABLE.register_adapters:
        expected = dict(adapter.effective_register_encodings)
        owner = maps.adapter_map_ids[adapter.name]
        for register_id, register in enumerate(CORE_MACHINE_TABLE.physical_registers):
            i = maps.bases[owner] + register_id
            present = i < len(maps.owners) and maps.owners[i] == owner
            assert present == (register.name in expected)
            if present:
                assert maps.values[i] == expected[register.name]


def test_immediate_domains_at_sign_and_scale_boundaries() -> None:
    for immediate in CORE_MACHINE_TABLE.immediates:
        width = 1 << immediate.semantic_width_bits
        low = -(width // 2) if immediate.is_signed else 0
        end = 0 if immediate.is_negative else low + width
        for value in (low, end - immediate.step):
            encoded = encode_immediate(immediate, value)
            assert decode_immediate(immediate, encoded) == value
        for invalid in (low - immediate.step, end):
            with pytest.raises(ValueError, match="outside"):
                encode_immediate(immediate, invalid)
        if immediate.step > 1:
            with pytest.raises(ValueError, match="multiple"):
                encode_immediate(immediate, low + 1)
