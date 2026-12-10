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
    implicit_register_operands,
    validate_machine_table,
)
from loom.target.arch.amd.xdna.aie4.core_encoding_data import CORE_ENCODING_TABLE
from loom.target.arch.amd.xdna.aie4.core_machine_data import (
    CORE_IMPLICIT_OPERANDS,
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
        copy = CORE_IMPLICIT_OPERANDS[slot + mode]
        writes = {op.register_name for op in copy if op.is_definition}
        reads = {op.register_name for op in copy if not op.is_definition}
        assert writes == {plane + "b" for plane in planes}
        assert reads == {plane + "a" for plane in planes}
        assert _cover(*writes).isdisjoint(_cover(*reads))
        # A later integer consumer must observe a replacement by a floating
        # or sparse data copy. Copying only sparsity leaves its data intact.
        multiply = CORE_IMPLICIT_OPERANDS["MMAC_i_mmac_i_X_Z_mDM_imm"]
        consumed = {op.register_name for op in multiply if not op.is_definition}
        assert bool(writes & consumed) == (mode != "q")


def test_implicit_dependencies_preserve_storage_and_operand_timing() -> None:
    # Each unit must have the same state identity wherever it appears.
    # Splitting a composite must not shift the timing of later operands.
    owners = {}
    for form in CORE_MACHINE_TABLE.forms:
        covered = {}
        for op in CORE_IMPLICIT_OPERANDS[form.name]:
            units = covered.setdefault((op.ordinal, op.is_definition), set())
            for unit in _REGISTERS[op.register_name].atomic_units:
                assert owners.setdefault(unit, op.register_name) == op.register_name
                assert unit not in units
                units.add(unit)
        ordinal = len(form.outputs) + len(form.inputs)
        for write, registers in (
            (True, form.implicit_defs),
            (False, form.implicit_uses),
        ):
            for name in registers:
                assert covered.pop((ordinal, write)) == _cover(name)
                ordinal += 1
        assert not covered


def test_partial_state_overlap_requires_a_name_for_each_component() -> None:
    # One addressed slice alone cannot represent the rest of a staging bank.
    copy = _FORMS["VMOVX_swapx_mv_z"]
    partial = replace(copy, implicit_uses=("za0",))
    with pytest.raises(ValueError, match="za: implicit register partially overlaps"):
        implicit_register_operands(replace(CORE_MACHINE_TABLE, forms=(copy, partial)))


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
                value = maps.adapter_value(adapter.name, register.name)
                assert value == expected[register.name]

    # An AGU can read r0 but cannot write it. A displaced lookup may land
    # in another adapter's cells or beyond the last populated cell.
    for name in ("r0", "za"):
        with pytest.raises(ValueError, match="cannot encode"):
            maps.adapter_value("OP_mAguDst", name)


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
