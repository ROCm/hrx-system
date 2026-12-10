# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

import pytest

from loom.target.arch.amd.xdna.aie.schedule import (
    DependencyKind,
    dependency_separation,
)
from loom.target.arch.amd.xdna.aie2p.core_itineraries import (
    register_schedule,
    static_itinerary,
)
from loom.target.arch.amd.xdna.aie2p.core_machine_data import CORE_MACHINE_TABLE
from loom.target.arch.amd.xdna.aie2p.core_schedule_data import CORE_SCHEDULE_TABLE


def test_every_physical_form_resolves_an_exact_operand_schedule() -> None:
    for form in CORE_MACHINE_TABLE.forms:
        operand_count = (
            len(form.outputs)
            + len(form.inputs)
            + len(form.implicit_defs)
            + len(form.implicit_uses)
        )
        for itinerary in register_schedule(form.name).itineraries:
            assert len(itinerary.operand_cycles) == operand_count, form.name


def test_unrestricted_scalar_move_requires_physical_placement() -> None:
    with pytest.raises(ValueError, match="allocated registers for dst, src"):
        static_itinerary("MOV_alu_mv_mv_mv_scl", (), ())


def test_split_vector_move_needs_both_halves_of_the_encoded_register() -> None:
    form = "VMOV_alu_mv_mv_x"
    adapters = (
        ("dst", "LOOM_mXm_OP_mMvBMXDst"),
        ("src", "LOOM_mXm_OP_mMvBMXSrc"),
    )
    whole = (("dst", "mXm"), ("src", "mXm"))
    split = (("dst", "VEC256"), ("src", "VEC256"))
    assert static_itinerary(form, split, adapters) == static_itinerary(
        form, whole, adapters
    )
    with pytest.raises(ValueError, match="no complete register in eWH"):
        register_schedule(form, (("dst", "eWH"),), adapters)


@pytest.mark.parametrize("form", ["VEXP2", "VTANH"])
def test_both_w_halves_forward_into_bf16_conversion(form: str) -> None:
    writer = static_itinerary(form, (), ())
    reader = static_itinerary("VCONV_fp32_bf16_mv_ups_wbf", (), ())
    # Forwarding lets the conversion consume the preceding result. It also
    # means an overwrite cannot issue ahead of a conversion of the old value.
    assert dependency_separation(writer, 0, reader, 1, DependencyKind.RAW) == 1
    assert dependency_separation(reader, 1, writer, 0, DependencyKind.WAR) == 0


def test_seed_dependency_rows_come_from_general_equations() -> None:
    itineraries = {
        itinerary.name: itinerary for itinerary in CORE_SCHEDULE_TABLE.itineraries
    }
    scalar_add = itineraries["II_ADD_alu_r_rr"]
    scalar_multiply = itineraries["II_MUL"]
    vector_add = itineraries["II_VADD_32"]
    vector_load = itineraries["II_VLDA_dmx_lda_x_idx_imm"]
    vector_store = itineraries["II_VST_dmx_sts_x_idx_imm"]

    assert dependency_separation(vector_load, 0, vector_add, 1, DependencyKind.RAW) == 7
    assert dependency_separation(vector_add, 0, vector_add, 1, DependencyKind.RAW) == 1
    assert (
        dependency_separation(vector_add, 0, vector_store, 0, DependencyKind.RAW) == 2
    )
    assert dependency_separation(vector_add, 1, vector_add, 0, DependencyKind.WAR) == 0
    assert dependency_separation(vector_add, 0, vector_add, 0, DependencyKind.WAW) == 1
    assert dependency_separation(scalar_add, 0, scalar_add, 1, DependencyKind.RAW) == 1
    assert (
        dependency_separation(scalar_multiply, 0, scalar_add, 1, DependencyKind.RAW)
        == 2
    )
