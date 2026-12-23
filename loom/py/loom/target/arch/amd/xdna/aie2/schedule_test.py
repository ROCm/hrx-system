# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from itertools import product

import pytest

from loom.target.arch.amd.xdna.aie.schedule import (
    DependencyKind,
    Itinerary,
    PipelineStageKind,
    bypass_class,
    dependency_separation,
    memory_separation,
    pipeline_uses,
    validate_schedule_table,
)
from loom.target.arch.amd.xdna.aie2.core_itineraries import (
    register_schedule,
    static_itinerary,
)
from loom.target.arch.amd.xdna.aie2.core_machine_data import CORE_MACHINE_TABLE
from loom.target.arch.amd.xdna.aie2.core_schedule_data import (
    CORE_SCHEDULE_TABLE,
    LLVM_AIE_SCHEDULE_SOURCE_COMMIT,
)

_ITINERARIES = {row.name: row for row in CORE_SCHEDULE_TABLE.itineraries}


def _itinerary(
    form_name: str,
    storage_overrides: tuple[tuple[str, str], ...] = (),
) -> Itinerary:
    schedule = register_schedule(form_name, storage_overrides)
    assert len(schedule.itineraries) == 1, (form_name, storage_overrides)
    return schedule.itineraries[0]


def _resource_cycles(itinerary: Itinerary) -> set[tuple[str, int]]:
    return {
        (resource, cycle)
        for use in pipeline_uses(itinerary)
        for cycle in range(use.start_cycle, use.start_cycle + use.cycles)
        for resource in use.resources
    }


def test_aie2_schedule_table_is_structurally_complete() -> None:
    validate_schedule_table(CORE_SCHEDULE_TABLE)
    assert LLVM_AIE_SCHEDULE_SOURCE_COMMIT == (
        "a4c2bbf4fdaff89a184e392cc5132ce492a3235c"
    )
    assert CORE_SCHEDULE_TABLE.oracle_source_commit == LLVM_AIE_SCHEDULE_SOURCE_COMMIT
    assert len(CORE_SCHEDULE_TABLE.resources) == 26
    assert "EXEC_TRACE_UNIT" in CORE_SCHEDULE_TABLE.resources
    active_resources = {
        resource
        for itinerary in CORE_SCHEDULE_TABLE.itineraries
        for stage in itinerary.stages
        for resource in stage.resources
    }
    assert active_resources == set(CORE_SCHEDULE_TABLE.resources) - {"EXEC_TRACE_UNIT"}
    assert CORE_SCHEDULE_TABLE.bypasses == (
        "MOV_Bypass",
        "NoBypass",
        "VEC_Bypass",
    )
    assert len(CORE_SCHEDULE_TABLE.itineraries) == 276
    assert "II_VNEGADD" not in _ITINERARIES
    assert "II_VNEGADDf" not in _ITINERARIES
    for itinerary in CORE_SCHEDULE_TABLE.itineraries:
        assert itinerary.micro_ops == 1
        assert "bfp" not in itinerary.name.lower()
        assert "fifo" not in itinerary.name.lower()


def test_every_physical_form_resolves_an_operand_schedule() -> None:
    used = set()
    for form in CORE_MACHINE_TABLE.forms:
        operand_count = (
            len(form.outputs)
            + len(form.inputs)
            + len(form.implicit_defs)
            + len(form.implicit_uses)
        )
        choices = register_schedule(form.name).itineraries
        assert choices, form.name
        for itinerary in choices:
            used.add(itinerary.name)
            # AIE2Schedule.td writes trailing operand-cycle entries for some
            # classes; no instruction has fewer cycles than static operands.
            assert len(itinerary.operand_cycles) >= operand_count, form.name
    # Every table entry is selected by a physical form or an ItinRegClassPair
    # rule; the base II_VMOV_X row is the source fallback for no legal pair.
    assert used == set(_ITINERARIES) - {"II_VMOV_X"}


def test_representative_itinerary_stages_and_timings() -> None:
    absolute = _itinerary("ABS")
    assert absolute.operand_cycles == (1, 1, 1)
    assert absolute.bypasses == ()
    assert absolute.memory is None
    assert [
        (use.resources, use.start_cycle, use.cycles, use.kind)
        for use in pipeline_uses(absolute)
    ] == [(("R_WX_PORT",), 0, 1, PipelineStageKind.REQUIRED)]

    load = _itinerary("LDA_dms_lda_idx_imm", (("mLdaScl", "r6"),))
    assert load.name == "II_LDA_R"
    assert load.operand_cycles == (7, 1, 1)
    assert load.memory is not None
    assert load.memory.cycles == (5,)
    assert _resource_cycles(load) == {
        ("PART_WORD_STORE", 0),
        ("LOAD_UNIT_A", 1),
        ("R_WA_PORT", 6),
    }

    partword = _itinerary("ST_S8_ag_idx_imm")
    assert partword.name == "II_STHB"
    assert partword.operand_cycles == (7, 1, 1)
    assert partword.memory is not None
    assert partword.memory.cycles == (5, 11)
    assert _resource_cycles(partword) == {
        ("PART_WORD_STORE", cycle) for cycle in range(7)
    } | {
        ("LOAD_UNIT_A", 1),
        ("R_WA_PORT", 6),
        ("R_RV_PORT", 6),
        ("STORE_UNIT", 7),
    }

    done = _itinerary("DONE")
    assert done.operand_cycles == ()
    assert max(use.start_cycle + use.cycles for use in pipeline_uses(done)) == 6
    assert [
        (use.resources, use.start_cycle, use.cycles) for use in pipeline_uses(done)
    ] == [(("DONE_UNIT",), 3, 3)]

    lock = _itinerary("ACQ_mLockId_imm")
    assert lock.name == "II_ACQ"
    assert lock.operand_cycles == (1, 1)
    assert [
        (use.resources, use.start_cycle, use.cycles) for use in pipeline_uses(lock)
    ] == [(("SEMAPHORE",), 1, 4)]

    vector_add = _itinerary("VADD_8")
    assert vector_add.name == "II_VADD"
    assert vector_add.operand_cycles == (2, 1, 1)
    assert vector_add.bypasses == ("MOV_Bypass", "MOV_Bypass", "MOV_Bypass")
    assert _resource_cycles(vector_add) == {("W_WM_PORT", 1)}

    mac = _itinerary("VMAC_vmac_cm_core_dense")
    assert mac.name == "II_VMAC"
    assert mac.operand_cycles == (5, 3, 1, 1, 1)
    assert mac.bypasses == ("VEC_Bypass", "VEC_Bypass", "NoBypass", "NoBypass")
    assert _resource_cycles(mac) == {("R_RV_PORT", 0), ("CM_WA_PORT", 4)}

    ups = _itinerary("VLDA_UPS_S32_S16_ag_idx_imm")
    assert ups.name == "II_VLDA_UPS"
    assert ups.memory is not None
    assert ups.memory.cycles == (5,)
    assert _resource_cycles(ups) == {
        ("PART_WORD_STORE", 0),
        ("LOAD_UNIT_A", 1),
        ("UPS_UNIT", 6),
        ("CM_WM_PORT", 8),
    }

    srs_store = _itinerary("VST_SRS_D8_S32_ag_idx_imm")
    assert srs_store.name == "II_VST_SRS"
    assert srs_store.memory is not None
    assert srs_store.memory.cycles == (7,)
    assert _resource_cycles(srs_store) == {
        ("CM_RM_PORT", 0),
        ("UPPER_SRS", 0),
        ("PART_WORD_STORE", 2),
        ("STORE_UNIT", 3),
    }

    event = _itinerary("EVENT")
    # The pinned AIE2Schedule.td writes one trailing cycle beyond EVENT's
    # single static operand; preserve the source row exactly.
    assert event.operand_cycles == (1, 1)
    assert not pipeline_uses(event)


@pytest.mark.parametrize(
    ("destination", "expected"),
    [
        ("r0", "II_ADD_NC_RS"),
        ("s0", "II_ADD_NC_RS"),
        ("p0", "II_ADD_NC_P"),
        ("m0", "II_ADD_NC_M"),
        ("dc0", "II_ADD_NC_DC"),
        ("dj0", "II_ADD_NC_DJ"),
        ("dn0", "II_ADD_NC_DN"),
        ("SP", "II_ADD_NC"),
        ("crSat", "II_ADD_NC"),
    ],
)
def test_add_nc_selects_itinerary_from_destination_class(
    destination: str, expected: str
) -> None:
    assert _itinerary("ADD_NC", (("dst", destination),)).name == expected


@pytest.mark.parametrize(
    ("destination", "expected"),
    [
        ("r1", "II_MOVA_R"),
        ("p0", "II_MOVA_P"),
        ("m0", "II_MOVA_M"),
        ("dc0", "II_MOVA_DC"),
        ("dj0", "II_MOVA_DJ"),
        ("dn0", "II_MOVA_DN"),
        ("LC", "II_MOVA"),
    ],
)
def test_mova_selects_itinerary_from_destination_class(
    destination: str, expected: str
) -> None:
    assert _itinerary("MOVA_lda_cg", (("mLdaCg", destination),)).name == expected


@pytest.mark.parametrize(
    ("form_name", "destination_operand", "prefix"),
    [
        ("MOV_mv_cg", "dst", "II_MOV"),
        ("MOVXM_lng_cg", "mMvSclDstCg", "II_MOV"),
    ],
)
@pytest.mark.parametrize(
    ("destination", "suffix"),
    [
        ("r1", "RS"),
        ("s0", "RS"),
        ("p0", "P"),
        ("m0", "M"),
        ("dc0", "DC"),
        ("dj0", "DJ"),
        ("dn0", "DN"),
        ("SP", ""),
    ],
)
def test_move_immediate_selects_itinerary_from_destination_class(
    form_name: str,
    destination_operand: str,
    prefix: str,
    destination: str,
    suffix: str,
) -> None:
    itinerary = _itinerary(form_name, ((destination_operand, destination),))
    expected_name = f"{prefix}_{suffix}" if suffix else prefix
    assert itinerary.name == expected_name


@pytest.mark.parametrize(
    ("destination", "expected"),
    [
        ("r7", "II_MOV_SCL_RS"),
        ("s0", "II_MOV_SCL_RS"),
        ("p0", "II_MOV_SCL_P"),
        ("m0", "II_MOV_SCL_M"),
        ("dc0", "II_MOV_SCL_DC"),
        ("dj0", "II_MOV_SCL_DJ"),
        ("dn0", "II_MOV_SCL_DN"),
        ("SP", "II_MOV_SCL"),
    ],
)
def test_scalar_move_selects_itinerary_from_destination_class(
    destination: str, expected: str
) -> None:
    assert _itinerary("MOV_mv_scl", (("mMvSclDst", destination),)).name == expected


@pytest.mark.parametrize(
    ("form_name", "destination", "expected"),
    [
        ("LDA_dms_lda_idx_imm", "r0", "II_LDA_R"),
        ("LDA_dms_lda_idx_imm", "p0", "II_LDA_P"),
        ("LDA_dms_lda_idx_imm", "m0", "II_LDA_M"),
        ("LDA_dms_lda_idx_imm", "dc0", "II_LDA_DC"),
        ("LDA_dms_lda_idx_imm", "dj0", "II_LDA_DJ"),
        ("LDA_dms_lda_idx_imm", "dn0", "II_LDA_DN"),
        ("LDA_dms_lda_idx_imm", "lr", "II_LDA"),
        ("LDA_2D_dms_lda", "r0", "II_LDA_POST_2D_R"),
        ("LDA_2D_dms_lda", "dc0", "II_LDA_POST_2D_DC"),
        ("LDA_2D_dms_lda", "lr", "II_LDA_POST_2D"),
        ("LDA_3D_dms_lda", "r0", "II_LDA_POST_3D_R"),
        ("LDA_3D_dms_lda", "dn0", "II_LDA_POST_3D_DN"),
        ("LDA_3D_dms_lda", "lr", "II_LDA_POST_3D"),
    ],
)
def test_load_selects_itinerary_from_destination_class(
    form_name: str, destination: str, expected: str
) -> None:
    assert _itinerary(form_name, (("mLdaScl", destination),)).name == expected


@pytest.mark.parametrize(
    ("destination", "expected"),
    [
        ("r0", "II_VEXTRACT_RS"),
        ("p0", "II_VEXTRACT_P"),
        ("m0", "II_VEXTRACT_M"),
        ("dc0", "II_VEXTRACT_DC"),
        ("dj0", "II_VEXTRACT_DJ"),
        ("dn0", "II_VEXTRACT_DN"),
        ("SP", "II_VEXTRACT"),
    ],
)
def test_vextract_selects_itinerary_from_destination_class(
    destination: str, expected: str
) -> None:
    assert _itinerary("VEXTRACT_S16", (("dst", destination),)).name == expected


def test_vextract_64_uses_unconditional_base_itinerary() -> None:
    assert _itinerary("VEXTRACT_D64").name == "II_VEXTRACT"


def test_vmov_w_selects_pair_itinerary_and_preserves_missing_fallback() -> None:
    banks = {
        "mAMm": "amhh0",
        "eWH": "wh0",
        "eWL": "wl0",
        "mQQm": "q0",
    }
    suffixes = {"mAMm": "CM", "eWH": "WMH", "eWL": "WML", "mQQm": "Q"}
    pairs = {
        ("CM", "CM"): "II_VMOV_W_CM_CM",
        ("CM", "WMH"): "II_VMOV_W_CM_WMH",
        ("CM", "WML"): "II_VMOV_W_CM_WML",
        ("WMH", "CM"): "II_VMOV_W_WMH_CM",
        ("WML", "CM"): "II_VMOV_W_WML_CM",
        ("WMH", "WMH"): "II_VMOV_W_WMH_WMH",
        ("WML", "WML"): "II_VMOV_W_WML_WML",
        ("WMH", "WML"): "II_VMOV_W_WMH_WML",
        ("WML", "WMH"): "II_VMOV_W_WML_WMH",
        ("WML", "Q"): "II_VMOV_W_WML_Q",
        ("WMH", "Q"): "II_VMOV_W_WMH_Q",
        ("Q", "WML"): "II_VMOV_W_Q_WML",
        ("Q", "WMH"): "II_VMOV_W_Q_WMH",
    }
    for dst_bank, src_bank in product(banks, repeat=2):
        expected = pairs.get((suffixes[dst_bank], suffixes[src_bank]), "II_VMOV_W")
        itinerary = _itinerary(
            "VMOV_mv_w",
            (("dst", banks[dst_bank]), ("src", banks[src_bank])),
        )
        assert itinerary.name == expected, (dst_bank, src_bank)


def test_vmov_x_selects_all_four_pair_itineraries() -> None:
    banks = {"mBMm": "bmh0", "mXm": "x0"}
    suffixes = {"mBMm": "BM", "mXm": "XM"}
    for dst_bank, src_bank in product(banks, repeat=2):
        expected = f"II_VMOV_X_{suffixes[dst_bank]}_{suffixes[src_bank]}"
        itinerary = _itinerary(
            "VMOV_mv_x",
            (("dst", banks[dst_bank]), ("src", banks[src_bank])),
        )
        assert itinerary.name == expected


def test_vconv_selects_forwarding_itinerary_only_for_wl_source() -> None:
    wl = _itinerary("VCONV_FP32_BF16", (("src", "wl0"),))
    wh = _itinerary("VCONV_FP32_BF16", (("src", "wh0"),))
    assert wl.name == "II_VCONVfp32bf16_WL"
    assert wh.name == "II_VCONVfp32bf16"
    assert bypass_class(wl, 1) == "MOV_Bypass"
    assert bypass_class(wh, 1) is None
    with pytest.raises(ValueError, match="depends on allocated registers"):
        static_itinerary("VCONV_FP32_BF16", (), ())
    assert (
        static_itinerary("VCONV_FP32_BF16", (("src", "eWL"),), ()).name
        == "II_VCONVfp32bf16_WL"
    )
    assert (
        static_itinerary("VCONV_FP32_BF16", (("src", "eWH"),), ()).name
        == "II_VCONVfp32bf16"
    )


def test_add_nc_and_mova_ports_match_pinned_scheduling_test() -> None:
    # schedule/add_nc.mir: destination-specific write ports decide whether
    # MOVA and ADD_NC can share a bundle.
    for destination, suffix in (
        ("r1", "R"),
        ("p0", "P"),
        ("m0", "M"),
        ("dc0", "DC"),
        ("dj0", "DJ"),
        ("dn0", "DN"),
    ):
        mova = _itinerary("MOVA_lda_cg", (("mLdaCg", destination),))
        add_nc = _itinerary(
            "ADD_NC",
            (("dst", "r1" if suffix == "R" else destination),),
        )
        assert mova.name == f"II_MOVA_{suffix}"
        assert add_nc.name == f"II_ADD_NC_{'RS' if suffix == 'R' else suffix}"

    def conflicts(left: str, right: str) -> bool:
        return bool(
            _resource_cycles(_ITINERARIES[left]) & _resource_cycles(_ITINERARIES[right])
        )

    # ADD_NC to R/S uses only RS_WM_PORT; R destination writes R_WA_PORT.
    assert not conflicts("II_ADD_NC_RS", "II_MOVA_R")
    assert not conflicts("II_ADD_NC_P", "II_MOVA_R")
    assert not conflicts("II_ADD_NC_M", "II_MOVA_R")
    assert not conflicts("II_ADD_NC_DC", "II_MOVA_R")
    # Matching destination ports conflict; different ports still co-issue.
    for suffix in ("P", "M", "DC", "DJ", "DN"):
        assert conflicts(f"II_ADD_NC_{suffix}", f"II_MOVA_{suffix}")
    assert conflicts("II_ADD_NC_DC", "II_MOVA_DC")
    assert not conflicts("II_ADD_NC_M", "II_MOVA_DC")
    assert not conflicts("II_ADD_NC_P", "II_MOVA_DC")
    assert not conflicts("II_ADD_NC_DJ", "II_MOVA_DC")
    assert not conflicts("II_ADD_NC_DN", "II_MOVA_DC")
    assert not conflicts("II_ADD_NC_RS", "II_MOVA_DC")


def test_mov_bypass_spot_checks_from_pinned_scheduling_test() -> None:
    # schedule/mov_bypass.mir: WL sources forward through MOV_Bypass, WH
    # sources do not. VCONV follows the same W-half rule.
    producer = _itinerary("VBAND")
    wl_move = _itinerary("VMOV_mv_w", (("dst", "wh0"), ("src", "wl0")))
    wh_move = _itinerary("VMOV_mv_w", (("dst", "wl0"), ("src", "wh0")))
    wl_conv = _itinerary("VCONV_FP32_BF16", (("src", "wl0"),))
    wh_conv = _itinerary("VCONV_FP32_BF16", (("src", "wh0"),))
    assert producer.name == "II_VBLOG"
    assert dependency_separation(producer, 0, wl_move, 1, DependencyKind.RAW) == 1
    assert dependency_separation(producer, 0, wh_move, 1, DependencyKind.RAW) == 2
    assert dependency_separation(producer, 0, wl_conv, 1, DependencyKind.RAW) == 1
    assert dependency_separation(producer, 0, wh_conv, 1, DependencyKind.RAW) == 2
    # Reverse moves also forward only on the WL side.
    assert bypass_class(_ITINERARIES["II_VMOV_W_WML_Q"], 0) == "MOV_Bypass"
    assert bypass_class(_ITINERARIES["II_VMOV_W_WMH_Q"], 0) is None
    assert bypass_class(_ITINERARIES["II_VMOV_W_Q_WML"], 1) == "MOV_Bypass"
    assert bypass_class(_ITINERARIES["II_VMOV_W_Q_WMH"], 1) is None


def test_load_and_memory_dependency_spot_checks() -> None:
    load = _itinerary("LDA_dms_lda_idx_imm", (("mLdaScl", "r6"),))
    load_tm = _itinerary("LDA_TM")
    move = _itinerary("MOV_mv_scl", (("mMvSclDst", "r7"),))
    assert load.name == "II_LDA_R"
    assert load_tm.name == "II_LDA_TM"
    assert move.name == "II_MOV_SCL_RS"
    # schedule/load.mir and schedule/load.mir load_tm: six NOPs.
    assert dependency_separation(load, 0, move, 1, DependencyKind.RAW) == 7
    assert dependency_separation(load_tm, 0, move, 1, DependencyKind.RAW) == 7

    # schedule/divs.mir: load result feeds DIVS six NOPs later.
    divs = _itinerary("DIVS")
    assert divs.name == "II_DIVS"
    assert dependency_separation(load, 0, divs, 2, DependencyKind.RAW) == 7

    # schedule/partstore.mir: part-word store read-modify-write.
    partword = _itinerary("ST_S8_ag_idx_imm")
    scalar_move = _itinerary("MOVXM_lng_cg", (("mMvSclDstCg", "r0"),))
    assert partword.name == "II_STHB"
    assert scalar_move.name == "II_MOV_RS"
    assert memory_separation(partword.memory, load.memory) == 7
    assert dependency_separation(partword, 0, scalar_move, 0, DependencyKind.WAR) == 6

    # schedule/memory_dependencies_vst_srs.mir: SRS stores at E7 need two
    # NOPs before an E5 load, three cycles apart.
    srs_store = _itinerary("VST_SRS_D8_S32_ag_idx_imm")
    assert memory_separation(srs_store.memory, load.memory) == 3


def test_mul_and_movd_latency_spot_checks() -> None:
    # schedule/mul.mir: MUL result needs one NOP before scalar ADD.
    multiply = _itinerary("MUL_mul_r_rr")
    add = _itinerary("ADD")
    assert multiply.name == "II_MUL"
    assert add.name == "II_ADD"
    assert dependency_separation(multiply, 0, add, 1, DependencyKind.RAW) == 2

    # schedule/movd.mir: MOV_D1..MOV_D6 delay a scalar result by 1..6 cycles.
    store = _itinerary("ST_dms_sts_idx_imm")
    assert store.name == "II_ST"
    for delay in range(1, 7):
        move = _itinerary(f"MOV_D{delay}")
        assert move.name == f"II_MOVd{delay}"
        assert move.operand_cycles == (delay + 1, 1)
        assert dependency_separation(move, 0, store, 0, DependencyKind.RAW) == delay + 1
