# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Native register placement and issue dependencies on AIE4."""

from itertools import product

import pytest

from loom.target.arch.amd.xdna.aie.schedule import (
    DependencyKind,
    Itinerary,
    dependency_separation,
    pipeline_uses,
)
from loom.target.arch.amd.xdna.aie4.core_machine_data import (
    CORE_IMPLICIT_OPERANDS,
    CORE_MACHINE_TABLE,
)
from loom.target.arch.amd.xdna.aie4.core_schedule_data import register_schedule

_DIRECT = "MMAC_i_mmac_i_X_Z_mDM_imm"
_INDEXED = "MMAC_i_mmac_i_X_Z_idx_idx_mDM_idx_mI_idx_raw_E3"
_MOVE = "VMOV_alu_mv_mv_mv_1024_mv_1024_"


def test_all_machine_operands_have_timing_in_every_placement() -> None:
    for form in CORE_MACHINE_TABLE.forms:
        count = len(form.outputs) + len(form.inputs)
        count += len(form.implicit_defs) + len(form.implicit_uses)
        for row in register_schedule(form.name).itineraries:
            assert len(row.operand_cycles) == count, form.name


def test_shift_and_half_moves_conflict_across_accumulator_banks() -> None:
    def ports(itinerary: Itinerary, cycle: int) -> set[str]:
        return {
            resource
            for use in pipeline_uses(itinerary)
            if use.start_cycle <= cycle < use.start_cycle + use.cycles
            for resource in use.resources
        }

    shift = register_schedule("VSRS_2x_mv_y_srs_dm_mDM_imm_srsSign1")
    move = register_schedule(_MOVE + "y_cm_imm_mCM_imm")
    matrix = register_schedule(_DIRECT)
    for half in move.itineraries:
        reads = ports(half, 1)
        assert all(reads & ports(full, 1) for full in shift.itineraries)
        # The other bank can still feed a matrix product in this cycle.
        assert any(reads.isdisjoint(ports(dot, 4)) for dot in matrix.itineraries)


def test_accumulator_ports_follow_the_selected_banks() -> None:
    for dst, src in product(range(2), repeat=2):
        for form, suffix in ((_DIRECT, ""), (_INDEXED, "_acc")):
            # A class of 32 individual accumulators can also supply exactly
            # one whole bank when both indices are chosen at run time.
            schedule = register_schedule(
                form,
                (("acc_dst" + suffix, f"eDM{dst}"), ("acc_src" + suffix, f"eDM{src}")),
            )
            assert not schedule.partitions
            (itinerary,) = schedule.itineraries
            used = {
                (use.start_cycle, resource)
                for use in pipeline_uses(itinerary)
                for resource in use.resources
                if resource.startswith(("DM0_", "DM1_"))
            }
            assert used == {
                (3, f"DM{src}_RADDR"),
                (3, f"DM{dst}_WADDR"),
                (4, f"DM{src}_R"),
                (4, f"DM{dst}_W"),
            }


@pytest.mark.parametrize(
    ("suffix", "src"),
    [
        ("cm_fy_idx_mCM_idx_mI_idx_pm_E2", 3),
        ("cm_fy_idx_mCM_idx_mI_idx_raw_E2", 2),
        ("cm_fy_imm_mCM_imm", 1),
        ("f_fy", 1),
        ("y_fy", 1),
    ],
)
def test_vector_move_forwarding_depends_on_source_storage(
    suffix: str, src: int
) -> None:
    for storage, producer, separation in (
        ("eY", "y_fy", 1),
        ("eLdFifoHReg", "f_fy", 2),
    ):
        producer_rows = register_schedule(_MOVE + producer, (("dst", storage),))
        consumer_rows = register_schedule(_MOVE + suffix, (("src", storage),))
        for write, read in product(
            producer_rows.itineraries, consumer_rows.itineraries
        ):
            assert (
                dependency_separation(write, 0, read, src, DependencyKind.RAW)
                == separation
            )


def test_activation_can_issue_with_the_last_product_on_the_old_panel() -> None:
    copy = "VMOVX_swapx_mv_qf_z"
    (activate,) = register_schedule(copy).itineraries
    write = next(
        op.ordinal for op in CORE_IMPLICIT_OPERANDS[copy] if op.register_name == "zb"
    )
    for form in (_DIRECT, _INDEXED):
        read = next(
            op.ordinal
            for op in CORE_IMPLICIT_OPERANDS[form]
            if op.register_name == "zb"
        )
        for multiply in register_schedule(form).itineraries:
            # The product reads the old weights at cycle 2. The transfer
            # replaces them at cycle 7. The next read must follow that write.
            assert (
                dependency_separation(
                    multiply, read, activate, write, DependencyKind.WAR
                )
                == -5
            )
            assert (
                dependency_separation(
                    activate, write, multiply, read, DependencyKind.RAW
                )
                == 6
            )
