# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""AIE4 issue, operand forwarding and memory timing by register placement."""

from itertools import product

from loom.target.arch.amd.xdna.aie.itineraries import (
    RegisterBanks,
    stages_from_record,
    timing_from_records,
)
from loom.target.arch.amd.xdna.aie.schedule import (
    NO_ITINERARY,
    Itinerary,
    PipelineStage,
    PipelineStageKind,
    RegisterSchedule,
    ScheduleTable,
    validate_schedule_table,
)
from loom.target.arch.amd.xdna.aie4 import core_itinerary_data, core_pipeline_data
from loom.target.arch.amd.xdna.aie4.core_encoding_data import LLVM_AIE_SOURCE_COMMIT
from loom.target.arch.amd.xdna.aie4.core_machine_data import CORE_MACHINE_TABLE

_FORMS = {form.name: form for form in CORE_MACHINE_TABLE.forms}
_BANKS = {
    operand_type: tuple(classes.split(","))
    for operand_type, classes in (
        row.split("|") for row in core_itinerary_data.BANK_RECORDS.splitlines()
    )
}
_REGISTERS = RegisterBanks(CORE_MACHINE_TABLE, _BANKS)


def _accumulator_reads(stages: tuple[PipelineStage, ...]) -> tuple[PipelineStage, ...]:
    """Reserve the move port shared by half- and full-width accumulator reads."""
    # The native stage groups track DM reads per bank. On the move path a
    # full DM read also drives the CM read port. For example, VSRS from dma
    # and VMOV from cmbl in the same cycle mix bits from both operands.
    # MMAC reads its accumulator through the independent vector port.
    resources = {name for stage in stages for name in stage.resources}
    if resources.isdisjoint(("DM0_R", "DM1_R")) or "MMAC__ACC" in resources:
        return stages
    return (PipelineStage(("CM_RM",), 1, 0, PipelineStageKind.REQUIRED), *stages)


def _schedule_table() -> tuple[
    ScheduleTable, dict[str, tuple[tuple[int, ...], tuple[Itinerary, ...]]]
]:
    resources = tuple(core_pipeline_data.RESOURCE_RECORDS.splitlines())
    bypasses = tuple(core_pipeline_data.BYPASS_RECORDS.splitlines())
    stages = tuple(
        _accumulator_reads(stages_from_record(row, resources))
        for row in core_pipeline_data.STAGE_RECORDS.splitlines()
    )
    timings = tuple(
        timing_from_records(*row.split("|"), bypasses)
        for row in core_pipeline_data.TIMING_RECORDS.splitlines()
    )
    choices = {
        form.name: ((), (NO_ITINERARY,))
        for form in CORE_MACHINE_TABLE.forms
        if form.itinerary == NO_ITINERARY.name
    }
    payloads = {}
    itineraries = []
    for row in core_itinerary_data.PLAN_RECORDS.splitlines():
        names, ordinals, records = row.split("|")
        indices = () if ordinals == "-" else tuple(map(int, ordinals.split(",")))
        cells = records.split()
        for cell in cells:
            if cell not in payloads:
                timing, *groups = map(int, cell.split(","))
                pipeline = tuple(stage for group in groups for stage in stages[group])
                payloads[cell] = (pipeline, *timings[timing])
        for name in names.split():
            form = _FORMS[name]
            operands = (*form.outputs, *form.inputs)
            banks = product(*(_BANKS[operands[i].type_name] for i in indices))
            # An operand may be banked in one form and unconditional in
            # another. The source rules give the exact indices and choices.
            # Name each specialization by its form and selected banks.
            rows = tuple(
                Itinerary(
                    "_".join(("II", name, *selected)) if selected else form.itinerary,
                    *payloads[cell],
                )
                for selected, cell in zip(banks, cells, strict=True)
            )
            if name in choices:
                raise ValueError(f"{name}: duplicate itinerary choices")
            choices[name] = (indices, rows)
            itineraries.extend(rows)
    missing = _FORMS.keys() - choices.keys()
    if missing:
        raise ValueError(f"missing AIE4 itineraries for {sorted(missing)}")
    table = ScheduleTable(
        oracle_source_commit=LLVM_AIE_SOURCE_COMMIT,
        resources=resources,
        bypasses=bypasses,
        itineraries=tuple(sorted(itineraries, key=lambda row: row.name)),
    )
    validate_schedule_table(table)
    return table, choices


CORE_SCHEDULE_TABLE, _CHOICES = _schedule_table()


def register_schedule(
    form_name: str,
    storage_overrides: tuple[tuple[str, str], ...] = (),
    encoding_adapter_overrides: tuple[tuple[str, str], ...] = (),
) -> RegisterSchedule:
    """Returns exact choices for the eligible banks of a physical form."""
    indices, itineraries = _CHOICES[form_name]
    return _REGISTERS.schedule(
        _FORMS[form_name],
        indices,
        itineraries,
        storage_overrides,
        encoding_adapter_overrides,
    )
