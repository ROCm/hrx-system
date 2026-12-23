# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Build-time selection of AIE itineraries by machine operand banks."""

from collections.abc import Mapping
from itertools import product

from loom.target.arch.amd.xdna.aie.machine import MachineForm, MachineTable
from loom.target.arch.amd.xdna.aie.schedule import (
    Itinerary,
    MemoryCycles,
    PipelineStage,
    PipelineStageKind,
    RegisterPartition,
    RegisterSchedule,
    factor_register_schedule,
)


def stages_from_record(
    record: str, resource_names: tuple[str, ...]
) -> tuple[PipelineStage, ...]:
    """Decodes an ordered group of stages, including zero-cycle delays."""
    if record == "-":
        return ()
    stages = []
    for stage in record.split(";"):
        resources, cycles, increment, kind = stage.split(":")
        stages.append(
            PipelineStage(
                tuple(resource_names[int(i)] for i in resources.split("+")),
                int(cycles),
                int(increment),
                PipelineStageKind(int(kind)),
            )
        )
    return tuple(stages)


def timing_from_records(
    operands: str,
    bypasses: str,
    memory: str,
    micro_ops: str,
    bypass_names: tuple[str, ...],
) -> tuple[tuple[int, ...], tuple[str, ...], MemoryCycles | None, int]:
    """Decodes operand cycles, forwarding and memory access timing."""
    return (
        () if operands == "-" else tuple(map(int, operands.split(","))),
        ()
        if bypasses == "-"
        else tuple(bypass_names[int(i)] for i in bypasses.split(",")),
        None if memory == "-" else MemoryCycles(tuple(map(int, memory.split(",")))),
        int(micro_ops),
    )


class RegisterBanks:
    """Partitions each native operand domain in itinerary selection order."""

    def __init__(
        self,
        machine: MachineTable,
        banks: Mapping[str, tuple[str, ...]],
        explicit_banks: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self._candidates = {cl.name: cl.candidates for cl in machine.register_classes}
        self._units = {r.name: r.atomic_units for r in machine.physical_registers}
        self._adapters = {a.name: a for a in machine.register_adapters}
        explicit = explicit_banks or {}
        unknown_registers = {
            name
            for candidates in explicit.values()
            for name in candidates
            if name not in self._units
        }
        if unknown_registers:
            raise ValueError(
                f"unknown explicit bank registers {sorted(unknown_registers)}"
            )
        self._groups = {}
        for operand_type, names in banks.items():
            adapter = self._adapters.get(operand_type)
            domain = self._candidates[
                adapter.register_class if adapter else operand_type
            ]
            groups = tuple(
                tuple(
                    sorted(
                        explicit[name] if name in explicit else self._candidates[name]
                    )
                )
                for name in names
            )
            members = {name for group in groups for name in group}
            if members != set(domain) or sum(map(len, groups)) != len(domain):
                raise ValueError(
                    f"{operand_type}: banks must partition the register domain"
                )
            self._groups[operand_type] = groups

    def _operand_groups(
        self, operand_type: str, storage: str | None, projection: str | None
    ) -> tuple[tuple[str, ...], ...]:
        """Returns eligible physical names at each original bank ordinal."""
        groups = self._groups[operand_type]
        if not storage and not projection:
            return groups
        banks = {name: i for i, group in enumerate(groups) for name in group}
        if projection:
            # A component write can encode a field of the enclosing Low
            # register. The field value selects the native bank.
            native = self._adapters[operand_type].effective_register_encodings
            by_value = {value: banks[name] for name, value in native}
            projected = self._adapters[projection].effective_register_encodings
            banks = {name: by_value[value] for name, value in projected}
        if storage:
            if storage in self._candidates:
                allowed = self._candidates[storage]
            elif storage in self._units:
                allowed = (storage,)
            else:
                raise ValueError(f"unknown storage domain {storage!r}")
        else:
            allowed = tuple(banks)
        if not banks.keys() >= set(allowed):
            # Indexed operands encode a whole bank. Their Low allocation
            # class can cover all the elements of just one eligible bank.
            units = {unit for name in allowed for unit in self._units[name]}
            allowed = tuple(
                name for name in banks if units.issuperset(self._units[name])
            )
            if not allowed:
                raise ValueError(f"{operand_type}: no complete register in {storage}")
        selected = [[] for _ in groups]
        for name in allowed:
            selected[banks[name]].append(name)
        return tuple(tuple(sorted(group)) for group in selected)

    def schedule(
        self,
        form: MachineForm,
        indices: tuple[int, ...],
        itineraries: tuple[Itinerary, ...],
        storage_overrides: tuple[tuple[str, str], ...],
        encoding_adapter_overrides: tuple[tuple[str, str], ...],
    ) -> RegisterSchedule:
        """Restricts a row-major bank product to one descriptor's operands."""
        if not indices:
            return factor_register_schedule((), itineraries)
        storage = dict(storage_overrides)
        projections = dict(encoding_adapter_overrides)
        operands = (*form.outputs, *form.inputs)
        stride = len(itineraries)
        partitions = []
        offsets = []
        for index in indices:
            operand = operands[index]
            groups = self._operand_groups(
                operand.type_name,
                storage.get(operand.name),
                projections.get(operand.name),
            )
            stride, remainder = divmod(stride, len(groups))
            if remainder:
                raise ValueError(f"{form.name}: incomplete itinerary bank product")
            offsets.append(tuple(i * stride for i, group in enumerate(groups) if group))
            partitions.append(
                RegisterPartition(index, tuple(group for group in groups if group))
            )
        if stride != 1:
            raise ValueError(f"{form.name}: wrong itinerary bank product size")
        return factor_register_schedule(
            tuple(partitions),
            tuple(itineraries[sum(row)] for row in product(*offsets)),
        )
