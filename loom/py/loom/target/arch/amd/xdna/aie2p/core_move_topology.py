# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Complete native allocation-move topology for the AIE2P core."""

from __future__ import annotations

from dataclasses import dataclass

from loom.target.arch.amd.xdna.aie.schedule import Itinerary
from loom.target.arch.amd.xdna.aie2p.core_itineraries import register_schedule
from loom.target.arch.amd.xdna.aie2p.core_machine_data import (
    CORE_MACHINE_TABLE,
    DIMENSION_FIELDS,
)

AGGREGATE_MOVE_COMPONENT_FORMS = {
    "scalar": "MOV_alu_mv_mv_mv_scl",
    "accumulator_1024": "VMOV_alu_mv_mv_cm",
    "fifo_512": "VMOV_alu_mv_mv_x",
}


@dataclass(frozen=True, slots=True)
class ScalarMoveTopology:
    """Factored exact schedules for the native scalar-move register domain."""

    # Destination registers sharing a write-port reservation.
    destination_categories: tuple[tuple[str, ...], ...]
    # Source registers sharing a read-port reservation, followed by CORE_ID.
    source_categories: tuple[tuple[str, ...], ...]
    # Exact schedules indexed first by destination, then by source category.
    itineraries: tuple[tuple[Itinerary, ...], ...]


@dataclass(frozen=True, slots=True)
class AggregateMoveRecipe:
    """Fixed native decomposition shared by compatible aggregate classes."""

    name: str
    machine_classes: tuple[str, ...]
    component_paths: tuple[tuple[str, ...], ...]
    component_kind: str
    non_value_paths: tuple[tuple[str, ...], ...] = ()


def _build_scalar_move_topology() -> ScalarMoveTopology:
    schedule = register_schedule(AGGREGATE_MOVE_COMPONENT_FORMS["scalar"])
    destination, source = schedule.partitions
    # The physical move builder attaches fixed register events and selects
    # only the resource fragments after allocation.
    for itinerary in schedule.itineraries:
        if (
            itinerary.operand_cycles != (1, 1)
            or itinerary.bypasses
            or itinerary.memory is not None
            or itinerary.micro_ops != 1
        ):
            raise ValueError(f"{itinerary.name}: scalar move requires uniform timing")
    if source.groups[-1] != ("CORE_ID",):
        raise ValueError("scalar move's generic source must be CORE_ID")
    width = len(source.groups)
    return ScalarMoveTopology(
        destination.groups,
        source.groups,
        tuple(
            schedule.itineraries[start : start + width]
            for start in range(0, len(schedule.itineraries), width)
        ),
    )


SCALAR_MOVE_TOPOLOGY = _build_scalar_move_topology()


def _validate_aggregate_move_recipes(
    recipes: tuple[AggregateMoveRecipe, ...],
) -> None:
    classes = {row.name: row for row in CORE_MACHINE_TABLE.register_classes}
    registers = {row.name: row for row in CORE_MACHINE_TABLE.physical_registers}
    adapters = {row.name: row for row in CORE_MACHINE_TABLE.register_adapters}
    forms = {row.name: row for row in CORE_MACHINE_TABLE.forms}
    classified_classes = set()
    for recipe in recipes:
        form = forms[AGGREGATE_MOVE_COMPONENT_FORMS[recipe.component_kind]]
        if len(form.outputs) != 1 or len(form.inputs) != 1:
            raise ValueError(f"{form.name}: component move must have two operands")
        destination_registers = {
            register
            for register, _ in adapters[
                form.outputs[0].type_name
            ].effective_register_encodings
        }
        source_registers = {
            register
            for register, _ in adapters[
                form.inputs[0].type_name
            ].effective_register_encodings
        }
        for class_name in recipe.machine_classes:
            if class_name in classified_classes:
                raise ValueError(f"{class_name}: duplicate aggregate move recipe")
            classified_classes.add(class_name)
            register_class = classes[class_name]
            for candidate in register_class.candidates:
                aggregate = registers[candidate]
                selected = []
                for path in (*recipe.component_paths, *recipe.non_value_paths):
                    component = aggregate
                    for step in path:
                        try:
                            index = component.subregister_indices.index(step)
                        except ValueError as exc:
                            raise ValueError(
                                f"{candidate}: move path has no {step} component"
                            ) from exc
                        component = registers[component.subregisters[index]]
                    selected.append(component)
                components = selected[: len(recipe.component_paths)]
                component_units = [
                    unit for component in selected for unit in component.atomic_units
                ]
                if len(component_units) != len(set(component_units)) or set(
                    component_units
                ) != set(aggregate.atomic_units):
                    raise ValueError(
                        f"{candidate}: move components do not partition native storage"
                    )
                for component in components:
                    if (
                        component.name not in destination_registers
                        or component.name not in source_registers
                    ):
                        raise ValueError(
                            f"{candidate}: {component.name} is not encodable by "
                            f"{form.name}"
                        )


AGGREGATE_MOVE_RECIPES = (
    AggregateMoveRecipe(
        name="scalar_pair",
        machine_classes=("eL", "eLPredicate", "mL8m"),
        component_paths=(("sub_l_even",), ("sub_l_odd",)),
        component_kind="scalar",
    ),
    AggregateMoveRecipe(
        name="dimension_2d",
        machine_classes=("eD",),
        component_paths=tuple(path for _, path, _ in DIMENSION_FIELDS["eD"]),
        component_kind="scalar",
    ),
    AggregateMoveRecipe(
        name="dimension_3d",
        machine_classes=("eDS",),
        component_paths=tuple(path for _, path, _ in DIMENSION_FIELDS["eDS"]),
        component_kind="scalar",
        # Native 3D addressing owns an upper wrap register that carries no
        # value state; the canonical field model deliberately omits it.
        non_value_paths=(("sub_hi_dim", "sub_mod"),),
    ),
    AggregateMoveRecipe(
        name="accumulator_2048",
        machine_classes=("eDM",),
        component_paths=(("sub_1024_acc_lo",), ("sub_1024_acc_hi",)),
        component_kind="accumulator_1024",
    ),
    AggregateMoveRecipe(
        name="fifo_1024",
        machine_classes=("eLdFifoReg", "mStFifo"),
        component_paths=(("sub_lo_fifo",), ("sub_hi_fifo",)),
        component_kind="fifo_512",
    ),
)

_validate_aggregate_move_recipes(AGGREGATE_MOVE_RECIPES)
