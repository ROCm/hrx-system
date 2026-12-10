# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Build-time readers for typed AMD AIE machine operand records."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache

from loom.target.arch.amd.xdna.aie.machine import (
    ImmediateEncoding,
    MachineForm,
    MachineOperand,
    MachineOperandKind,
    MachineTie,
    RegisterAdapter,
    RegisterClass,
    RegisterLayout,
)


def _split_csv(value: str) -> tuple[str, ...]:
    return tuple(value.split(",")) if value else ()


def subregisters_from_record(record: str) -> tuple[tuple[str, str], ...]:
    """Reads named register parts in their architectural order."""
    return tuple(
        (name, index)
        for name, index in (pair.split(":") for pair in _split_csv(record))
    )


def register_classes_from_records(
    records: str,
    layouts: Sequence[tuple[int, int, int, int]],
    value_types: Sequence[tuple[str, ...]],
) -> tuple[RegisterClass, ...]:
    """Resolves candidate sets, shared layouts and allocation properties."""
    register_layouts = tuple(RegisterLayout(*row) for row in layouts)
    result = []
    for record in records.splitlines():
        name, layout_id, value_types_id, flags, candidates = record.split("|")
        flag_bits = int(flags)
        result.append(
            RegisterClass(
                name=name,
                layout=register_layouts[int(layout_id)],
                value_types=value_types[int(value_types_id)],
                candidates=_split_csv(candidates),
                is_allocatable=bool(flag_bits & 1),
                consider_in_pre_ra_scheduling=bool(flag_bits & 2),
                generate_pressure_set=bool(flag_bits & 4),
            )
        )
    return tuple(result)


def register_adapters_from_records(
    records: str, maps: Sequence[str]
) -> tuple[RegisterAdapter, ...]:
    """Joins operand types with source and optional architectural encodings."""
    encodings = tuple(
        tuple(
            (name, int(value))
            for name, value in (pair.split(":") for pair in row.split(","))
        )
        for row in maps
    )
    return tuple(
        RegisterAdapter(
            name=name,
            register_class=register_class,
            register_encodings=encodings[int(map_id)],
            architectural_encodings=(
                encodings[int(architectural_map_id)] if architectural_map_id else ()
            ),
        )
        for name, register_class, map_id, architectural_map_id in (
            record.split("|") for record in records.splitlines()
        )
    )


def immediates_from_records(records: str) -> tuple[ImmediateEncoding, ...]:
    """Reads the semantic width, scaling and sign of each native field."""
    result = []
    for record in records.splitlines():
        name, semantic_width, encoded_width, step, flags = record.split("|")
        flag_bits = int(flags)
        result.append(
            ImmediateEncoding(
                name=name,
                semantic_width_bits=int(semantic_width),
                encoded_width_bits=int(encoded_width),
                step=int(step),
                is_signed=bool(flag_bits & 1),
                is_negative=bool(flag_bits & 2),
                allows_symbol_reference=bool(flag_bits & 4),
            )
        )
    return tuple(result)


def machine_forms_from_records(
    records: str,
    classes: Sequence[RegisterClass],
    adapters: Sequence[RegisterAdapter],
    immediates: Sequence[ImmediateEncoding],
) -> tuple[MachineForm, ...]:
    """Resolves ordered operands, ties and implicit state for each slot form."""
    kinds = {
        **{row.name: MachineOperandKind.REGISTER_CLASS for row in classes},
        **{row.name: MachineOperandKind.REGISTER_ADAPTER for row in adapters},
        **{row.name: MachineOperandKind.IMMEDIATE for row in immediates},
    }
    if len(kinds) != len(classes) + len(adapters) + len(immediates):
        raise ValueError("ambiguous machine operand type names")

    @cache
    def operands(record: str) -> tuple[MachineOperand, ...]:
        result = []
        for operand in _split_csv(record):
            name, type_name = operand.split(":")
            if type_name not in kinds:
                raise ValueError(f"{name}: unknown operand type {type_name}")
            result.append(MachineOperand(name, type_name, kinds[type_name]))
        return tuple(result)

    result = []
    for record in records.splitlines():
        (
            name,
            itinerary,
            properties,
            control_flow_kind,
            outputs,
            inputs,
            implicit_defs,
            implicit_uses,
            ties,
            assembly,
        ) = record.split("|", 9)
        result.append(
            MachineForm(
                name=name,
                itinerary=itinerary or "II_" + name,
                property_bits=int(properties, 16),
                control_flow_kind=control_flow_kind or None,
                outputs=operands(outputs),
                inputs=operands(inputs),
                implicit_defs=_split_csv(implicit_defs),
                implicit_uses=_split_csv(implicit_uses),
                ties=tuple(MachineTie(*tie.split("=", 1)) for tie in _split_csv(ties)),
                assembly=json.loads(assembly),
            )
        )
    return tuple(result)
