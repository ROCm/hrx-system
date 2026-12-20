# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Projection of machine fields and native itineraries onto Low descriptors."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from itertools import product
from typing import Literal

from loom.target.arch.amd.xdna.aie.encoding import InstructionFieldEncoding
from loom.target.arch.amd.xdna.aie.machine import ImmediateEncoding
from loom.target.arch.amd.xdna.aie.schedule import (
    DependencyKind,
    Itinerary,
    MemoryCycles,
    dependency_separation,
    memory_separation,
    pipeline_uses,
)
from loom.target.low_descriptors import (
    Descriptor,
    DescriptorSet,
    EventSeparation,
    Immediate,
    ImmediateEncodingSlice,
    ImmediateFlag,
    ImmediateKind,
    IssueUse,
    IssueUseKind,
    ModelQuality,
)


def immediate_descriptor(
    form_name: str,
    field: InstructionFieldEncoding,
    immediate: ImmediateEncoding,
    encoding_id: int,
    *,
    source_symbolic: bool = False,
    read_only_data: bool = False,
) -> Immediate:
    """Expose the unscaled value and retain the placement of its encoded bits."""
    if immediate.allows_symbol_reference or source_symbolic:
        kind = ImmediateKind.ORDINAL
        flags = (ImmediateFlag.SYMBOLIC,) if source_symbolic else ()
    elif immediate.is_signed:
        kind = ImmediateKind.SIGNED
        flags = ()
    else:
        kind = ImmediateKind.UNSIGNED
        flags = ()
    if read_only_data:
        flags = (*flags, ImmediateFlag.READ_ONLY_DATA)
    fixed_zero_bits = immediate.step.bit_length() - 1
    if immediate.is_negative:
        minimum = -(1 << (immediate.encoded_width_bits + fixed_zero_bits))
        maximum = -immediate.step
    elif immediate.is_signed:
        semantic_bits = immediate.encoded_width_bits + fixed_zero_bits
        minimum = -(1 << (semantic_bits - 1))
        maximum = (1 << (semantic_bits - 1)) - immediate.step
    else:
        minimum = 0
        maximum = (
            1 << (immediate.encoded_width_bits + fixed_zero_bits)
        ) - immediate.step
    if len(field.mappings) != immediate.encoded_width_bits:
        raise ValueError(
            f"{form_name}.{field.name}: immediate width differs from the physical field"
        )
    slices = ()
    if len(field.ranges) > 1:
        slices = tuple(
            ImmediateEncodingSlice(part.placement, part.value_bit, part.bit_count)
            for part in field.ranges
        )
    return Immediate(
        field_name=field.name,
        kind=kind,
        flags=flags,
        bit_width=immediate.semantic_width_bits,
        value_step=immediate.step,
        encoding_field_id=0 if slices else field.placement,
        encoding_slices=slices,
        encoding_id=encoding_id,
        signed_min=minimum,
        unsigned_max=maximum,
    )


def pipeline_issue_uses(
    itinerary: Itinerary, resource_name: Callable[[str], str]
) -> tuple[IssueUse, ...]:
    """Projects fixed physical resources at their issue-relative cycles."""
    uses = []
    for stage in pipeline_uses(itinerary):
        if len(stage.resources) != 1:
            raise ValueError(f"{itinerary.name}: pipeline stage needs one fixed unit")
        uses.append(
            IssueUse(
                resource_name(stage.resources[0]),
                stage.cycles,
                1,
                stage=stage.start_cycle,
                kind=IssueUseKind[stage.kind.name],
            )
        )
    return tuple(uses)


def schedule_latency(itinerary: Itinerary, uses: tuple[IssueUse, ...]) -> int:
    """Covers all accesses and the full occupancy of each functional unit."""
    return max(
        1,
        itinerary.memory.last_cycle if itinerary.memory else 0,
        *itinerary.operand_cycles,
        *(use.stage + use.cycles for use in uses),
    )


def lock_issue_separation(itineraries: Iterable[Itinerary]) -> int:
    """Distance between requests on a core's lock port."""
    windows = set()
    for itinerary in itineraries:
        uses = tuple(
            use for use in pipeline_uses(itinerary) if "LCKREQ" in use.resources
        )
        if len(uses) != 1:
            raise ValueError(f"{itinerary.name} needs one LCKREQ use")
        windows.add((uses[0].start_cycle, uses[0].cycles))
    if len(windows) != 1:
        raise ValueError("expected a common lock request window")
    _, cycles = windows.pop()
    return cycles


@dataclass(frozen=True, slots=True)
class RegisterEvent:
    """A representative operand for accesses with the same cycle and bypass."""

    # A sticky update commutes with other sticky updates to the same register.
    access: Literal["read", "write", "sticky_update"]
    # Native timing of the instruction that uses the register.
    itinerary: Itinerary
    # Operand ordinal within the itinerary, including implicit operands.
    operand: int


# Reads can reorder with reads. Sticky updates must order against ordinary
# observations and replacements, but can reorder with other sticky updates.
_DEPENDENCIES = {
    ("write", "read"): DependencyKind.RAW,
    ("read", "write"): DependencyKind.WAR,
    ("write", "write"): DependencyKind.WAW,
    ("sticky_update", "read"): DependencyKind.RAW,
    ("read", "sticky_update"): DependencyKind.WAR,
    ("sticky_update", "write"): DependencyKind.WAW,
    ("write", "sticky_update"): DependencyKind.WAW,
}


def event_separations(
    events: Mapping[str, RegisterEvent | MemoryCycles],
) -> Iterator[EventSeparation]:
    """Projects signed distances for dependent accesses onto Low event pairs."""
    for (before, producer), (after, consumer) in product(events.items(), repeat=2):
        if isinstance(producer, MemoryCycles) and isinstance(consumer, MemoryCycles):
            distance = memory_separation(producer, consumer)
        elif isinstance(producer, RegisterEvent) and isinstance(
            consumer, RegisterEvent
        ):
            kind = _DEPENDENCIES.get((producer.access, consumer.access))
            if kind is None:
                continue
            distance = dependency_separation(
                producer.itinerary,
                producer.operand,
                consumer.itinerary,
                consumer.operand,
                kind,
            )
        else:
            continue
        yield EventSeparation(before, after, distance, ModelQuality.EXACT)


def validate_jump_predicates(spec: DescriptorSet, jumps: Iterable[Descriptor]) -> None:
    """A ready word test can never move ahead of a write to its predicate."""
    # The scalar banks name explicit atomic units, including restricted and
    # pair views. Linear banks have their own disjoint storage.
    registers = {r.name: r.atomic_units for r in spec.physical_registers}
    units = {
        bank.name: {u for r in bank.physical_registers for u in registers[r]}
        for bank in spec.reg_classes
    }
    writers = {
        (alt.reg_class, operand.write_event)
        for descriptor in spec.descriptors
        for operand in descriptor.operands
        if operand.write_event is not None
        for alt in operand.reg_alts
    }
    positive = {
        (s.producer_event, s.consumer_event)
        for s in spec.event_separations
        if s.minimum_issue_separation_cycles > 0
    }
    for jump in jumps:
        for operand in jump.operands:
            if operand.read_event is None or operand.write_event is not None:
                raise ValueError(f"{jump.key}: jump needs a read-only predicate")
            for alt in operand.reg_alts:
                predicate = units[alt.reg_class]
                if not predicate:
                    raise ValueError(f"{jump.key}: expected explicit word registers")
                for bank, write in writers:
                    if (write, operand.read_event) not in positive and (
                        predicate & units[bank]
                    ):
                        raise ValueError(f"{jump.key}: predicate must follow {write}")
