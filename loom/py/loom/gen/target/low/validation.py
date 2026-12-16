# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validation helpers for low descriptor generator inputs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise, permutations

from loom.target.low_descriptors import (
    LOW_DESCRIPTOR_ENCODING_ID_NONE,
    AsmForm,
    ConstraintKind,
    Descriptor,
    DescriptorAsmSurface,
    DescriptorFlag,
    DescriptorOpKind,
    DescriptorSet,
    EffectKind,
    EnumDomain,
    EnumValue,
    Hazard,
    Immediate,
    ImmediateFlag,
    ImmediateKind,
    IssueUseKind,
    Operand,
    OperandAddressMapKind,
    OperandFlag,
    OperandRole,
    OwnershipEffect,
    PhysicalRegister,
    PhysicalRegisterView,
    RegClass,
    RegClassFlag,
    RegisterPackingResource,
    RegisterPart,
    Resource,
    ScheduleClassFlag,
    StorageLeaseAttachment,
    StorageLeaseFlag,
)


def index_descriptor_fields(
    descriptor: Descriptor,
) -> tuple[dict[str, int], dict[str, int]]:
    operand_indices: dict[str, int] = {}
    for i, operand in enumerate(descriptor.operands):
        if operand.field_name in operand_indices:
            raise ValueError(f"descriptor '{descriptor.key}' operand field '{operand.field_name}' is duplicated and cannot be used by descriptor forms")
        operand_indices[operand.field_name] = i

    immediate_indices: dict[str, int] = {}
    for i, immediate in enumerate(descriptor.immediates):
        if immediate.field_name in immediate_indices:
            raise ValueError(f"descriptor '{descriptor.key}' immediate field '{immediate.field_name}' is duplicated and cannot be used by descriptor forms")
        immediate_indices[immediate.field_name] = i
    return operand_indices, immediate_indices


@dataclass(frozen=True, slots=True)
class _PhysicalDescriptorLimits:
    """Reserved representation and exact-solver admission envelope."""

    # Maximum number of independent physical storage namespaces.
    canonical_resource_count: int = 15
    # Maximum allocation-unit capacity of one storage namespace.
    maximum_resource_capacity: int = 2048
    # Maximum allocation-unit capacity summed across all namespaces.
    aggregate_resource_capacity: int = 2304
    # Maximum number of physical operand rows in one descriptor.
    maximum_physical_binding_count: int = 15
    # Maximum untied components admitted to one linear bank's order proof.
    maximum_linear_resource_component_count: int = 8
    # Maximum pairings of complete pre- and post-phase spatial orders.
    maximum_phase_order_pair_count: int = 1440
    # Maximum allocation-unit width of one physical operand.
    maximum_component_unit_count: int = 64
    # Maximum target-owned address-window selector identity.
    maximum_address_state_slot: int = 15


_PHYSICAL_DESCRIPTOR_LIMITS = _PhysicalDescriptorLimits()


@dataclass(frozen=True, slots=True)
class _PhysicalComponent:
    # Descriptor operand rows collapsed into this tied component.
    operand_indices: tuple[int, ...]
    # Canonical resources accepted by every row in this tied component.
    resource_keys: frozenset[str]
    # Allocation units occupied before the packet executes.
    pre_width: int
    # Allocation units occupied after the packet executes.
    post_width: int


@dataclass(frozen=True, slots=True)
class _PhysicalAddressWindow:
    # Allocation units in each independently addressable window.
    window_size: int
    # Largest base remainder that keeps the component inside one window.
    maximum_base_remainder: int


@dataclass(frozen=True, slots=True)
class _PhysicalBaseDomain:
    # Largest base that keeps the complete component inside the resource.
    maximum_base: int
    # Periodic address-window restrictions applied to candidate bases.
    address_windows: tuple[_PhysicalAddressWindow, ...]

    def first_at_or_above(self, lower_bound: int) -> int | None:
        """Returns the least admissible base at or above `lower_bound`."""

        candidate = lower_bound
        while candidate <= self.maximum_base:
            previous_candidate = candidate
            for window in self.address_windows:
                remainder = candidate % window.window_size
                if remainder > window.maximum_base_remainder:
                    candidate += window.window_size - remainder
            if candidate == previous_candidate:
                return candidate
        return None


def _physical_resource_key(register_class: RegClass) -> str:
    if RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in register_class.flags:
        return "explicit-physical-registers"
    if register_class.alias_set_id:
        return f"alias:{register_class.alias_set_id}"
    return f"class:{register_class.name}"


def _register_class_allocatable_count(register_class: RegClass) -> int:
    if RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in register_class.flags:
        return len(register_class.physical_registers)
    return register_class.allocatable_count


def _explicit_components_admit_placement(
    descriptor: Descriptor,
    component_rows: Sequence[Sequence[tuple[int, Operand, tuple[RegClass, ...]]]],
    physical_registers: dict[str, PhysicalRegister],
    physical_register_views: Sequence[PhysicalRegisterView],
    early_clobber_results: frozenset[int],
) -> bool:
    aggregate_domains: dict[tuple[str, int], set[tuple[str, ...]]] = {}
    for view in physical_register_views:
        aggregate_domains.setdefault((view.reg_class, len(view.units)), set()).add(view.units)
    component_domains: list[tuple[frozenset[int], ...]] = []
    component_phases: list[tuple[bool, bool]] = []
    for rows in component_rows:
        domain: set[tuple[str, ...]] | None = None
        reads_pre = False
        writes_post = False
        for operand_index, operand, physical_classes in rows:
            explicit_classes = tuple(register_class for register_class in physical_classes if RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in register_class.flags)
            if not explicit_classes:
                continue
            if len(explicit_classes) != len(physical_classes):
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' mixes linear and explicit physical register classes")
            if operand.address_map_kind is not OperandAddressMapKind.DIRECT:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' uses explicit physical registers with a non-direct address map")
            operand_domain: set[tuple[str, ...]] = set()
            for register_class in explicit_classes:
                candidates = register_class.physical_registers
                if operand.unit_count == 1:
                    operand_domain.update((name,) for name in candidates)
                elif RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES in register_class.flags:
                    alignment = 2 if RegClassFlag.EVEN_ALIGNED_TUPLES in register_class.flags else 1
                    operand_domain.update(candidates[base : base + operand.unit_count] for base in range(0, len(candidates) - operand.unit_count + 1, alignment))
                else:
                    operand_domain.update(aggregate_domains.get((register_class.name, operand.unit_count), ()))
            domain = operand_domain if domain is None else domain & operand_domain
            operand_reads_pre, operand_writes_post = _operand_phase_accesses(
                operand,
                is_early_clobber=operand_index in early_clobber_results,
            )
            reads_pre |= operand_reads_pre
            writes_post |= operand_writes_post or any(alternative.late_read_subgroup_size is not None for alternative in operand.reg_alts)
        if domain is None:
            continue
        if not domain:
            return False
        # Ties require the same ordered registers. Interference only depends on
        # their underlying atomic storage, including aliases in other classes.
        component_domains.append(tuple(frozenset(unit for name in candidate for unit in physical_registers[name].atomic_units) for candidate in sorted(domain)))
        component_phases.append((reads_pre, writes_post))

    assigned_units: list[frozenset[int]] = []
    assigned_phases: list[tuple[bool, bool]] = []

    def assign(component_index: int) -> bool:
        if component_index == len(component_domains):
            return True
        reads_pre, writes_post = component_phases[component_index]
        for atomic_units in component_domains[component_index]:
            if any(
                atomic_units & existing_units and ((reads_pre and existing_reads_pre) or (writes_post and existing_writes_post))
                for existing_units, (
                    existing_reads_pre,
                    existing_writes_post,
                ) in zip(assigned_units, assigned_phases, strict=True)
            ):
                continue
            assigned_units.append(atomic_units)
            assigned_phases.append((reads_pre, writes_post))
            if assign(component_index + 1):
                return True
            assigned_phases.pop()
            assigned_units.pop()
        return False

    return assign(0)


def _operand_physical_register_classes(
    operand: Operand,
    register_classes: dict[str, RegClass],
) -> tuple[RegClass, ...]:
    physical_register_classes = []
    for alternative in operand.reg_alts:
        if alternative.reg_class is None:
            continue
        register_class = register_classes[alternative.reg_class]
        if RegClassFlag.PHYSICAL in register_class.flags:
            physical_register_classes.append(register_class)
    return tuple(physical_register_classes)


def _operand_phase_accesses(
    operand: Operand,
    *,
    is_early_clobber: bool,
) -> tuple[bool, bool]:
    is_result = operand.role is OperandRole.RESULT
    is_implicit_state = operand.role is OperandRole.IMPLICIT
    has_state_read = OperandFlag.STATE_READ in operand.flags
    has_state_write = OperandFlag.STATE_WRITE in operand.flags
    if is_implicit_state and not has_state_read and not has_state_write:
        return False, False
    reads_pre = has_state_read or is_early_clobber
    if not is_result and not is_implicit_state:
        reads_pre = True
    writes_post = is_result or has_state_write
    return reads_pre, writes_post


def _descriptor_tied_operand_roots(descriptor: Descriptor) -> tuple[int, ...]:
    parent = list(range(len(descriptor.operands)))

    def find(operand_index: int) -> int:
        while parent[operand_index] != operand_index:
            parent[operand_index] = parent[parent[operand_index]]
            operand_index = parent[operand_index]
        return operand_index

    for constraint in descriptor.constraints:
        if constraint.kind is not ConstraintKind.TIED:
            continue
        assert constraint.rhs_operand_index is not None
        lhs_root = find(constraint.lhs_operand_index)
        rhs_root = find(constraint.rhs_operand_index)
        parent[rhs_root] = lhs_root
    return tuple(find(operand_index) for operand_index in range(len(parent)))


def _component_base_domain(
    descriptor: Descriptor,
    component: _PhysicalComponent,
    resource_capacity: int,
    early_clobber_results: frozenset[int],
) -> _PhysicalBaseDomain:
    component_width = max(component.pre_width, component.post_width)
    maximum_base = resource_capacity - component_width
    address_windows = []
    for operand_index in component.operand_indices:
        operand = descriptor.operands[operand_index]
        reads_pre, writes_post = _operand_phase_accesses(
            operand,
            is_early_clobber=operand_index in early_clobber_results,
        )
        if not reads_pre and not writes_post:
            continue
        if operand.address_map_kind is OperandAddressMapKind.LOW_SUBSET:
            maximum_base = min(
                maximum_base,
                operand.addressable_unit_count - operand.unit_count,
            )
        elif operand.address_map_kind is OperandAddressMapKind.TARGET_STATE:
            address_windows.append(
                _PhysicalAddressWindow(
                    window_size=operand.addressable_unit_count,
                    maximum_base_remainder=(operand.addressable_unit_count - operand.unit_count),
                )
            )
    return _PhysicalBaseDomain(
        maximum_base=maximum_base,
        address_windows=tuple(address_windows),
    )


def _solve_physical_component_order_pair(
    components: Sequence[_PhysicalComponent],
    base_domains: Sequence[_PhysicalBaseDomain],
    pre_order: tuple[int, ...],
    post_order: tuple[int, ...],
) -> bool:
    edge_widths: dict[tuple[int, int], int] = {}
    for phase, order in (("pre", pre_order), ("post", post_order)):
        for source_index, destination_index in pairwise(order):
            width = getattr(components[source_index], f"{phase}_width")
            edge = (source_index, destination_index)
            edge_widths[edge] = max(edge_widths.get(edge, 0), width)

    successors: list[list[tuple[int, int]]] = [[] for _ in components]
    predecessor_counts = [0] * len(components)
    for (source_index, destination_index), width in edge_widths.items():
        successors[source_index].append((destination_index, width))
        predecessor_counts[destination_index] += 1

    ready = [component_index for component_index, predecessor_count in enumerate(predecessor_counts) if predecessor_count == 0]
    lower_bounds = [0] * len(components)
    visited_count = 0
    while ready:
        component_index = ready.pop()
        visited_count += 1
        base = base_domains[component_index].first_at_or_above(lower_bounds[component_index])
        if base is None:
            return False
        for successor_index, width in successors[component_index]:
            lower_bounds[successor_index] = max(lower_bounds[successor_index], base + width)
            predecessor_counts[successor_index] -= 1
            if predecessor_counts[successor_index] == 0:
                ready.append(successor_index)
    return visited_count == len(components)


@cache
def _physical_components_admit_placement(
    components: tuple[_PhysicalComponent, ...],
    base_domains: tuple[_PhysicalBaseDomain, ...],
) -> bool:
    pre_components = tuple(index for index, component in enumerate(components) if component.pre_width)
    post_components = tuple(index for index, component in enumerate(components) if component.post_width)
    for pre_order in permutations(pre_components):
        for post_order in permutations(post_components):
            if _solve_physical_component_order_pair(
                components,
                base_domains,
                pre_order,
                post_order,
            ):
                return True
    return False


def _validate_physical_metric(
    descriptor_set_key: str,
    metric_name: str,
    value: int,
    limit: int,
    *,
    descriptor_key: str | None = None,
) -> None:
    if value <= limit:
        return
    description = f"descriptor set '{descriptor_set_key}'"
    if descriptor_key is not None:
        description += f" descriptor '{descriptor_key}'"
    raise ValueError(f"{description} physical {metric_name} {value} exceeds generation bound {limit}")


def _validate_same_register_ordinal_components(
    descriptor: Descriptor,
    register_classes: Mapping[str, RegClass],
    physical_registers: Mapping[str, PhysicalRegister],
) -> None:
    """Proves descriptor-local co-indexed physical-register tuples."""

    adjacency: dict[int, set[int]] = {}
    edges: set[tuple[int, int]] = set()
    for constraint in descriptor.constraints:
        if constraint.kind is not ConstraintKind.SAME_REGISTER_ORDINAL:
            continue
        assert constraint.rhs_operand_index is not None
        edge = tuple(sorted((constraint.lhs_operand_index, constraint.rhs_operand_index)))
        if edge in edges:
            raise ValueError(f"descriptor '{descriptor.key}' repeats same-register-ordinal constraint for operand rows {edge[0]} and {edge[1]}")
        edges.add(edge)
        adjacency.setdefault(edge[0], set()).add(edge[1])
        adjacency.setdefault(edge[1], set()).add(edge[0])

    remaining = set(adjacency)
    while remaining:
        root = min(remaining)
        stack = [root]
        component: set[int] = set()
        while stack:
            operand_index = stack.pop()
            if operand_index in component:
                continue
            component.add(operand_index)
            stack.extend(adjacency[operand_index] - component)
        remaining.difference_update(component)

        ordered_component = tuple(sorted(component))
        expected_edge_count = len(ordered_component) * (len(ordered_component) - 1) // 2
        component_edge_count = sum(1 for lhs_index, rhs_index in edges if lhs_index in component and rhs_index in component)
        if component_edge_count != expected_edge_count:
            operand_names = ", ".join(descriptor.operands[index].field_name for index in ordered_component)
            raise ValueError(f"descriptor '{descriptor.key}' same-register-ordinal component [{operand_names}] must constrain every operand pair")

        component_classes: list[RegClass] = []
        for operand_index in ordered_component:
            operand = descriptor.operands[operand_index]
            description = f"descriptor '{descriptor.key}' same-register-ordinal operand '{operand.field_name}'"
            if operand.unit_count != 1:
                raise ValueError(f"{description} must occupy exactly one allocation unit")
            if len(operand.reg_alts) != 1 or operand.reg_alts[0].reg_class is None:
                raise ValueError(f"{description} must name exactly one register class")
            register_class = register_classes[operand.reg_alts[0].reg_class]
            required_flags = {
                RegClassFlag.PHYSICAL,
                RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS,
            }
            missing_flags = required_flags.difference(register_class.flags)
            if missing_flags:
                names = ", ".join(sorted(flag.name.lower() for flag in missing_flags))
                raise ValueError(f"{description} register class '{register_class.name}' is missing required flag(s): {names}")
            component_classes.append(register_class)

        candidate_counts = {len(register_class.physical_registers) for register_class in component_classes}
        if len(candidate_counts) != 1:
            operand_names = ", ".join(descriptor.operands[index].field_name for index in ordered_component)
            raise ValueError(f"descriptor '{descriptor.key}' same-register-ordinal component [{operand_names}] register classes have different candidate counts")

        candidate_count = next(iter(candidate_counts))
        seen_tuple_storage: set[tuple[int, ...]] = set()
        aggregate_storage = {physical_register.atomic_units for physical_register in physical_registers.values()}
        for candidate_ordinal in range(candidate_count):
            tuple_atomic_units: list[int] = []
            occupied_atomic_units: set[int] = set()
            tuple_names: list[str] = []
            for register_class in component_classes:
                physical_register_name = register_class.physical_registers[candidate_ordinal]
                tuple_names.append(physical_register_name)
                physical_register = physical_registers[physical_register_name]
                overlap = occupied_atomic_units.intersection(physical_register.atomic_units)
                if overlap:
                    raise ValueError(f"descriptor '{descriptor.key}' same-register-ordinal candidate {candidate_ordinal} tuple [{', '.join(tuple_names)}] overlaps atomic storage unit {min(overlap)}")
                occupied_atomic_units.update(physical_register.atomic_units)
                tuple_atomic_units.extend(physical_register.atomic_units)
            tuple_storage = tuple(sorted(tuple_atomic_units))
            if tuple_storage not in aggregate_storage:
                raise ValueError(
                    f"descriptor '{descriptor.key}' same-register-ordinal candidate {candidate_ordinal} tuple [{', '.join(tuple_names)}] does not form a declared aggregate physical register"
                )
            if tuple_storage in seen_tuple_storage:
                raise ValueError(f"descriptor '{descriptor.key}' same-register-ordinal candidate {candidate_ordinal} repeats an earlier aggregate physical register")
            seen_tuple_storage.add(tuple_storage)


def validate_physical_descriptor_set(
    descriptor_set: DescriptorSet,
) -> None:
    """Proves bounded packet-local physical storage for a descriptor set.

    Register classes and descriptor operands and constraints must already have
    passed their general validators.
    """

    register_classes = {register_class.name: register_class for register_class in descriptor_set.reg_classes}
    physical_registers = {physical_register.name: physical_register for physical_register in descriptor_set.physical_registers}
    physical_register_classes = tuple(register_class for register_class in descriptor_set.reg_classes if RegClassFlag.PHYSICAL in register_class.flags)
    resources: dict[str, int] = {}
    for register_class in physical_register_classes:
        allocatable_count = _register_class_allocatable_count(register_class)
        if allocatable_count == 0:
            raise ValueError(f"descriptor set '{descriptor_set.key}' physical register class '{register_class.name}' has zero allocation capacity")
        resource_key = _physical_resource_key(register_class)
        if resource_key == "explicit-physical-registers":
            resources.setdefault(resource_key, len(physical_registers))
        else:
            resources.setdefault(resource_key, allocatable_count)

    limits = _PHYSICAL_DESCRIPTOR_LIMITS
    maximum_resource_capacity = max(resources.values(), default=0)
    aggregate_resource_capacity = sum(resources.values())
    _validate_physical_metric(
        descriptor_set.key,
        "canonical resource count",
        len(resources),
        limits.canonical_resource_count,
    )
    _validate_physical_metric(
        descriptor_set.key,
        "maximum resource capacity",
        maximum_resource_capacity,
        limits.maximum_resource_capacity,
    )
    _validate_physical_metric(
        descriptor_set.key,
        "aggregate resource capacity",
        aggregate_resource_capacity,
        limits.aggregate_resource_capacity,
    )

    maximum_address_state_slot = 0
    address_state_slot_windows: dict[int, int] = {}

    for descriptor in descriptor_set.descriptors:
        for operand in descriptor.operands:
            for alternative in operand.reg_alts:
                if alternative.reg_class is not None and alternative.reg_class not in register_classes:
                    raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' references unknown register class '{alternative.reg_class}'")
        _validate_same_register_ordinal_components(
            descriptor,
            register_classes,
            physical_registers,
        )
        early_clobber_results = frozenset(constraint.lhs_operand_index for constraint in descriptor.constraints if constraint.kind is ConstraintKind.EARLY_CLOBBER)
        tied_operand_roots = _descriptor_tied_operand_roots(descriptor)

        physical_rows: list[tuple[int, Operand, tuple[RegClass, ...]]] = []
        for operand_index, operand in enumerate(descriptor.operands):
            physical_classes = _operand_physical_register_classes(operand, register_classes)
            if not physical_classes:
                continue
            if operand.role is OperandRole.IMPLICIT and OperandFlag.STATE_READ not in operand.flags and OperandFlag.STATE_WRITE not in operand.flags:
                raise ValueError(f"descriptor set '{descriptor_set.key}' descriptor '{descriptor.key}' physical implicit operand '{operand.field_name}' has no state read or write phase")
            if operand.role is OperandRole.IMPLICIT and OperandFlag.STATE_WRITE in operand.flags:
                register_class = physical_classes[0]
                location_count = len(register_class.physical_registers) or register_class.allocatable_count
                if location_count != 1 or operand.unit_count != 1:
                    raise ValueError(f"descriptor '{descriptor.key}' implicit physical write '{operand.field_name}' must name one fixed register")
            _validate_physical_metric(
                descriptor_set.key,
                f"operand '{operand.field_name}' unit count",
                operand.unit_count,
                limits.maximum_component_unit_count,
                descriptor_key=descriptor.key,
            )
            if operand.address_state_slot != 0:
                maximum_address_state_slot = max(
                    maximum_address_state_slot,
                    operand.address_state_slot,
                )
            if operand.address_map_kind is OperandAddressMapKind.TARGET_STATE:
                previous_window = address_state_slot_windows.setdefault(
                    operand.address_state_slot,
                    operand.addressable_unit_count,
                )
                if previous_window != operand.addressable_unit_count:
                    raise ValueError(f"descriptor set '{descriptor_set.key}' address-state slot {operand.address_state_slot} has inconsistent window width")
            physical_rows.append((operand_index, operand, physical_classes))

        rows_by_component: dict[int, list[tuple[int, Operand, tuple[RegClass, ...]]]] = {}
        for operand_index, operand, physical_classes in physical_rows:
            rows_by_component.setdefault(tied_operand_roots[operand_index], []).append((operand_index, operand, physical_classes))

        address_state_slot_components: dict[int, int] = {}
        for component_root, component_rows in rows_by_component.items():
            for _, operand, _ in component_rows:
                if operand.address_state_slot == 0:
                    continue
                previous_root = address_state_slot_components.setdefault(operand.address_state_slot, component_root)
                if previous_root != component_root:
                    raise ValueError(
                        f"descriptor set '{descriptor_set.key}' descriptor '{descriptor.key}' assigns address-state slot {operand.address_state_slot} to multiple untied physical components"
                    )

        components: list[_PhysicalComponent] = []
        ordered_component_rows = list(rows_by_component.values())
        for component_rows in ordered_component_rows:
            legal_resource_keys: set[str] | None = None
            pre_width = 0
            post_width = 0
            late_widths: dict[str, int] = {}
            for operand_index, operand, physical_classes in component_rows:
                operand_resource_keys = {_physical_resource_key(register_class) for register_class in physical_classes}
                if legal_resource_keys is None:
                    legal_resource_keys = operand_resource_keys
                else:
                    legal_resource_keys.intersection_update(operand_resource_keys)
                reads_pre, writes_post = _operand_phase_accesses(
                    operand,
                    is_early_clobber=operand_index in early_clobber_results,
                )
                if reads_pre:
                    pre_width = max(pre_width, operand.unit_count)
                if writes_post:
                    post_width = max(post_width, operand.unit_count)
                physical_class_names = {register_class.name for register_class in physical_classes}
                for alternative in operand.reg_alts:
                    if alternative.late_read_subgroup_size is not None and alternative.reg_class in physical_class_names:
                        resource_key = _physical_resource_key(register_classes[alternative.reg_class])
                        late_widths[resource_key] = max(late_widths.get(resource_key, 0), operand.unit_count)
            if not legal_resource_keys:
                operand_names = ", ".join(operand.field_name for _, operand, _ in component_rows)
                raise ValueError(f"descriptor set '{descriptor_set.key}' descriptor '{descriptor.key}' tied physical component [{operand_names}] has no common storage resource")
            # Each bank sees only the timing of its selected alternatives. The
            # envelope covers every execution width supported by the descriptor.
            components.extend(
                _PhysicalComponent(
                    operand_indices=tuple(operand_index for operand_index, _, _ in component_rows),
                    resource_keys=frozenset((resource_key,)),
                    pre_width=pre_width,
                    post_width=max(post_width, late_widths.get(resource_key, 0)),
                )
                for resource_key in sorted(legal_resource_keys)
            )

        _validate_physical_metric(
            descriptor_set.key,
            "binding count",
            len(physical_rows),
            limits.maximum_physical_binding_count,
            descriptor_key=descriptor.key,
        )
        if any(
            RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in register_class.flags for _, _, physical_classes in physical_rows for register_class in physical_classes
        ) and not _explicit_components_admit_placement(
            descriptor,
            ordered_component_rows,
            physical_registers,
            descriptor_set.physical_register_views,
            early_clobber_results,
        ):
            raise ValueError(f"descriptor set '{descriptor_set.key}' descriptor '{descriptor.key}' explicit physical register components do not admit a legal pre/post placement")
        # Register-class alternatives are selected by the types in low IR, not
        # by this proof. Every independent component that accepts a resource can
        # therefore select it in the same packet and must fit simultaneously.
        for resource_key, resource_capacity in resources.items():
            resource_components = tuple(component for component in components if resource_key in component.resource_keys)
            if not resource_components:
                continue
            # Exact physical domains were proved against their atomic storage
            # above. They are not interchangeable positions in a linear bank.
            if resource_key == "explicit-physical-registers":
                continue
            _validate_physical_metric(
                descriptor_set.key,
                f"resource '{resource_key}' component count",
                len(resource_components),
                limits.maximum_linear_resource_component_count,
                descriptor_key=descriptor.key,
            )
            pre_component_count = sum(component.pre_width != 0 for component in resource_components)
            post_component_count = sum(component.post_width != 0 for component in resource_components)
            phase_order_pair_count = math.factorial(pre_component_count) * math.factorial(post_component_count)
            _validate_physical_metric(
                descriptor_set.key,
                f"resource '{resource_key}' phase-order pair count",
                phase_order_pair_count,
                limits.maximum_phase_order_pair_count,
                descriptor_key=descriptor.key,
            )
            base_domains = tuple(
                _component_base_domain(
                    descriptor,
                    component,
                    resource_capacity,
                    early_clobber_results,
                )
                for component in resource_components
            )
            if any(domain.first_at_or_above(0) is None for domain in base_domains) or not _physical_components_admit_placement(resource_components, base_domains):
                raise ValueError(
                    f"descriptor set '{descriptor_set.key}' descriptor '{descriptor.key}' physical resource '{resource_key}' does not admit a legal pre/post placement within {resource_capacity} units"
                )

    _validate_physical_metric(
        descriptor_set.key,
        "maximum address-state slot",
        maximum_address_state_slot,
        limits.maximum_address_state_slot,
    )


def validate_u16(value: int, description: str) -> None:
    if value < 0 or value > 0xFFFF:
        raise ValueError(f"{description} does not fit u16")


def validate_u8(value: int, description: str) -> None:
    if value < 0 or value > 0xFF:
        raise ValueError(f"{description} does not fit u8")


def validate_u32(value: int, description: str) -> None:
    if value < 0 or value > 0xFFFFFFFF:
        raise ValueError(f"{description} does not fit u32")


def validate_i32(value: int, description: str) -> None:
    if value < -(1 << 31) or value > (1 << 31) - 1:
        raise ValueError(f"{description} does not fit i32")


def validate_u16_table_count(count: int, description: str) -> None:
    if count > 0xFFFF:
        raise ValueError(f"{description} count does not fit a u16-indexed table")


def validate_u64(value: int, description: str) -> None:
    if value < 0 or value > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f"{description} does not fit u64")


def validate_i64(value: int, description: str) -> None:
    if value < -(1 << 63) or value > (1 << 63) - 1:
        raise ValueError(f"{description} does not fit i64")


def _validate_timing_event_name(name: str, description: str) -> None:
    if not name:
        raise ValueError(f"{description} must not be empty")
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789._-")
    if any(char not in allowed for char in name):
        raise ValueError(f"{description} {name!r} must contain only lowercase letters, digits, '.', '_', or '-'")


def validate_schedule_model(descriptor_set: DescriptorSet) -> tuple[frozenset[str], dict[str, int]]:
    """Validates capacity and retains disjoint classes and resource-demand bounds."""

    register_class_names = {reg_class.name for reg_class in descriptor_set.reg_classes}
    resources: dict[str, Resource] = {}
    contention_group_capacities: dict[int, int] = {}
    for resource in descriptor_set.resources:
        description = f"descriptor set '{descriptor_set.key}' resource '{resource.name}'"
        if resource.name in resources:
            raise ValueError(f"{description} is duplicated")
        _validate_timing_event_name(resource.name, f"{description} name")
        validate_u16(resource.capacity_per_cycle, f"{description} capacity")
        if resource.capacity_per_cycle == 0:
            raise ValueError(f"{description} has zero per-cycle capacity")
        validate_u16(
            resource.contention_group_id,
            f"{description} contention group ID",
        )
        if resource.contention_group_id != 0:
            group_capacity = contention_group_capacities.setdefault(resource.contention_group_id, resource.capacity_per_cycle)
            if group_capacity != resource.capacity_per_cycle:
                raise ValueError(f"{description} capacity {resource.capacity_per_cycle} does not match contention group {resource.contention_group_id} capacity {group_capacity}")
        resources[resource.name] = resource
    validate_u16_table_count(
        len(resources),
        f"descriptor set '{descriptor_set.key}' schedule resource",
    )

    timing_event_names: set[str] = set()
    for timing_event in descriptor_set.timing_events:
        description = f"descriptor set '{descriptor_set.key}' timing event '{timing_event.name}'"
        _validate_timing_event_name(timing_event.name, f"{description} name")
        if timing_event.name in timing_event_names:
            raise ValueError(f"{description} is duplicated")
        timing_event_names.add(timing_event.name)
    validate_u16_table_count(
        len(timing_event_names),
        f"descriptor set '{descriptor_set.key}' timing event",
    )

    separation_pairs: set[tuple[str, str]] = set()
    for separation in descriptor_set.event_separations:
        description = f"descriptor set '{descriptor_set.key}' event separation '{separation.producer_event}' -> '{separation.consumer_event}'"
        if separation.producer_event not in timing_event_names:
            raise ValueError(f"{description} references an unknown producer event")
        if separation.consumer_event not in timing_event_names:
            raise ValueError(f"{description} references an unknown consumer event")
        pair = (separation.producer_event, separation.consumer_event)
        if pair in separation_pairs:
            raise ValueError(f"{description} is duplicated")
        separation_pairs.add(pair)
        validate_i32(
            separation.minimum_issue_separation_cycles,
            f"{description} minimum issue separation",
        )

    schedule_class_names: set[str] = set()
    disjoint_schedule_classes: set[str] = set()
    minimum_issue_cycles_by_class: dict[str, int] = {}
    for schedule_class in descriptor_set.schedule_classes:
        description = f"descriptor set '{descriptor_set.key}' schedule class '{schedule_class.name}'"
        if ScheduleClassFlag.DISJOINT_ISSUE_USES in schedule_class.flags:
            raise ValueError(f"{description} authors the derived disjoint-issue-uses flag")
        if schedule_class.name in schedule_class_names:
            raise ValueError(f"{description} is duplicated")
        schedule_class_names.add(schedule_class.name)
        validate_u16(schedule_class.latency_cycles, f"{description} latency")
        validate_u16(
            schedule_class.schedule_distance_cycles,
            f"{description} schedule distance",
        )
        validate_i32(
            schedule_class.minimum_issue_separation_cycles,
            f"{description} minimum issue separation",
        )
        validate_u8(
            len(schedule_class.issue_uses),
            f"{description} issue-use count",
        )
        validate_u8(
            len(schedule_class.hazards),
            f"{description} hazard count",
        )
        validate_u8(
            len(schedule_class.pressure_deltas),
            f"{description} pressure-delta count",
        )

        required_units: dict[tuple[str, int], int] = {}
        reserved_units: dict[tuple[str, int], int] = {}
        required_unit_cycles: dict[str, int] = {}
        minimum_issue_cycles = 0
        disjoint_issue_uses = True
        for issue_use in schedule_class.issue_uses:
            if not isinstance(issue_use.kind, IssueUseKind):
                raise ValueError(f"{description} has invalid issue-use kind {issue_use.kind!r}")
            resource = resources.get(issue_use.resource)
            if resource is None:
                raise ValueError(f"{description} references unknown resource '{issue_use.resource}'")
            validate_u16(issue_use.cycles, f"{description} issue-use cycles")
            validate_u16(issue_use.units, f"{description} issue-use units")
            validate_u16(issue_use.stage, f"{description} issue-use stage")
            if issue_use.cycles == 0:
                raise ValueError(f"{description} has a zero-cycle issue use")
            if issue_use.units == 0:
                raise ValueError(f"{description} has a zero-unit issue use")
            if issue_use.units > resource.capacity_per_cycle:
                raise ValueError(f"{description} consumes {issue_use.units} units of resource '{resource.name}' with capacity {resource.capacity_per_cycle}")
            calendar_key = f"group:{resource.contention_group_id}" if resource.contention_group_id != 0 else f"resource:{resource.name}"
            # Reservations overlap even across instructions, so only required
            # demand contributes to this additive throughput bound. Aliases
            # consume one shared capacity rather than independent resources.
            if issue_use.kind == IssueUseKind.REQUIRED:
                unit_cycles = required_unit_cycles.get(calendar_key, 0) + issue_use.cycles * issue_use.units
                required_unit_cycles[calendar_key] = unit_cycles
                minimum_issue_cycles = max(minimum_issue_cycles, (unit_cycles + resource.capacity_per_cycle - 1) // resource.capacity_per_cycle)
            for cycle in range(issue_use.stage, issue_use.stage + issue_use.cycles):
                key = (calendar_key, cycle)
                if key in required_units or key in reserved_units:
                    disjoint_issue_uses = False
                if issue_use.kind == IssueUseKind.REQUIRED:
                    required_units[key] = required_units.get(key, 0) + issue_use.units
                else:
                    reserved_units[key] = max(reserved_units.get(key, 0), issue_use.units)
                units = required_units.get(key, 0) + reserved_units.get(key, 0)
                if units > resource.capacity_per_cycle:
                    raise ValueError(f"{description} consumes {units} units from {calendar_key} at relative cycle {cycle}, exceeding capacity {resource.capacity_per_cycle}")
        for hazard in schedule_class.hazards:
            if hazard_reference_count(hazard) != 1:
                raise ValueError(f"{description} hazard must reference exactly one resource, counter, or target id")
            if hazard.resource is not None and hazard.resource not in resources:
                raise ValueError(f"{description} hazard references unknown resource '{hazard.resource}'")
            if hazard.counter_id is not None:
                validate_u16(hazard.counter_id, f"{description} hazard counter id")
            if hazard.target_id is not None:
                validate_u16(hazard.target_id, f"{description} hazard target id")
            validate_u16(hazard.producer_stage, f"{description} hazard producer stage")
            validate_u16(hazard.consumer_stage, f"{description} hazard consumer stage")
            validate_u16(hazard.distance, f"{description} hazard distance")
        for pressure_delta in schedule_class.pressure_deltas:
            if pressure_delta.reg_class not in register_class_names:
                raise ValueError(f"{description} references unknown pressure register class '{pressure_delta.reg_class}'")
        if schedule_class.issue_uses and disjoint_issue_uses:
            disjoint_schedule_classes.add(schedule_class.name)
        validate_u16(minimum_issue_cycles, f"{description} minimum issue cycles")
        minimum_issue_cycles_by_class[schedule_class.name] = minimum_issue_cycles

    # Upcoming blocks can start at cycle zero. A producer in this block
    # can delay its terminator, but a terminator cannot delay itself.
    consumer_events = {effect.consumer_event for descriptor in descriptor_set.descriptors for effect in descriptor.effects}
    delaying_events = {row.producer_event for row in descriptor_set.event_separations if row.minimum_issue_separation_cycles > 0 and row.consumer_event in consumer_events}
    for descriptor in descriptor_set.descriptors:
        for operand in descriptor.operands:
            for access_name, timing_event_name in (
                ("read", operand.read_event),
                ("write", operand.write_event),
            ):
                if timing_event_name is not None and timing_event_name not in timing_event_names:
                    raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' {access_name} references unknown timing event '{timing_event_name}'")
        for effect_index, effect in enumerate(descriptor.effects):
            if descriptor.op_kind is DescriptorOpKind.COND_BR and effect.kind is EffectKind.CONTROL and effect.producer_event in delaying_events:
                raise ValueError(f"terminator '{descriptor.key}' cannot delay a successor with effect event '{effect.producer_event}'")
            for endpoint_name, timing_event_name in (
                ("producer", effect.producer_event),
                ("consumer", effect.consumer_event),
            ):
                if timing_event_name is not None and timing_event_name not in timing_event_names:
                    raise ValueError(f"descriptor '{descriptor.key}' effect {effect_index} {endpoint_name} references unknown timing event '{timing_event_name}'")

    return frozenset(disjoint_schedule_classes), minimum_issue_cycles_by_class


def _schedule_alternative_semantics(descriptor: Descriptor) -> Descriptor:
    """Projects a descriptor to facts that must survive physical selection."""

    return replace(
        descriptor,
        key="",
        mnemonic=None,
        schedule_class="",
        schedule_alternatives=(),
        operands=tuple(
            replace(
                operand,
                encoding_field_id=0,
                encoding_adapter_id=0,
            )
            for operand in descriptor.operands
        ),
        immediates=tuple(
            replace(
                immediate,
                encoding_field_id=0,
                encoding_slices=(),
                encoding_id=0,
            )
            for immediate in descriptor.immediates
        ),
        encoding_field_values=(),
        asm_forms=(),
        asm_surface=DescriptorAsmSurface.AUTHORABLE,
        asm_surface_reason="",
        encoding_format_id=0,
        encoding_id=0,
    )


def validate_schedule_alternatives(descriptor_set: DescriptorSet) -> None:
    """Proves schedule alternatives preserve every pre-scheduling contract."""

    descriptors = {descriptor.key: descriptor for descriptor in descriptor_set.descriptors}
    schedule_classes = {schedule_class.name: schedule_class for schedule_class in descriptor_set.schedule_classes}
    alternative_count = 0
    for source in descriptor_set.descriptors:
        if not source.schedule_alternatives:
            continue
        if len(source.schedule_alternatives) != len(set(source.schedule_alternatives)):
            raise ValueError(f"descriptor '{source.key}' schedule alternatives must be unique")
        if source.schedule_class is None:
            raise ValueError(f"descriptor '{source.key}' has no schedule class")
        source_schedule_class = schedule_classes.get(source.schedule_class)
        if source_schedule_class is None:
            raise ValueError(f"descriptor '{source.key}' references unknown schedule class '{source.schedule_class}'")
        source_schedule_semantics = replace(
            source_schedule_class,
            name="",
            issue_uses=(),
            hazards=(),
        )
        source_semantics = _schedule_alternative_semantics(source)
        for alternative_key in source.schedule_alternatives:
            alternative_count += 1
            if alternative_key == source.key:
                raise ValueError(f"descriptor '{source.key}' names itself as a schedule alternative")
            alternative = descriptors.get(alternative_key)
            if alternative is None:
                raise ValueError(f"descriptor '{source.key}' references unknown schedule alternative '{alternative_key}'")
            if _schedule_alternative_semantics(alternative) != source_semantics:
                raise ValueError(f"descriptor '{source.key}' schedule alternative '{alternative_key}' changes semantic, allocation, or timing facts")
            if alternative.schedule_class is None:
                raise ValueError(f"descriptor '{alternative.key}' has no schedule class")
            alternative_schedule_class = schedule_classes.get(alternative.schedule_class)
            if alternative_schedule_class is None:
                raise ValueError(f"descriptor '{alternative.key}' references unknown schedule class '{alternative.schedule_class}'")
            alternative_schedule_semantics = replace(
                alternative_schedule_class,
                name="",
                issue_uses=(),
                hazards=(),
            )
            if alternative_schedule_semantics != source_schedule_semantics:
                raise ValueError(f"descriptor '{source.key}' schedule alternative '{alternative_key}' changes latency, pressure, or instruction-class facts")
    validate_u32(
        alternative_count,
        f"descriptor set '{descriptor_set.key}' schedule alternative count",
    )


def validate_register_classes(
    descriptor_set_key: str,
    register_classes: Sequence[RegClass],
    physical_registers: Sequence[PhysicalRegister] = (),
    physical_register_views: Sequence[PhysicalRegisterView] = (),
    *,
    alias_set_count: int | None = None,
) -> None:
    """Validates register classes and their shared storage namespaces."""
    physical_registers_by_name: dict[str, PhysicalRegister] = {}
    for physical_register in physical_registers:
        description = f"descriptor set '{descriptor_set_key}' physical register '{physical_register.name}'"
        if physical_register.name in physical_registers_by_name:
            raise ValueError(f"{description} is duplicated")
        if not physical_register.atomic_units:
            raise ValueError(f"{description} has no atomic storage units")
        validate_u16(len(physical_register.atomic_units), f"{description} atomic storage unit count")
        if physical_register.atomic_units != tuple(sorted(set(physical_register.atomic_units))):
            raise ValueError(f"{description} atomic storage units must be sorted and unique")
        for atomic_unit in physical_register.atomic_units:
            validate_u16(atomic_unit, f"{description} atomic storage unit")
        physical_registers_by_name[physical_register.name] = physical_register

    alias_sets: dict[int, list[RegClass]] = {}
    register_classes_by_name: dict[str, RegClass] = {}
    for register_class in register_classes:
        description = f"descriptor set '{descriptor_set_key}' register class '{register_class.name}'"
        if register_class.alloc_unit_bits <= 0:
            raise ValueError(f"{description} allocation unit width must be positive")
        validate_u16(
            register_class.alloc_unit_bits,
            f"{description} allocation unit width",
        )
        validate_u16(
            register_class.target_bank_id,
            f"{description} target bank ID",
        )
        validate_u16(
            register_class.allocatable_count,
            f"{description} allocatable count",
        )
        validate_u16(
            register_class.fixed_location_base,
            f"{description} fixed-location base",
        )
        validate_u16(
            register_class.fixed_location_count,
            f"{description} fixed-location count",
        )
        validate_u16(
            register_class.alias_set_id,
            f"{description} alias-set ID",
        )
        uses_explicit_physical_registers = RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in register_class.flags
        if RegClassFlag.EXCHANGE in register_class.flags and RegClassFlag.PHYSICAL not in register_class.flags:
            raise ValueError(f"{description} supports physical exchange without the physical flag")
        if RegClassFlag.COMPOSED_EXCHANGE in register_class.flags:
            if (
                RegClassFlag.PHYSICAL not in register_class.flags
                or uses_explicit_physical_registers
                or RegClassFlag.REFERENCE in register_class.flags
                or RegClassFlag.EXCHANGE in register_class.flags
                or not register_class.allocatable_count
                or register_class.alias_set_id
            ):
                raise ValueError(f"{description} composed exchange requires bounded disjoint linear physical units without native exchange")
        elif register_class.exchange_condition is not None:
            raise ValueError(f"{description} names an exchange condition without composed exchange")
        uses_contiguous_physical_register_candidates = RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES in register_class.flags
        if uses_contiguous_physical_register_candidates and not uses_explicit_physical_registers:
            raise ValueError(f"{description} uses contiguous physical register candidates without explicit physical registers")
        if uses_explicit_physical_registers:
            if RegClassFlag.PHYSICAL not in register_class.flags:
                raise ValueError(f"{description} uses explicit physical registers without the physical flag")
            if register_class.allocatable_count != 0:
                raise ValueError(f"{description} repeats an allocatable count for its explicit physical register list")
            if not register_class.physical_registers:
                raise ValueError(f"{description} has an empty explicit physical register list")
            if register_class.physical_registers != tuple(dict.fromkeys(register_class.physical_registers)):
                raise ValueError(f"{description} explicit physical registers must be unique")
            unknown_physical_registers = tuple(name for name in register_class.physical_registers if name not in physical_registers_by_name)
            if unknown_physical_registers:
                raise ValueError(f"{description} references unknown physical registers: " + ", ".join(unknown_physical_registers))
            candidate_atomic_unit_counts = {len(physical_registers_by_name[name].atomic_units) for name in register_class.physical_registers}
            if len(candidate_atomic_unit_counts) != 1:
                raise ValueError(f"{description} explicit physical register candidates must occupy the same number of atomic storage units")
            occupied_atomic_units: dict[int, str] = {}
            for physical_register_name in register_class.physical_registers:
                physical_register = physical_registers_by_name[physical_register_name]
                for atomic_unit in physical_register.atomic_units:
                    overlapping_register = occupied_atomic_units.get(atomic_unit)
                    if overlapping_register is not None:
                        raise ValueError(f"{description} candidates '{overlapping_register}' and '{physical_register_name}' overlap atomic storage unit {atomic_unit}")
                    occupied_atomic_units[atomic_unit] = physical_register_name
            if register_class.fixed_location_base != 0 or register_class.fixed_location_count != 0:
                raise ValueError(f"{description} mixes explicit physical registers with a linear fixed-location window")
            if register_class.alias_set_id != 0:
                raise ValueError(f"{description} mixes explicit physical registers with a linear alias set")
        elif register_class.physical_registers:
            raise ValueError(f"{description} lists physical registers without the explicit physical register flag")
        if RegClassFlag.PHYSICAL in register_class.flags and RegClassFlag.VIRTUAL_ONLY in register_class.flags:
            raise ValueError(f"{description} cannot be both physical and virtual-only")
        if register_class.allocatable_count != 0 and RegClassFlag.VIRTUAL_ONLY in register_class.flags:
            raise ValueError(f"{description} has a physical allocation capacity but is virtual-only")
        if (register_class.fixed_location_base != 0 or register_class.fixed_location_count != 0) and RegClassFlag.VIRTUAL_ONLY in register_class.flags:
            raise ValueError(f"{description} has fixed physical locations but is virtual-only")
        if register_class.fixed_location_count == 0 and register_class.fixed_location_base != 0:
            raise ValueError(f"{description} has a fixed-location base without a count")
        fixed_location_end = register_class.fixed_location_base + register_class.fixed_location_count
        if fixed_location_end > 0x10000:
            raise ValueError(f"{description} fixed-location range exceeds the u16 location namespace")
        if register_class.fixed_location_count != 0 and register_class.fixed_location_base < register_class.allocatable_count:
            raise ValueError(f"{description} fixed-location range overlaps its allocatable locations")
        if register_class.alias_set_id != 0:
            alias_sets.setdefault(register_class.alias_set_id, []).append(register_class)
        register_classes_by_name[register_class.name] = register_class

    for register_class in register_classes_by_name.values():
        if register_class.exchange_condition is None:
            continue
        condition = register_classes_by_name.get(register_class.exchange_condition)
        if (
            condition is None
            or condition is register_class
            or RegClassFlag.PHYSICAL not in condition.flags
            or RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS in condition.flags
            or RegClassFlag.REFERENCE in condition.flags
            or condition.allocatable_count != 1
            or condition.alias_set_id
            or condition.fixed_location_count
        ):
            raise ValueError(f"register class '{register_class.name}' exchange condition must name a distinct singleton physical class")

    seen_view_keys: set[tuple[str, str]] = set()
    for view in physical_register_views:
        description = f"descriptor set '{descriptor_set_key}' physical register view '{view.physical_register}' as '{view.reg_class}'"
        view_key = (view.physical_register, view.reg_class)
        if view_key in seen_view_keys:
            raise ValueError(f"{description} is duplicated")
        seen_view_keys.add(view_key)
        physical_register = physical_registers_by_name.get(view.physical_register)
        if physical_register is None:
            raise ValueError(f"{description} references unknown aggregate physical register")
        register_class = register_classes_by_name.get(view.reg_class)
        if register_class is None:
            raise ValueError(f"{description} references unknown register class")
        if RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS not in register_class.flags:
            raise ValueError(f"{description} references a register class without explicit physical registers")
        if RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES in register_class.flags:
            raise ValueError(f"{description} references a register class whose multi-unit locations are contiguous candidate ranges")
        if len(view.units) < 2:
            raise ValueError(f"{description} must contain at least two units")
        validate_u16(len(view.units), f"{description} unit count")
        if view.units != tuple(dict.fromkeys(view.units)):
            raise ValueError(f"{description} units must be unique")
        unknown_units = tuple(unit for unit in view.units if unit not in physical_registers_by_name)
        if unknown_units:
            raise ValueError(f"{description} references unknown physical registers: " + ", ".join(unknown_units))
        non_candidates = tuple(unit for unit in view.units if unit not in register_class.physical_registers)
        if non_candidates:
            raise ValueError(f"{description} units are not candidates of the register class: " + ", ".join(non_candidates))
        view_atomic_units = tuple(sorted(atomic_unit for unit in view.units for atomic_unit in physical_registers_by_name[unit].atomic_units))
        if view_atomic_units != physical_register.atomic_units:
            raise ValueError(f"{description} units do not exactly cover aggregate atomic storage")

    alias_set_ids = sorted(alias_sets)
    expected_alias_set_ids = list(range(1, len(alias_set_ids) + 1))
    if alias_set_count is None and alias_set_ids != expected_alias_set_ids:
        raise ValueError(f"descriptor set '{descriptor_set_key}' alias-set IDs must be dense from 1; found {alias_set_ids}")
    if alias_set_count is not None and any(alias_set_id > alias_set_count for alias_set_id in alias_set_ids):
        raise ValueError(f"descriptor set '{descriptor_set_key}' alias-set IDs exceed shared storage namespace {alias_set_count}")

    for alias_set_id, members in alias_sets.items():
        reference = members[0]
        reference_is_physical = reference.allocatable_count != 0 or RegClassFlag.PHYSICAL in reference.flags
        for member in members[1:]:
            member_is_physical = member.allocatable_count != 0 or RegClassFlag.PHYSICAL in member.flags
            if member_is_physical != reference_is_physical:
                raise ValueError(f"descriptor set '{descriptor_set_key}' alias set {alias_set_id} mixes physical and virtual location classes '{reference.name}' and '{member.name}'")
            if member.target_bank_id != reference.target_bank_id:
                raise ValueError(f"descriptor set '{descriptor_set_key}' alias set {alias_set_id} classes '{reference.name}' and '{member.name}' use different target banks")
            if member.allocatable_count != reference.allocatable_count:
                raise ValueError(f"descriptor set '{descriptor_set_key}' alias set {alias_set_id} classes '{reference.name}' and '{member.name}' have different allocatable counts")
            if (member.fixed_location_base, member.fixed_location_count) != (reference.fixed_location_base, reference.fixed_location_count):
                raise ValueError(f"descriptor set '{descriptor_set_key}' alias set {alias_set_id} classes '{reference.name}' and '{member.name}' have different fixed-location ranges")


def validate_register_packing_resources(
    descriptor_set_key: str,
    register_classes: Sequence[RegClass],
    resources: Sequence[RegisterPackingResource],
) -> None:
    """Validates instantaneous shared register-packing capacities."""

    register_classes_by_name = {register_class.name: register_class for register_class in register_classes}
    resource_names: set[str] = set()
    total_member_count = 0
    for resource in resources:
        description = f"descriptor set '{descriptor_set_key}' register packing resource '{resource.name}'"
        if resource.name in resource_names:
            raise ValueError(f"{description} is duplicated")
        resource_names.add(resource.name)
        _validate_timing_event_name(resource.name, f"{description} name")
        if not resource.members:
            raise ValueError(f"{description} has no register-class members")
        validate_u16_table_count(len(resource.members), f"{description} member")
        total_member_count += len(resource.members)

        member_register_classes: set[str] = set()
        for member in resource.members:
            member_description = f"{description} member '{member.register_class}'"
            if member.register_class in member_register_classes:
                raise ValueError(f"{member_description} is duplicated")
            member_register_classes.add(member.register_class)
            register_class = register_classes_by_name.get(member.register_class)
            if register_class is None:
                raise ValueError(f"{member_description} references an unknown register class")
            if RegClassFlag.PHYSICAL not in register_class.flags:
                raise ValueError(f"{member_description} references a non-physical register class")
            validate_u16(
                member.register_unit_count,
                f"{member_description} register unit count",
            )
            if member.register_unit_count == 0:
                raise ValueError(f"{member_description} has zero register units per group")
            validate_u16(
                member.resource_unit_count,
                f"{member_description} resource unit count",
            )
            if member.resource_unit_count == 0:
                raise ValueError(f"{member_description} has zero resource units per group")

        capacity = derive_register_packing_resource_capacity(register_classes_by_name, resource)
        for member in resource.members:
            if member.resource_unit_count > capacity:
                raise ValueError(f"{description} member '{member.register_class}' consumes {member.resource_unit_count} units from capacity {capacity}")

    validate_u16_table_count(
        len(resources),
        f"descriptor set '{descriptor_set_key}' register packing resource",
    )
    validate_u16_table_count(
        total_member_count,
        f"descriptor set '{descriptor_set_key}' register packing resource member",
    )


def derive_register_packing_resource_capacity(
    register_classes: Mapping[str, RegClass],
    resource: RegisterPackingResource,
) -> int:
    """Derives one resource's capacity from its complete register-class view."""

    description = f"register packing resource '{resource.name}'"
    register_class = register_classes.get(resource.capacity_register_class)
    if register_class is None:
        raise ValueError(f"{description} capacity class '{resource.capacity_register_class}' is unknown")
    capacity_member = next(
        (member for member in resource.members if member.register_class == resource.capacity_register_class),
        None,
    )
    if capacity_member is None:
        raise ValueError(f"{description} capacity class '{resource.capacity_register_class}' is not a member")
    register_unit_capacity = len(register_class.physical_registers) if register_class.physical_registers else register_class.allocatable_count
    if register_unit_capacity == 0:
        raise ValueError(f"{description} capacity class '{resource.capacity_register_class}' has no allocatable units")
    if register_unit_capacity % capacity_member.register_unit_count != 0:
        raise ValueError(
            f"{description} capacity class '{resource.capacity_register_class}' "
            f"has {register_unit_capacity} units, which is not divisible by its "
            f"{capacity_member.register_unit_count}-unit contribution group"
        )
    capacity = (register_unit_capacity // capacity_member.register_unit_count) * capacity_member.resource_unit_count
    validate_u32(capacity, f"{description} capacity")
    if capacity == 0:
        raise ValueError(f"{description} has zero capacity")
    return capacity


def derive_canonical_physical_register_views(
    register_classes: Sequence[RegClass],
    physical_registers: Sequence[PhysicalRegister],
    explicit_views: Sequence[PhysicalRegisterView],
) -> tuple[PhysicalRegisterView, ...]:
    """Completes explicit views with provable canonical aggregate layouts.

    A canonical aggregate is the exact union of a contiguous, naturally
    aligned run of candidates in one explicit register class. Candidate order
    then defines logical unit order without assigning semantics to atomic-unit
    IDs. Targets provide an explicit view for every noncanonical layout.
    """

    physical_registers_by_name = {physical_register.name: physical_register for physical_register in physical_registers}
    views = list(explicit_views)
    view_keys = {(view.physical_register, view.reg_class) for view in explicit_views}
    for register_class in register_classes:
        if RegClassFlag.EXPLICIT_PHYSICAL_REGISTERS not in register_class.flags:
            continue
        if RegClassFlag.CONTIGUOUS_PHYSICAL_REGISTER_CANDIDATES in register_class.flags:
            continue
        candidates = tuple(physical_registers_by_name[name] for name in register_class.physical_registers)
        candidate_atomic_unit_count = len(candidates[0].atomic_units)
        for aggregate in physical_registers:
            view_key = (aggregate.name, register_class.name)
            if view_key in view_keys or aggregate.name in register_class.physical_registers:
                continue
            aggregate_atomic_unit_count = len(aggregate.atomic_units)
            if aggregate_atomic_unit_count % candidate_atomic_unit_count != 0:
                continue
            unit_count = aggregate_atomic_unit_count // candidate_atomic_unit_count
            if unit_count < 2 or unit_count > len(candidates):
                continue
            for start in range(len(candidates) - unit_count + 1):
                if start % unit_count != 0:
                    continue
                units = candidates[start : start + unit_count]
                covered_atomic_units = tuple(sorted(atomic_unit for unit in units for atomic_unit in unit.atomic_units))
                if covered_atomic_units != aggregate.atomic_units:
                    continue
                views.append(
                    PhysicalRegisterView(
                        physical_register=aggregate.name,
                        reg_class=register_class.name,
                        units=tuple(unit.name for unit in units),
                    )
                )
                view_keys.add(view_key)
                break
    return tuple(views)


def _descriptor_asm_surface_description(
    surface_name: str,
    spec: DescriptorSet,
    descriptor: Descriptor,
) -> str:
    return f"{surface_name} '{spec.key}' descriptor '{descriptor.key}'"


def validate_descriptor_asm_surface(
    spec: DescriptorSet,
    descriptors: Sequence[Descriptor],
    *,
    surface_name: str = "descriptor set",
) -> None:
    if not spec.requires_explicit_asm_surface:
        return
    for descriptor in descriptors:
        description = _descriptor_asm_surface_description(
            surface_name,
            spec,
            descriptor,
        )
        if descriptor.asm_surface is DescriptorAsmSurface.AUTHORABLE:
            if descriptor.asm_surface_reason:
                raise ValueError(f"{description} is authorable asm but has an asm surface reason")
            if len(descriptor.asm_forms) != 1:
                raise ValueError(f"{description} is authorable asm but does not declare exactly one canonical asm form; found {len(descriptor.asm_forms)}")
            if DescriptorFlag.PSEUDO in descriptor.flags:
                raise ValueError(f"{description} is pseudo but classified as authorable asm")
            continue

        if not descriptor.asm_surface_reason:
            raise ValueError(f"{description} is {descriptor.asm_surface.value} asm but does not explain the non-authorable surface")
        if descriptor.asm_forms:
            raise ValueError(f"{description} is {descriptor.asm_surface.value} asm but still declares {len(descriptor.asm_forms)} asm form(s)")
        if DescriptorFlag.PSEUDO in descriptor.flags and descriptor.asm_surface is not DescriptorAsmSurface.GENERATED_ONLY:
            raise ValueError(f"{description} is pseudo but not classified as generated-only asm")


def bit_mask(bit_count: int) -> int:
    if bit_count == 0:
        return 0
    return (1 << bit_count) - 1


def validate_immediate_encoding(descriptor: Descriptor, immediate: Immediate) -> None:
    if immediate.encoding_field_id and immediate.encoding_slices:
        raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' uses both direct and sliced encoding fields")
    if immediate.encoding_field_bit_offset is not None:
        if immediate.encoding_field_id == 0:
            raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' has an encoding field bit offset without a direct encoding field")
        if immediate.encoding_slices:
            raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' uses both an encoding field bit offset and sliced encoding fields")
        if immediate.bit_width <= 0 or immediate.encoding_field_bit_offset < 0 or immediate.encoding_field_bit_offset + immediate.bit_width > 64:
            raise ValueError(
                f"descriptor '{descriptor.key}' immediate "
                f"'{immediate.field_name}' encoding field bit range "
                f"[{immediate.encoding_field_bit_offset}, "
                f"{immediate.encoding_field_bit_offset + immediate.bit_width}) "
                "does not fit 64 bits"
            )
    if not immediate.encoding_slices:
        return
    covered_bits = 0
    for slice_index, encoding_slice in enumerate(immediate.encoding_slices):
        slice_description = f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' encoding slice {slice_index}"
        validate_u16(
            encoding_slice.encoding_field_id,
            f"{slice_description} field id",
        )
        if encoding_slice.encoding_field_id == 0:
            raise ValueError(f"{slice_description} has field id zero")
        if encoding_slice.bit_count <= 0 or encoding_slice.bit_count > 64:
            raise ValueError(f"{slice_description} has invalid bit count {encoding_slice.bit_count}")
        if encoding_slice.source_bit_offset < 0 or encoding_slice.source_bit_offset > 255:
            raise ValueError(f"{slice_description} source bit offset does not fit u8")
        source_end = encoding_slice.source_bit_offset + encoding_slice.bit_count
        if source_end > immediate.bit_width:
            raise ValueError(f"{slice_description} source range [{encoding_slice.source_bit_offset}, {source_end}) exceeds {immediate.bit_width} bits")
        slice_bits = bit_mask(encoding_slice.bit_count) << encoding_slice.source_bit_offset
        if covered_bits & slice_bits:
            raise ValueError(f"{slice_description} overlaps another slice")
        covered_bits |= slice_bits
    expected_bits = bit_mask(immediate.bit_width)
    if covered_bits != expected_bits:
        raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' encoding slices cover 0x{covered_bits:x} instead of 0x{expected_bits:x}")


def validate_immediate_flags(descriptor: Descriptor, immediate: Immediate) -> None:
    data_flags = {
        ImmediateFlag.READ_ONLY_DATA,
        ImmediateFlag.DATA_SYMBOL,
    }
    if immediate.kind is not ImmediateKind.SYMBOL and data_flags.isdisjoint(immediate.flags):
        return
    description = f"descriptor '{descriptor.key}' immediate '{immediate.field_name}'"
    if data_flags.issubset(immediate.flags):
        raise ValueError(f"{description} cannot be both read-only data and a data symbol")
    if immediate.kind is ImmediateKind.SYMBOL:
        if ImmediateFlag.DEFAULT_VALUE in immediate.flags or ImmediateFlag.SYMBOLIC in immediate.flags:
            raise ValueError(f"{description} requires an explicit symbol and cannot have a default or optional relocation")
        return
    data_kind = "read-only data" if ImmediateFlag.READ_ONLY_DATA in immediate.flags else "a data symbol"
    if immediate.kind is not ImmediateKind.ORDINAL:
        raise ValueError(f"{description} marks {data_kind} on a non-ordinal")
    if ImmediateFlag.SYMBOLIC not in immediate.flags:
        raise ValueError(f"{description} marks {data_kind} without symbolic")


def hazard_reference_count(hazard: Hazard) -> int:
    return sum(reference is not None for reference in (hazard.resource, hazard.counter_id, hazard.target_id))


@dataclass(frozen=True, slots=True)
class DescriptorOperandLayout:
    result_count: int
    minimum_packet_operand_count: int
    has_variadic_operands: bool


@dataclass(frozen=True, slots=True)
class DescriptorConstraintProjection:
    """Validated descriptor facts consumed by compact runtime rows."""

    rematerializable_results: tuple[int, ...]
    # Descriptor operand supplying each result's optional replay source.
    rematerialization_source_operand_indices: tuple[int | None, ...]


def validate_descriptor_layout_counts(
    descriptor: Descriptor,
    operand_layout: DescriptorOperandLayout,
) -> None:
    """Checks descriptor-local arities stored in compact layout rows."""

    if descriptor.encoding_byte_count is not None:
        validate_u32(descriptor.encoding_byte_count, f"descriptor '{descriptor.key}' encoding byte count")
        if descriptor.encoding_byte_count == 0:
            raise ValueError(f"descriptor '{descriptor.key}' encoding byte count must be positive")

    counts = (
        ("minimum packet operand", operand_layout.minimum_packet_operand_count),
        ("feature mask word", len(descriptor.feature_mask_words)),
        ("encoding field value", len(descriptor.encoding_field_values)),
        ("immediate", len(descriptor.immediates)),
        ("effect", len(descriptor.effects)),
        ("constraint", len(descriptor.constraints)),
        ("storage lease", len(descriptor.storage_leases)),
        ("operand form", len(descriptor.operand_forms)),
    )
    for name, count in counts:
        validate_u8(count, f"descriptor '{descriptor.key}' {name} count")


def validate_asm_layout_counts(
    mnemonic: str,
    *,
    tied_result_count: int,
    operand_segment_count: int,
    explicit_immediate_count: int,
    native_assembly_value_count: int,
) -> None:
    """Checks assembly-form arities stored in compact layout rows."""

    counts = (
        ("tied result", tied_result_count),
        ("operand segment", operand_segment_count),
        ("explicit immediate", explicit_immediate_count),
        ("native assembly value", native_assembly_value_count),
    )
    for name, count in counts:
        validate_u8(count, f"asm form '{mnemonic}' {name} count")


def validate_descriptor_operands(descriptor: Descriptor) -> DescriptorOperandLayout:
    validate_u8(
        len(descriptor.operands),
        f"descriptor '{descriptor.key}' operand count",
    )
    result_count = 0
    minimum_packet_operand_count = 0
    seen_non_result = False
    variadic_operand_index: int | None = None
    for operand_index, operand in enumerate(descriptor.operands):
        if operand.role is OperandRole.OPERAND_RESULT:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' uses OPERAND_RESULT; use separate result and operand rows plus an explicit constraint")
        is_result = operand.role is OperandRole.RESULT
        if operand.ownership is not OwnershipEffect.NONE:
            allowed = (OwnershipEffect.OWNED, OwnershipEffect.BORROWED) if is_result else (OwnershipEffect.BORROW, OwnershipEffect.RETAIN, OwnershipEffect.COPY)
            if operand.ownership not in allowed or (not is_result and not operand_role_is_packet_input(operand.role)) or OperandFlag.VARIADIC in operand.flags:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' has ownership incompatible with its SSA role")
        if is_result and seen_non_result:
            raise ValueError(f"descriptor '{descriptor.key}' has result operand '{operand.field_name}' after non-result operands")
        if is_result:
            result_count += 1
        else:
            seen_non_result = True
        if operand.role is OperandRole.IMPLICIT and OperandFlag.IMPLICIT not in operand.flags:
            raise ValueError(f"descriptor '{descriptor.key}' implicit operand '{operand.field_name}' must set the implicit flag")
        if OperandFlag.VARIADIC in operand.flags:
            if variadic_operand_index is not None:
                raise ValueError(f"descriptor '{descriptor.key}' has more than one variadic operand")
            variadic_operand_index = operand_index
            if not operand_role_is_packet_input(operand.role):
                raise ValueError(f"descriptor '{descriptor.key}' variadic operand '{operand.field_name}' is not an explicit packet operand")
            if operand_index != len(descriptor.operands) - 1:
                raise ValueError(f"descriptor '{descriptor.key}' variadic operand '{operand.field_name}' must be the final descriptor operand")
            other_flags = set(operand.flags) - {OperandFlag.VARIADIC}
            if other_flags:
                names = ", ".join(sorted(flag.name.lower() for flag in other_flags))
                raise ValueError(f"descriptor '{descriptor.key}' variadic operand '{operand.field_name}' has unsupported flags: {names}")
            if operand.encoding_field_id != 0 or any(alternative.register_part is not None for alternative in operand.reg_alts):
                raise ValueError(f"descriptor '{descriptor.key}' variadic operand '{operand.field_name}' cannot participate in a fixed instruction encoding")
        elif operand_role_is_packet_input(operand.role):
            minimum_packet_operand_count += 1
        if not operand.reg_alts:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' has no register-class alternatives")
        validate_u16(
            operand.addressable_unit_count,
            f"descriptor '{descriptor.key}' operand '{operand.field_name}' addressable unit count",
        )
        validate_u16(
            operand.address_state_slot,
            f"descriptor '{descriptor.key}' operand '{operand.field_name}' address state slot",
        )
        validate_u16(
            operand.encoding_adapter_id,
            f"descriptor '{descriptor.key}' operand '{operand.field_name}' encoding adapter ID",
        )
        if operand.encoding_adapter_id != 0 and operand.encoding_field_id == 0:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' has an encoding adapter without an encoding field")
        is_packet_value = operand_role_is_packet_input(operand.role)
        has_addressable_assignment = is_result or is_packet_value
        if operand.address_map_kind is OperandAddressMapKind.DIRECT:
            if operand.addressable_unit_count != 0:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' direct address map must not set an addressable unit count")
            if operand.address_state_slot != 0:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' direct address map must not set an address state slot")
        elif operand.address_map_kind in (OperandAddressMapKind.LOW_SUBSET, OperandAddressMapKind.TARGET_STATE):
            if not has_addressable_assignment:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' bounded address map must apply to an SSA value operand")
            if operand.addressable_unit_count == 0:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' bounded address map must set an addressable unit count")
            if operand.addressable_unit_count < operand.unit_count:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' bounded address map covers fewer units than the operand consumes")
            if not any(reg_alt.reg_class is not None for reg_alt in operand.reg_alts):
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' bounded address map requires a concrete register-class alternative")
            if operand.address_map_kind is OperandAddressMapKind.TARGET_STATE and operand.address_state_slot == 0:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' target-state address map must set an address state slot")
        else:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' has unknown address map kind '{operand.address_map_kind}'")
        state_flags = {
            OperandFlag.STATE_READ,
            OperandFlag.STATE_WRITE,
        }.intersection(operand.flags)
        if OperandFlag.SCHEDULE_ONLY_STATE in operand.flags:
            if OperandFlag.IMPLICIT not in operand.flags:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' uses schedule-only state without the implicit flag")
            if OperandFlag.STATE_READ not in state_flags:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' uses schedule-only state without a state read flag")
            if OperandFlag.STATE_WRITE in state_flags:
                raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' uses schedule-only state with a state write flag")
        if state_flags:
            if len(operand.reg_alts) != 1:
                raise ValueError(f"descriptor '{descriptor.key}' state operand '{operand.field_name}' must name exactly one register-class alternative")
            if operand.reg_alts[0].reg_class is None:
                raise ValueError(f"descriptor '{descriptor.key}' state operand '{operand.field_name}' must name a concrete register class")
        if OperandFlag.EXECUTION_MASK in operand.flags:
            required = {OperandFlag.IMPLICIT, OperandFlag.STATE_READ, OperandFlag.SCHEDULE_ONLY_STATE}
            if not required.issubset(operand.flags) or OperandFlag.STATE_WRITE in operand.flags:
                raise ValueError(f"descriptor '{descriptor.key}' execution mask '{operand.field_name}' must be an implicit schedule-only state read")
        if OperandFlag.NARROWS_EXECUTION_MASK in operand.flags:
            if not {OperandFlag.IMPLICIT, OperandFlag.STATE_WRITE}.issubset(operand.flags):
                raise ValueError(f"descriptor '{descriptor.key}' narrowing mask '{operand.field_name}' must write implicit state")
            if not any(OperandFlag.EXECUTION_MASK in other.flags and other.reg_alts == operand.reg_alts for other in descriptor.operands):
                raise ValueError(f"descriptor '{descriptor.key}' narrowing mask '{operand.field_name}' must read the same execution mask")
        if OperandFlag.COMMUTATIVE_STATE_UPDATE in operand.flags:
            if operand.role is not OperandRole.IMPLICIT or state_flags != {OperandFlag.STATE_WRITE}:
                raise ValueError(f"descriptor '{descriptor.key}' commutative update '{operand.field_name}' must be an implicit state write without a state read")
            if operand.unit_count != 1 or any(alternative.register_part is not None for alternative in operand.reg_alts):
                raise ValueError(f"descriptor '{descriptor.key}' commutative update '{operand.field_name}' must update a whole state register")
            if DescriptorFlag.STATE_ASSIGNMENT in descriptor.flags:
                raise ValueError(f"descriptor '{descriptor.key}' state assignment cannot promise commutative updates")
    if variadic_operand_index is not None:
        if descriptor.constraints:
            raise ValueError(f"descriptor '{descriptor.key}' with variadic operands cannot declare descriptor constraints")
        if descriptor.storage_leases:
            raise ValueError(f"descriptor '{descriptor.key}' with variadic operands cannot declare storage leases")
        if descriptor.operand_forms:
            raise ValueError(f"descriptor '{descriptor.key}' with variadic operands cannot declare operand forms")
    if descriptor.typed_bitcast and (
        descriptor.op_kind is not DescriptorOpKind.OP
        or result_count != 1
        or len(descriptor.operands) != 2
        or descriptor.operands[1].role is not OperandRole.OPERAND
        or any(operand.flags or operand.ownership is not OwnershipEffect.NONE for operand in descriptor.operands)
        or descriptor.immediates
        or descriptor.effects
        or descriptor.constraints
        or descriptor.storage_leases
        or DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags
        or set(descriptor.flags) - {DescriptorFlag.DEAD_REMOVABLE, DescriptorFlag.SAFE_TO_SPECULATE}
    ):
        raise ValueError(f"descriptor '{descriptor.key}' typed bitcast must be a pure unary reinterpretation")
    validate_u8(
        result_count,
        f"descriptor '{descriptor.key}' result count",
    )
    return DescriptorOperandLayout(
        result_count=result_count,
        minimum_packet_operand_count=minimum_packet_operand_count,
        has_variadic_operands=variadic_operand_index is not None,
    )


def validate_descriptor_speculation(descriptor: Descriptor) -> None:
    """Checks the structural obligations of an explicit totality guarantee."""
    if DescriptorFlag.SAFE_TO_SPECULATE not in descriptor.flags:
        return
    forbidden = {DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR, DescriptorFlag.BARRIER, DescriptorFlag.UNIQUE_IDENTITY, DescriptorFlag.VARIADIC_OPERANDS}
    if forbidden.intersection(descriptor.flags) or descriptor.effects or descriptor.storage_leases:
        raise ValueError(f"descriptor '{descriptor.key}' speculation requires effect-free execution")
    if DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags:
        raise ValueError(f"descriptor '{descriptor.key}' speculation requires dead-removable results")
    for operand in descriptor.operands:
        if OperandFlag.STATE_WRITE in operand.flags:
            raise ValueError(f"descriptor '{descriptor.key}' speculation cannot write architectural state")


def validate_descriptor_state_assignment(descriptor: Descriptor, register_classes: Mapping[str, RegClass]) -> None:
    """Checks the shape promised by a deterministic whole-state replacement."""
    if DescriptorFlag.STATE_ASSIGNMENT not in descriptor.flags:
        return
    description = f"descriptor '{descriptor.key}' state assignment"
    forbidden = {DescriptorFlag.TERMINATOR, DescriptorFlag.BARRIER, DescriptorFlag.UNIQUE_IDENTITY, DescriptorFlag.VARIADIC_OPERANDS, DescriptorFlag.SAFE_TO_SPECULATE}
    if forbidden.intersection(descriptor.flags) or descriptor.effects or descriptor.storage_leases:
        raise ValueError(f"{description} must have no other effects")
    writes = [operand for operand in descriptor.operands if OperandFlag.STATE_WRITE in operand.flags]
    if len(writes) != 1:
        raise ValueError(f"{description} must replace exactly one state register")
    write = writes[0]
    if write.role not in (OperandRole.RESULT, OperandRole.IMPLICIT) or write.unit_count != 1 or any(alternative.register_part is not None for alternative in write.reg_alts):
        raise ValueError(f"{description} must replace the whole state register")
    if write.role is OperandRole.IMPLICIT and DescriptorFlag.SIDE_EFFECTING not in descriptor.flags:
        raise ValueError(f"{description} without an SSA result must retain its side effect")
    register_class = register_classes[write.reg_alts[0].reg_class]
    if _register_class_allocatable_count(register_class) != 1:
        raise ValueError(f"{description} must name singleton architectural state")
    for operand in descriptor.operands:
        # An SSA input identifies the exact source value for commoning.
        # STATE_READ orders the transfer before the next write to its register.
        if OperandFlag.STATE_READ in operand.flags and operand.role is not OperandRole.OPERAND:
            raise ValueError(f"{description} cannot depend on implicit architectural state")
        if operand is not write and operand.role is not OperandRole.OPERAND:
            raise ValueError(f"{description} may only have explicit inputs and the assigned state result")


def validate_descriptor_idempotent_state_update(descriptor: Descriptor, register_classes: Mapping[str, RegClass]) -> None:
    """Checks a result-coupled idempotent architectural-state update."""
    if DescriptorFlag.IDEMPOTENT_STATE_UPDATE not in descriptor.flags:
        return
    description = f"descriptor '{descriptor.key}' idempotent state update"
    forbidden = {
        DescriptorFlag.SIDE_EFFECTING,
        DescriptorFlag.TERMINATOR,
        DescriptorFlag.BARRIER,
        DescriptorFlag.PSEUDO,
        DescriptorFlag.UNIQUE_IDENTITY,
        DescriptorFlag.VARIADIC_OPERANDS,
        DescriptorFlag.ALLOCATION_MOVE,
        DescriptorFlag.SAFE_TO_SPECULATE,
        DescriptorFlag.STATE_ASSIGNMENT,
    }
    if forbidden.intersection(descriptor.flags) or descriptor.effects or descriptor.storage_leases:
        raise ValueError(f"{description} must have no independent effects")
    if DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags:
        raise ValueError(f"{description} must couple its updates to live SSA results")
    if not any(operand.role is OperandRole.RESULT for operand in descriptor.operands):
        raise ValueError(f"{description} must produce an SSA result")
    if any(constraint.kind in (ConstraintKind.TIED, ConstraintKind.DESTRUCTIVE) for constraint in descriptor.constraints):
        raise ValueError(f"{description} cannot transfer input storage ownership")

    writes = [operand for operand in descriptor.operands if OperandFlag.STATE_WRITE in operand.flags]
    if not writes:
        raise ValueError(f"{description} must update architectural state")
    write_classes = set()
    for write in writes:
        required = {
            OperandFlag.IMPLICIT,
            OperandFlag.STATE_WRITE,
            OperandFlag.COMMUTATIVE_STATE_UPDATE,
        }
        if write.role is not OperandRole.IMPLICIT or not required.issubset(write.flags):
            raise ValueError(f"{description} writes must be implicit commutative updates")
        if write.unit_count != 1 or any(alternative.register_part is not None for alternative in write.reg_alts):
            raise ValueError(f"{description} must update whole state registers")
        register_class_name = write.reg_alts[0].reg_class
        register_class = register_classes[register_class_name]
        if _register_class_allocatable_count(register_class) != 1:
            raise ValueError(f"{description} must name singleton architectural state")
        write_classes.add(register_class_name)

    for read in descriptor.operands:
        if OperandFlag.STATE_READ not in read.flags:
            continue
        if read.reg_alts[0].reg_class in write_classes:
            raise ValueError(f"{description} cannot read a state register it updates")


def validate_register_part(part: RegisterPart) -> None:
    if part.mask == 0:
        raise ValueError(f"register part '{part.name}' has an empty mask")
    if part.mask < 0 or part.mask > (2**32) - 1:
        raise ValueError(f"register part '{part.name}' mask does not fit u32")


def descriptor_has_tied_constraint(
    descriptor: Descriptor,
    result_index: int,
    operand_index: int,
) -> bool:
    for constraint in descriptor.constraints:
        if constraint.kind is not ConstraintKind.TIED:
            continue
        if constraint.lhs_operand_index != result_index:
            continue
        if constraint.rhs_operand_index != operand_index:
            continue
        return True
    return False


def operand_role_is_packet_input(role: OperandRole) -> bool:
    return role in (
        OperandRole.OPERAND,
        OperandRole.PREDICATE,
        OperandRole.RESOURCE,
    )


def validate_descriptor_op_kind(descriptor: Descriptor, result_count: int) -> None:
    """Validates the canonical low operation selected by a descriptor."""
    if descriptor.op_kind is DescriptorOpKind.OP:
        return
    if descriptor.op_kind is DescriptorOpKind.CONST:
        if result_count != 1:
            raise ValueError(f"descriptor '{descriptor.key}' uses low.const but declares {result_count} results instead of exactly one")
        if any(operand_role_is_packet_input(operand.role) for operand in descriptor.operands):
            raise ValueError(f"descriptor '{descriptor.key}' uses low.const but declares packet operands")
        if descriptor.effects:
            raise ValueError(f"descriptor '{descriptor.key}' uses low.const but declares effects")
        for asm_form in descriptor.asm_forms:
            mnemonic = asm_form_mnemonic(descriptor, asm_form)
            if len(asm_form.results) != 1 or asm_form.operands or asm_form.operand_segments:
                raise ValueError(f"descriptor '{descriptor.key}' low.const asm form '{mnemonic}' must expose exactly one result and no operands")
        return
    if descriptor.op_kind is DescriptorOpKind.COND_BR:
        if result_count != 0:
            raise ValueError(f"descriptor '{descriptor.key}' uses low.op.cond_br but declares {result_count} results")
        if descriptor.asm_surface is not DescriptorAsmSurface.STRUCTURAL:
            raise ValueError(f"descriptor '{descriptor.key}' uses low.op.cond_br but is not classified as structural asm")
        if descriptor.asm_forms:
            raise ValueError(f"descriptor '{descriptor.key}' uses low.op.cond_br but declares mnemonic asm forms")
        required_flags = {DescriptorFlag.SIDE_EFFECTING, DescriptorFlag.TERMINATOR}
        if not required_flags.issubset(descriptor.flags):
            raise ValueError(f"descriptor '{descriptor.key}' uses low.op.cond_br without side-effecting and terminator flags")
        if len(descriptor.effects) != 1 or descriptor.effects[0].kind is not EffectKind.CONTROL:
            raise ValueError(f"descriptor '{descriptor.key}' uses low.op.cond_br without exactly one control effect")
        return
    raise ValueError(f"descriptor '{descriptor.key}' has unknown low operation kind '{descriptor.op_kind}'")


def validate_allocation_move_descriptor(
    descriptor: Descriptor,
    result_count: int,
    register_classes: Mapping[str, RegClass],
) -> None:
    """Validates a descriptor promised as an allocator repair move."""

    if DescriptorFlag.ALLOCATION_MOVE not in descriptor.flags:
        return
    description = f"descriptor '{descriptor.key}' allocation move"
    if descriptor.op_kind is not DescriptorOpKind.OP:
        raise ValueError(f"{description} must use low.op")
    if result_count != 1 or len(descriptor.operands) != 2:
        raise ValueError(f"{description} must declare exactly one result and one operand")
    destination, source = descriptor.operands
    if source.role is not OperandRole.OPERAND:
        raise ValueError(f"{description} source must be an ordinary operand")
    if destination.unit_count != 1 or source.unit_count != 1:
        raise ValueError(f"{description} must copy exactly one allocation unit")
    if len(destination.reg_alts) != 1 or len(source.reg_alts) != 1:
        raise ValueError(f"{description} operands must each name one register class")
    destination_class_name = destination.reg_alts[0].reg_class
    source_class_name = source.reg_alts[0].reg_class
    if destination_class_name is None or source_class_name is None:
        raise ValueError(f"{description} cannot use literal register alternatives")
    destination_class = register_classes[destination_class_name]
    source_class = register_classes[source_class_name]
    if destination_class.alloc_unit_bits != source_class.alloc_unit_bits:
        raise ValueError(f"{description} changes allocation-unit width from {source_class.alloc_unit_bits} to {destination_class.alloc_unit_bits} bits")
    if any(alternative.register_part is not None for operand in (destination, source) for alternative in operand.reg_alts):
        raise ValueError(f"{description} cannot address register parts")
    if destination.encoding_field_id == 0 or source.encoding_field_id == 0:
        raise ValueError(f"{description} must encode both physical registers")
    if descriptor.immediates:
        raise ValueError(f"{description} cannot require immediates")
    if descriptor.effects:
        raise ValueError(f"{description} cannot carry effects")
    if descriptor.constraints:
        raise ValueError(f"{description} cannot carry operand constraints")
    if descriptor.storage_leases:
        raise ValueError(f"{description} cannot carry storage leases")
    if descriptor.operand_forms:
        raise ValueError(f"{description} cannot carry operand forms")
    if DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags:
        raise ValueError(f"{description} must be dead-removable")


def descriptor_operand_source_value_indices(
    descriptor: Descriptor,
    result_count: int,
) -> tuple[int | None, ...]:
    """Derives and validates the source value coordinate for every operand row."""
    result_index = 0
    packet_operand_index = 0
    source_value_indices: list[int | None] = []
    for operand in descriptor.operands:
        if operand.role is OperandRole.RESULT:
            source_value_index = result_index
            result_index += 1
        elif operand_role_is_packet_input(operand.role):
            source_value_index = packet_operand_index
            packet_operand_index += 1
        elif operand.role is OperandRole.IMPLICIT:
            source_value_indices.append(None)
            continue
        else:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' role {operand.role.name} has no source value coordinate")
        if source_value_index >= 0xFFFF:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' source value index {source_value_index} collides with the absent-index sentinel")
        source_value_indices.append(source_value_index)
    if result_index != result_count:
        raise ValueError(f"descriptor '{descriptor.key}' derived {result_index} source result indices for {result_count} results")
    return tuple(source_value_indices)


def _validate_binary_constraint(
    descriptor: Descriptor,
    constraint_index: int,
    constraint_name: str,
    lhs_operand_index: int,
    rhs_operand_index: int | None,
) -> int:
    description = f"descriptor '{descriptor.key}' {constraint_name} constraint {constraint_index}"
    if rhs_operand_index is None:
        raise ValueError(f"{description} requires an rhs operand")
    if lhs_operand_index == rhs_operand_index:
        raise ValueError(f"{description} cannot reference the same operand twice")
    return rhs_operand_index


def _validate_rematerializable_result(
    descriptor: Descriptor,
    result_index: int,
    mutable_state_classes: frozenset[str],
) -> None:
    description = f"descriptor '{descriptor.key}' rematerializable result {result_index}"
    if DescriptorFlag.DEAD_REMOVABLE not in descriptor.flags:
        raise ValueError(f"{description} requires the dead-removable flag")
    forbidden_flags = {
        DescriptorFlag.SIDE_EFFECTING,
        DescriptorFlag.TERMINATOR,
        DescriptorFlag.UNIQUE_IDENTITY,
    }.intersection(descriptor.flags)
    if forbidden_flags:
        names = ", ".join(sorted(flag.name.lower() for flag in forbidden_flags))
        raise ValueError(f"{description} has incompatible descriptor flags: {names}")
    if descriptor.effects:
        raise ValueError(f"{description} requires an effect-free descriptor")

    for operand_index, operand in enumerate(descriptor.operands):
        state_flags = {
            OperandFlag.STATE_READ,
            OperandFlag.STATE_WRITE,
        }.intersection(operand.flags)
        if not state_flags:
            continue
        if OperandFlag.SCHEDULE_ONLY_STATE in operand.flags:
            continue
        if state_flags == {OperandFlag.STATE_READ}:
            # Explicit state is an SSA recipe dependency. Replay reconstructs
            # its producer rather than capturing ephemeral architectural state.
            if operand_role_is_packet_input(operand.role):
                continue
            # Replaying a state-dependent instruction is stable when no
            # instruction in the descriptor set can change that state storage.
            # The set-wide alias-aware check keeps this local promise honest as
            # targets acquire state-assignment forms later.
            state_class = operand.reg_alts[0].reg_class
            if state_class not in mutable_state_classes:
                continue
        if state_flags != {OperandFlag.STATE_WRITE} or operand.role is not OperandRole.RESULT or operand_index != result_index:
            raise ValueError(f"{description} cannot replay target state operand '{operand.field_name}'")


def validate_descriptor_constraints(
    descriptor: Descriptor,
    mutable_state_classes: frozenset[str],
    result_count: int,
) -> DescriptorConstraintProjection:
    """Validates constraints and returns their compact runtime projections."""

    rematerializable_results: set[int] = set()
    rematerialization_source_results: set[int] = set()
    rematerialization_source_operand_indices: list[int | None] = [None] * result_count
    tied_inputs: dict[int, int] = {}
    tied_results: dict[int, int] = {}
    ownership_results: set[int] = set()
    preferred_results: set[int] = set()
    required_results: set[int] = set()
    for constraint_index, constraint in enumerate(descriptor.constraints):
        lhs_operand_index = constraint.lhs_operand_index
        rhs_operand_index = constraint.rhs_operand_index
        description = f"descriptor '{descriptor.key}' constraint {constraint_index}"
        if lhs_operand_index < 0 or lhs_operand_index >= len(descriptor.operands):
            raise ValueError(f"{description} lhs operand {lhs_operand_index} is out of range")
        if rhs_operand_index is not None and (rhs_operand_index < 0 or rhs_operand_index >= len(descriptor.operands)):
            raise ValueError(f"{description} rhs operand {rhs_operand_index} is out of range")

        lhs = descriptor.operands[lhs_operand_index]
        if constraint.kind in (
            ConstraintKind.TIED,
            ConstraintKind.PREFER_TIED,
            ConstraintKind.DESTRUCTIVE,
        ):
            constraint_name = constraint.kind.name.lower()
            rhs_operand_index = _validate_binary_constraint(
                descriptor,
                constraint_index,
                constraint_name,
                lhs_operand_index,
                rhs_operand_index,
            )
            rhs = descriptor.operands[rhs_operand_index]
            if lhs.role is not OperandRole.RESULT or not operand_role_is_packet_input(rhs.role):
                raise ValueError(f"descriptor '{descriptor.key}' {constraint_name} constraint requires a result lhs and packet operand rhs")
            previous_input = tied_inputs.setdefault(lhs_operand_index, rhs_operand_index)
            if previous_input != rhs_operand_index:
                raise ValueError(f"{description} ties result {lhs_operand_index} to distinct inputs {previous_input} and {rhs_operand_index}")
            previous_result = tied_results.setdefault(rhs_operand_index, lhs_operand_index)
            if previous_result != lhs_operand_index:
                raise ValueError(f"{description} ties input {rhs_operand_index} to distinct results {previous_result} and {lhs_operand_index}")
            if constraint.kind is ConstraintKind.PREFER_TIED:
                preferred_results.add(lhs_operand_index)
            else:
                required_results.add(lhs_operand_index)
            if lhs_operand_index in preferred_results and lhs_operand_index in required_results:
                raise ValueError(f"{description} combines preferred and required ties for result {lhs_operand_index}")
            if constraint.kind in (ConstraintKind.TIED, ConstraintKind.PREFER_TIED):
                if lhs_operand_index in ownership_results:
                    raise ValueError(f"descriptor '{descriptor.key}' repeats ownership tie for result {lhs_operand_index}")
                ownership_results.add(lhs_operand_index)
        elif constraint.kind is ConstraintKind.COMMUTABLE:
            rhs_operand_index = _validate_binary_constraint(
                descriptor,
                constraint_index,
                "commutable",
                lhs_operand_index,
                rhs_operand_index,
            )
            rhs = descriptor.operands[rhs_operand_index]
            if lhs.role is not OperandRole.OPERAND or rhs.role is not OperandRole.OPERAND:
                raise ValueError(f"descriptor '{descriptor.key}' commutable constraint requires two operand rows")
        elif constraint.kind in (
            ConstraintKind.SAME_REGISTER_ORDINAL,
            ConstraintKind.SAME_REGISTER_VALUE_TYPE,
            ConstraintKind.SAME_REGISTER_CLASS,
        ):
            constraint_name = constraint.kind.name.lower().replace("_", "-")
            rhs_operand_index = _validate_binary_constraint(
                descriptor,
                constraint_index,
                constraint_name,
                lhs_operand_index,
                rhs_operand_index,
            )
            rhs = descriptor.operands[rhs_operand_index]
            if (lhs.role is not OperandRole.RESULT and not operand_role_is_packet_input(lhs.role)) or (rhs.role is not OperandRole.RESULT and not operand_role_is_packet_input(rhs.role)):
                raise ValueError(f"descriptor '{descriptor.key}' {constraint_name} constraint requires two result or packet operand rows")
        elif constraint.kind is ConstraintKind.REMATERIALIZABLE:
            if lhs.role is not OperandRole.RESULT:
                raise ValueError(f"descriptor '{descriptor.key}' rematerializable constraint requires a result lhs")
            if rhs_operand_index is not None:
                rhs_operand_index = _validate_binary_constraint(
                    descriptor,
                    constraint_index,
                    "rematerializable",
                    lhs_operand_index,
                    rhs_operand_index,
                )
                rhs = descriptor.operands[rhs_operand_index]
                if not operand_role_is_packet_input(rhs.role):
                    raise ValueError(f"descriptor '{descriptor.key}' rematerializable constraint requires a packet operand rhs")
                rematerialization_source_results.add(lhs_operand_index)
                rematerialization_source_operand_indices[lhs_operand_index] = rhs_operand_index
            if lhs_operand_index in rematerializable_results:
                raise ValueError(f"descriptor '{descriptor.key}' repeats rematerializable result {lhs_operand_index}")
            _validate_rematerializable_result(
                descriptor,
                lhs_operand_index,
                mutable_state_classes,
            )
            rematerializable_results.add(lhs_operand_index)
        elif constraint.kind in (
            ConstraintKind.EARLY_CLOBBER,
            ConstraintKind.FOLDABLE,
        ):
            if rhs_operand_index is not None or lhs.role is not OperandRole.RESULT:
                raise ValueError(f"descriptor '{descriptor.key}' {constraint.kind.name.lower()} constraint requires one result operand")

    conflicting_recipe_results = ownership_results & rematerialization_source_results
    if conflicting_recipe_results:
        result_index = min(conflicting_recipe_results)
        raise ValueError(f"descriptor '{descriptor.key}' rematerializable result {result_index} cannot name a recipe source when its ownership tie already supplies one")

    return DescriptorConstraintProjection(
        rematerializable_results=tuple(sorted(rematerializable_results)),
        rematerialization_source_operand_indices=tuple(rematerialization_source_operand_indices),
    )


def validate_descriptor_storage_continuations(
    descriptor: Descriptor,
    register_parts: Mapping[str, RegisterPart],
) -> None:
    """Validates tied partial writes that preserve disjoint source storage."""

    for operand_index, operand in enumerate(descriptor.operands):
        if OperandFlag.STORAGE_CONTINUATION not in operand.flags:
            continue
        description = f"descriptor '{descriptor.key}' storage-continuation operand '{operand.field_name}'"
        if operand.role is OperandRole.RESULT:
            raise ValueError(f"{description} authors a result projection; mark only the tied packet input")
        if not operand_role_is_packet_input(operand.role):
            raise ValueError(f"{description} must be a packet input")
        if OperandFlag.IMPLICIT not in operand.flags:
            raise ValueError(f"{description} must be implicit")

        tied_results = [
            descriptor.operands[constraint.lhs_operand_index] for constraint in descriptor.constraints if constraint.kind is ConstraintKind.TIED and constraint.rhs_operand_index == operand_index
        ]
        if len(tied_results) != 1:
            raise ValueError(f"{description} must be tied to exactly one result")
        result = tied_results[0]
        if result.unit_count != operand.unit_count:
            raise ValueError(f"{description} and tied result must have equal unit counts")
        source_parts = {alternative.reg_class: alternative.register_part for alternative in operand.reg_alts if alternative.reg_class is not None}
        result_parts = {alternative.reg_class: alternative.register_part for alternative in result.reg_alts if alternative.reg_class is not None}
        if not source_parts or source_parts.keys() != result_parts.keys() or any(part_name is None for part_name in result_parts.values()):
            raise ValueError(f"{description} and tied result must name register parts for the same register classes")
        for register_class, source_part_name in source_parts.items():
            result_part_name = result_parts[register_class]
            result_part = register_parts.get(result_part_name)
            if result_part is None:
                raise ValueError(f"{description} tied result references unknown register part '{result_part_name}'")
            if result_part.reg_class != register_class:
                raise ValueError(f"{description} and tied result use register parts for the wrong register class")
            # An unnamed input preserves whichever unwritten parts are defined,
            # without requiring any of them to exist. Named inputs require the
            # specified disjoint part, as ordinary partial-write forms do.
            if source_part_name is None:
                continue
            source_part = register_parts.get(source_part_name)
            if source_part is None:
                raise ValueError(f"{description} references unknown register part '{source_part_name}'")
            if source_part.reg_class != register_class:
                raise ValueError(f"{description} and tied result use register parts for the wrong register class")
            if source_part.mask & result_part.mask:
                raise ValueError(f"{description} and tied result have overlapping register parts")


def operands_may_share_encoding_field(
    descriptor: Descriptor,
    lhs_index: int,
    rhs_index: int,
) -> bool:
    lhs = descriptor.operands[lhs_index]
    rhs = descriptor.operands[rhs_index]
    if lhs.role is OperandRole.RESULT and operand_role_is_packet_input(rhs.role):
        return descriptor_has_tied_constraint(descriptor, lhs_index, rhs_index)
    if rhs.role is OperandRole.RESULT and operand_role_is_packet_input(lhs.role):
        return descriptor_has_tied_constraint(descriptor, rhs_index, lhs_index)
    return False


def validate_descriptor_encoding_fields(descriptor: Descriptor) -> None:
    def immediate_subfield_mask(immediate: Immediate) -> int | None:
        bit_offset = immediate.encoding_field_bit_offset
        if bit_offset is None:
            return None
        if immediate.bit_width <= 0 or immediate.bit_width > 64 or bit_offset < 0 or bit_offset + immediate.bit_width > 64:
            # validate_immediate_encoding owns the detailed range diagnostic.
            return 0
        return ((1 << immediate.bit_width) - 1) << bit_offset

    fixed_fields: set[int] = set()
    for field_value in descriptor.encoding_field_values:
        if field_value.encoding_field_id != 0:
            fixed_fields.add(field_value.encoding_field_id)
    for operand_index, operand in enumerate(descriptor.operands):
        if operand.encoding_field_id == 0:
            continue
        if operand.encoding_field_id in fixed_fields:
            raise ValueError(f"descriptor '{descriptor.key}' operand '{operand.field_name}' shares fixed encoding field id {operand.encoding_field_id}")
        for previous_index, previous_operand in enumerate(descriptor.operands[:operand_index]):
            if previous_operand.encoding_field_id != operand.encoding_field_id:
                continue
            if operands_may_share_encoding_field(
                descriptor,
                previous_index,
                operand_index,
            ):
                continue
            raise ValueError(
                f"descriptor '{descriptor.key}' operands '{previous_operand.field_name}' and '{operand.field_name}' share encoding field id {operand.encoding_field_id} without a tied constraint"
            )

    whole_fields = fixed_fields | {operand.encoding_field_id for operand in descriptor.operands if operand.encoding_field_id != 0}
    immediate_field_masks: dict[int, int | None] = {}
    for immediate in descriptor.immediates:
        mappings: list[tuple[int, int | None]] = []
        if immediate.encoding_field_id != 0:
            bit_mask = immediate_subfield_mask(immediate)
            mappings.append((immediate.encoding_field_id, bit_mask))
        mappings.extend((encoding_slice.encoding_field_id, None) for encoding_slice in immediate.encoding_slices)
        for field_id, bit_mask in mappings:
            if field_id in whole_fields:
                if bit_mask is not None:
                    raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' subfield shares encoding field id {field_id} with an operand or fixed value")
                continue
            if field_id not in immediate_field_masks:
                immediate_field_masks[field_id] = bit_mask
                continue
            previous_mask = immediate_field_masks[field_id]
            if previous_mask is None and bit_mask is None:
                continue
            if previous_mask is None or bit_mask is None or previous_mask & bit_mask:
                raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' subfield overlaps another immediate in encoding field id {field_id}")
            immediate_field_masks[field_id] = previous_mask | bit_mask


def validate_immediate_default(descriptor: Descriptor, immediate: Immediate, enum_domains: dict[str, EnumDomain]) -> None:
    if ImmediateFlag.DEFAULT_VALUE not in immediate.flags:
        if immediate.default_value != 0:
            raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' has a default value without the default-value flag")
        return
    match immediate.kind:
        case ImmediateKind.SIGNED:
            maximum = min(immediate.unsigned_max, (1 << 63) - 1)
            if immediate.default_value < immediate.signed_min or immediate.default_value > maximum:
                raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' default value is out of signed range")
        case ImmediateKind.UNSIGNED | ImmediateKind.ORDINAL:
            if immediate.default_value < 0 or immediate.default_value > immediate.unsigned_max:
                raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' default value is out of unsigned range")
        case ImmediateKind.ENUM:
            assert immediate.enum_domain is not None
            domain = enum_domains[immediate.enum_domain]
            if all(value.value != immediate.default_value for value in domain.values):
                raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' default value is not in enum domain '{domain.name}'")
            return
    if immediate.default_value % immediate.value_step:
        raise ValueError(f"descriptor '{descriptor.key}' immediate '{immediate.field_name}' default value is not a multiple of {immediate.value_step}")


def asm_form_mnemonic(descriptor: Descriptor, asm_form: AsmForm) -> str:
    mnemonic = descriptor.mnemonic if asm_form.mnemonic is None else asm_form.mnemonic
    if mnemonic is None:
        raise ValueError(f"descriptor '{descriptor.key}' asm form must specify a mnemonic because the descriptor has no default mnemonic")
    if mnemonic == "":
        raise ValueError(f"descriptor '{descriptor.key}' asm form specifies an empty mnemonic")
    if len(mnemonic.encode()) > 255:
        raise ValueError(f"descriptor '{descriptor.key}' asm mnemonic '{mnemonic}' exceeds 255 bytes")
    return mnemonic


def descriptor_packet_operand_indices(descriptor: Descriptor) -> tuple[int, ...]:
    return tuple(i for i, operand in enumerate(descriptor.operands) if operand_role_is_packet_input(operand.role))


def validate_storage_lease_name(value: str, description: str) -> None:
    if not value:
        raise ValueError(f"{description} must not be empty")
    if len(value.encode()) > 255:
        raise ValueError(f"{description} exceeds 255 bytes")


def validate_descriptor_storage_leases(
    descriptor: Descriptor,
    result_count: int,
) -> None:
    packet_operand_indices = descriptor_packet_operand_indices(descriptor)
    attachment_unit_counts: dict[tuple[StorageLeaseAttachment, int], int] = {}
    for result_index in range(result_count):
        attachment_unit_counts[(StorageLeaseAttachment.RESULT, result_index)] = descriptor.operands[result_index].unit_count
    for packet_index, descriptor_operand_index in enumerate(packet_operand_indices):
        attachment_unit_counts[(StorageLeaseAttachment.OPERAND, packet_index)] = descriptor.operands[descriptor_operand_index].unit_count
    for lease_index, lease in enumerate(descriptor.storage_leases):
        description = f"descriptor '{descriptor.key}' storage lease {lease_index}"
        validate_u16(lease.attachment_index, f"{description} attachment index")
        validate_u32(lease.unit_offset, f"{description} unit offset")
        validate_u32(lease.unit_count, f"{description} unit count")
        validate_u16(lease.release_class_id, f"{description} release class id")
        validate_u16(lease.release_action_id, f"{description} release action id")
        validate_u16(lease.release_reason_id, f"{description} release reason id")
        validate_storage_lease_name(lease.release_class_name, f"{description} release class name")
        validate_storage_lease_name(lease.release_action_name, f"{description} release action name")
        validate_storage_lease_name(lease.release_reason_name, f"{description} release reason name")
        if lease.unit_count == 0:
            raise ValueError(f"{description} has zero unit count")
        if lease.release_class_id == LOW_DESCRIPTOR_ENCODING_ID_NONE:
            raise ValueError(f"{description} has no release class id")
        if lease.release_action_id == 0:
            raise ValueError(f"{description} has zero release action id")
        if lease.release_reason_id == LOW_DESCRIPTOR_ENCODING_ID_NONE:
            raise ValueError(f"{description} has no release reason id")
        if StorageLeaseFlag.STARTS_AT_ISSUE not in lease.flags:
            raise ValueError(f"{description} must start at issue")
        if StorageLeaseFlag.RELEASE_BEFORE_BOUNDARY in lease.flags and StorageLeaseFlag.MAY_CARRY_ACROSS_BOUNDARY in lease.flags:
            raise ValueError(f"{description} cannot both release before and carry across a boundary")
        unit_count = attachment_unit_counts.get((lease.attachment, lease.attachment_index))
        if unit_count is None:
            raise ValueError(f"{description} references {lease.attachment.name.lower()} {lease.attachment_index}, which is not attached to the packet")
        if lease.unit_offset > unit_count or lease.unit_count > unit_count - lease.unit_offset:
            raise ValueError(f"{description} unit range [{lease.unit_offset}, {lease.unit_offset + lease.unit_count}) exceeds attached value unit count {unit_count}")


def immediate_accepts_i64_assignment(immediate: Immediate) -> bool:
    return immediate.kind in (
        ImmediateKind.SIGNED,
        ImmediateKind.UNSIGNED,
        ImmediateKind.ORDINAL,
        ImmediateKind.ENUM,
    )


def immediate_accepts_i64_arithmetic(immediate: Immediate) -> bool:
    return immediate.kind in (
        ImmediateKind.SIGNED,
        ImmediateKind.UNSIGNED,
        ImmediateKind.ORDINAL,
    )


def validate_unique_asm_fields(descriptor: Descriptor, asm_form: AsmForm, mnemonic: str) -> None:
    seen_fields: set[str] = set()
    operand_fields = asm_form.operands
    if asm_form.operand_segments:
        operand_fields = tuple(field_name for segment in asm_form.operand_segments for field_name in segment.operands)
    for field_name in (
        *asm_form.results,
        *operand_fields,
        *(immediate.field_name for immediate in asm_form.immediates),
    ):
        if field_name in seen_fields:
            raise ValueError(f"descriptor '{descriptor.key}' asm form '{mnemonic}' references field '{field_name}' more than once")
        seen_fields.add(field_name)


def validate_enum_domain(domain: EnumDomain) -> tuple[EnumValue, ...]:
    if not domain.values:
        raise ValueError(f"enum domain '{domain.name}' has no values")
    by_token: dict[str, EnumValue] = {}
    for value in domain.values:
        if value.token in by_token:
            raise ValueError(f"enum domain '{domain.name}' repeats token '{value.token}'")
        by_token[value.token] = value
        if value.value < -(1 << 63) or value.value > (1 << 63) - 1:
            raise ValueError(f"enum domain '{domain.name}' token '{value.token}' value does not fit i64")
    return tuple(sorted(domain.values, key=lambda value: value.token))
