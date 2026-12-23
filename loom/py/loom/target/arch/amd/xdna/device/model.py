# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Validated deployment-profile source schema."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag

from loom.target.arch.amd.xdna.array.model import (
    Architecture,
    ArrayFamily,
    Provenance,
    TileKind,
    validate_array_family,
)


class ExecutionCapability(IntFlag):
    """Target-native execution services available for a deployment profile."""

    TRANSACTION_INTERPRETER_V1 = 1 << 0
    ELF_INSTRUCTIONS = 1 << 1
    CONTROLLER = 1 << 2


@dataclass(frozen=True, slots=True)
class DmaAddressFacts:
    """Native DRAM address interpretation for direct shim DMA descriptors."""

    byte_offset: int
    address_bit_count: int


@dataclass(frozen=True, slots=True)
class RawArrayGeometry:
    """Firmware-reported physical array geometry and transaction header policy."""

    column_origin: int
    column_count: int
    column_mask: int
    row_count: int
    memory_row_count: int
    transaction_header_column_count: int


@dataclass(frozen=True, slots=True)
class PciIdentity:
    """Exact PCI identity selecting one deployment profile."""

    vendor_id: int
    device_id: int
    revision: int


@dataclass(frozen=True, slots=True)
class FirmwareProtocol:
    """Firmware-facing configuration protocol selected by the profile."""

    identity: int
    minimum_major: int
    minimum_minor: int
    transaction_device_generation: int
    transaction_format_major: int = 0
    transaction_format_minor: int = 1


@dataclass(frozen=True, slots=True)
class DeviceLimits:
    """Driver-visible resource limits outside individual array tiles."""

    minimum_device_memory_alignment: int
    instruction_address_alignment: int
    hardware_context_limit: int
    context_limit: int
    temporal_contexts_only: bool
    instruction_byte_length_granularity: int = 4


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Complete reproducible deployment profile selected by device identity."""

    key: str
    revision: int
    identity: int
    display_name: str
    pci: PciIdentity
    array_family: ArrayFamily
    physical_column_origin: int
    available_column_mask: int
    minimum_partition_column_count: int
    firmware: FirmwareProtocol
    limits: DeviceLimits
    provenance: Provenance
    # Target-native execution services available for this endpoint identity.
    execution_capabilities: ExecutionCapability = (
        ExecutionCapability.TRANSACTION_INTERPRETER_V1
        | ExecutionCapability.ELF_INSTRUCTIONS
    )
    # Firmware heap extent in bytes.
    firmware_heap_byte_length: int = 64 * 1024 * 1024
    # Native DRAM address interpretation for direct shim DMA descriptors.
    dma: DmaAddressFacts = DmaAddressFacts(0x80000000, 48)
    # Raw firmware-reported geometry, when it differs from placeable columns.
    raw_geometry: RawArrayGeometry | None = None


def resolved_raw_geometry(profile: DeviceProfile) -> RawArrayGeometry:
    """Returns the profile's explicit or family-derived raw array geometry."""
    if profile.raw_geometry is not None:
        return profile.raw_geometry
    family = profile.array_family
    memory_rows = sum(
        tile.row_count for tile in family.tiles if tile.kind is TileKind.MEMORY
    )
    return RawArrayGeometry(
        column_origin=0,
        column_count=family.column_count,
        column_mask=(1 << family.column_count) - 1,
        row_count=family.row_count,
        memory_row_count=memory_rows,
        transaction_header_column_count=family.column_count,
    )


def validate_device_profile(profile: DeviceProfile) -> None:
    """Validates one immutable deployment profile and its selected family."""
    validate_array_family(profile.array_family)
    if (
        not profile.key
        or not profile.display_name
        or profile.revision <= 0
        or profile.identity <= 0
        or profile.identity > 0xFFFFFFFFFFFFFFFF
    ):
        raise ValueError("device-profile identity is incomplete")
    if profile.pci.vendor_id <= 0 or profile.pci.vendor_id > 0xFFFF:
        raise ValueError(f"{profile.key}: invalid PCI vendor ID")
    if profile.pci.device_id <= 0 or profile.pci.device_id > 0xFFFF:
        raise ValueError(f"{profile.key}: invalid PCI device ID")
    if profile.pci.revision < 0 or profile.pci.revision > 0xFF:
        raise ValueError(f"{profile.key}: invalid PCI revision")
    if profile.physical_column_origin < 0 or profile.physical_column_origin > 0xFFFF:
        raise ValueError(f"{profile.key}: invalid physical column origin")
    column_count = profile.array_family.column_count
    if profile.physical_column_origin + column_count > 1 << 16:
        raise ValueError(f"{profile.key}: physical columns overflow coordinates")
    if profile.physical_column_origin != profile.array_family.physical_column_origin:
        raise ValueError(
            f"{profile.key}: profile physical column origin disagrees with array family"
        )
    if column_count > 64:
        raise ValueError(f"{profile.key}: column mask exceeds 64 bits")
    known_column_mask = (1 << column_count) - 1
    if (
        profile.available_column_mask <= 0
        or profile.available_column_mask & ~known_column_mask
    ):
        raise ValueError(f"{profile.key}: invalid available-column mask")
    if not 0 < profile.minimum_partition_column_count <= column_count:
        raise ValueError(f"{profile.key}: invalid minimum partition width")
    if profile.available_column_mask != known_column_mask:
        raise ValueError(f"{profile.key}: initial profile requires contiguous columns")
    firmware = profile.firmware
    if (
        firmware.identity <= 0
        or firmware.identity > 0xFFFFFFFFFFFFFFFF
        or firmware.minimum_major <= 0
        or firmware.minimum_minor < 0
        or firmware.transaction_device_generation <= 0
        or firmware.transaction_format_major < 0
        or firmware.transaction_format_minor < 0
    ):
        raise ValueError(f"{profile.key}: invalid firmware protocol")
    limits = profile.limits
    if (
        limits.minimum_device_memory_alignment <= 0
        or limits.minimum_device_memory_alignment
        & (limits.minimum_device_memory_alignment - 1)
        or limits.instruction_address_alignment <= 0
        or limits.instruction_address_alignment
        & (limits.instruction_address_alignment - 1)
        or limits.instruction_byte_length_granularity <= 0
        or limits.instruction_byte_length_granularity
        & (limits.instruction_byte_length_granularity - 1)
        or limits.hardware_context_limit <= 0
        or limits.context_limit < limits.hardware_context_limit
    ):
        raise ValueError(f"{profile.key}: invalid device limits")
    known_capabilities = (
        ExecutionCapability.TRANSACTION_INTERPRETER_V1
        | ExecutionCapability.ELF_INSTRUCTIONS
        | ExecutionCapability.CONTROLLER
    )
    capabilities = ExecutionCapability(profile.execution_capabilities)
    if not capabilities or capabilities & ~known_capabilities:
        raise ValueError(f"{profile.key}: invalid execution capabilities")
    if (
        profile.array_family.architecture is Architecture.AIE2
        and capabilities != ExecutionCapability.TRANSACTION_INTERPRETER_V1
    ):
        raise ValueError(
            f"{profile.key}: AIE2 profile requires transaction interpreter v1 only"
        )
    if (
        profile.firmware_heap_byte_length <= 0
        or profile.firmware_heap_byte_length > 0xFFFFFFFF
    ):
        raise ValueError(f"{profile.key}: invalid firmware heap extent")
    if (
        profile.dma.byte_offset < 0
        or profile.dma.byte_offset > 0xFFFFFFFF
        or not 1 <= profile.dma.address_bit_count <= 64
    ):
        raise ValueError(f"{profile.key}: invalid DMA address facts")
    raw = resolved_raw_geometry(profile)
    if (
        raw.column_origin < 0
        or raw.column_count < column_count
        or raw.column_origin > profile.physical_column_origin
        or raw.column_count > 64
        or raw.column_mask != (1 << raw.column_count) - 1
        or raw.row_count != profile.array_family.row_count
        or raw.memory_row_count <= 0
        or raw.transaction_header_column_count <= 0
        or raw.transaction_header_column_count > raw.column_count
    ):
        raise ValueError(f"{profile.key}: invalid raw array geometry")
    required_provenance = Provenance.XDNA_DRIVER | Provenance.HARDWARE
    if profile.provenance & required_provenance != required_provenance:
        raise ValueError(f"{profile.key}: profile provenance is incomplete")


def profiles_for_architecture(
    profiles: tuple[DeviceProfile, ...], architecture: Architecture
) -> tuple[DeviceProfile, ...]:
    """Returns deployment profiles bound to |architecture| in declaration order."""
    return tuple(
        profile
        for profile in profiles
        if profile.array_family.architecture is architecture
    )


def resolve_pci_profile(
    profiles: tuple[DeviceProfile, ...],
    vendor_id: int,
    device_id: int,
    revision: int,
) -> DeviceProfile:
    """Resolves one exact PCI identity or fails without a fallback profile."""
    matches = tuple(
        profile
        for profile in profiles
        if profile.pci == PciIdentity(vendor_id, device_id, revision)
    )
    if len(matches) != 1:
        raise ValueError(
            f"unsupported XDNA PCI identity {vendor_id:04x}:{device_id:04x} "
            f"revision {revision:02x}"
        )
    return matches[0]
