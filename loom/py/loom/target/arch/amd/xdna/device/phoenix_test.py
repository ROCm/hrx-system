# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

from __future__ import annotations

from dataclasses import replace

import pytest

from loom.target.arch.amd.xdna.array.model import Architecture, Provenance
from loom.target.arch.amd.xdna.array.npu1 import NPU1_ARRAY_FAMILY
from loom.target.arch.amd.xdna.device.model import (
    DmaAddressFacts,
    ExecutionCapability,
    RawArrayGeometry,
    profiles_for_architecture,
    resolve_pci_profile,
    resolved_raw_geometry,
    validate_device_profile,
)
from loom.target.arch.amd.xdna.device.phoenix import (
    PHOENIX_FIRMWARE_ABI_ID,
    PHOENIX_PROFILE,
    PHOENIX_PROFILE_ID,
    PHOENIX_PROFILE_SELECTORS,
    PHOENIX_TARGET_ID,
)
from loom.target.arch.amd.xdna.device.profiles import DEVICE_PROFILES
from loom.target.arch.amd.xdna.device.strix import DEVICE_PROFILES as STRIX_PROFILES


def test_phoenix_profile_matches_hardware_and_runtime_contract() -> None:
    profile = PHOENIX_PROFILE

    assert profile.key == PHOENIX_TARGET_ID == "amd.xdna.phoenix.1502_00"
    assert profile.display_name == "NPU Phoenix"
    assert profile.revision == 1
    assert profile.identity == PHOENIX_PROFILE_ID == 0x4149453200000001
    assert (profile.pci.vendor_id, profile.pci.device_id, profile.pci.revision) == (
        0x1022,
        0x1502,
        0x00,
    )
    assert profile.array_family is NPU1_ARRAY_FAMILY
    assert profile.array_family.architecture is Architecture.AIE2
    assert profile.array_family.column_count == 4
    assert profile.array_family.row_count == 6
    assert profile.array_family.column_shift == 25
    assert profile.array_family.row_shift == 20
    assert profile.physical_column_origin == 1
    assert profile.available_column_mask == 0xF
    assert profile.minimum_partition_column_count == 1

    firmware = profile.firmware
    assert firmware.identity == PHOENIX_FIRMWARE_ABI_ID == 0x4E50553100050008
    assert (firmware.minimum_major, firmware.minimum_minor) == (5, 8)
    assert firmware.transaction_device_generation == 3
    assert (firmware.transaction_format_major, firmware.transaction_format_minor) == (
        0,
        1,
    )
    assert profile.execution_capabilities == (
        ExecutionCapability.TRANSACTION_INTERPRETER_V1
    )
    assert not (
        profile.execution_capabilities
        & (ExecutionCapability.ELF_INSTRUCTIONS | ExecutionCapability.CONTROLLER)
    )
    assert profile.firmware_heap_byte_length == 64 * 1024 * 1024
    assert profile.dma == DmaAddressFacts(0x80000000, 48)

    limits = profile.limits
    assert limits.minimum_device_memory_alignment == 32 * 1024
    assert limits.instruction_address_alignment == 32 * 1024
    assert limits.instruction_byte_length_granularity == 4
    assert limits.hardware_context_limit == 6
    assert limits.context_limit == 32
    assert limits.temporal_contexts_only

    raw = resolved_raw_geometry(profile)
    assert raw == RawArrayGeometry(
        column_origin=0,
        column_count=5,
        column_mask=0x1F,
        row_count=6,
        memory_row_count=1,
        transaction_header_column_count=5,
    )
    assert (
        profile.provenance
        & (
            Provenance.AIE_RT
            | Provenance.MLIR_AIE
            | Provenance.XDNA_DRIVER
            | Provenance.HARDWARE
        )
        == profile.provenance
    )


def test_phoenix_profile_rejects_array_family_origin_mismatch() -> None:
    with pytest.raises(ValueError, match="disagrees with array family"):
        validate_device_profile(replace(PHOENIX_PROFILE, physical_column_origin=0))


def test_phoenix_selectors_follow_profile_generator_convention() -> None:
    assert PHOENIX_PROFILE_SELECTORS == (
        "core",
        "amd.xdna.phoenix.1502_00",
        "amd.xdna.phoenix.1502_00:1x6",
        "amd.xdna.phoenix.1502_00:2x6",
        "amd.xdna.phoenix.1502_00:3x6",
        "amd.xdna.phoenix.1502_00:4x6",
    )


def test_combined_profiles_preserve_strix_rows_and_resolve_phoenix() -> None:
    assert DEVICE_PROFILES[: len(STRIX_PROFILES)] == STRIX_PROFILES
    assert DEVICE_PROFILES[-1] is PHOENIX_PROFILE
    assert len({profile.key for profile in DEVICE_PROFILES}) == len(DEVICE_PROFILES)
    assert PHOENIX_PROFILE.identity not in {
        profile.identity for profile in STRIX_PROFILES
    }
    assert profiles_for_architecture(DEVICE_PROFILES, Architecture.AIE2P) == (
        STRIX_PROFILES
    )
    assert profiles_for_architecture(DEVICE_PROFILES, Architecture.AIE2) == (
        PHOENIX_PROFILE,
    )
    assert resolve_pci_profile(DEVICE_PROFILES, 0x1022, 0x1502, 0x00) is PHOENIX_PROFILE
    with pytest.raises(ValueError, match="unsupported XDNA PCI identity"):
        resolve_pci_profile(DEVICE_PROFILES, 0x1022, 0x1502, 0x01)


@pytest.mark.parametrize(
    "profile",
    [
        replace(
            PHOENIX_PROFILE,
            execution_capabilities=(
                ExecutionCapability.TRANSACTION_INTERPRETER_V1
                | ExecutionCapability.ELF_INSTRUCTIONS
            ),
        ),
        replace(PHOENIX_PROFILE, execution_capabilities=0),
        replace(PHOENIX_PROFILE, execution_capabilities=1 << 7),
        replace(PHOENIX_PROFILE, firmware_heap_byte_length=0),
        replace(PHOENIX_PROFILE, dma=DmaAddressFacts(0x80000000, 0)),
        replace(PHOENIX_PROFILE, dma=DmaAddressFacts(0x80000000, 65)),
        replace(
            PHOENIX_PROFILE,
            limits=replace(
                PHOENIX_PROFILE.limits,
                instruction_byte_length_granularity=3,
            ),
        ),
        replace(
            PHOENIX_PROFILE,
            raw_geometry=replace(
                PHOENIX_PROFILE.raw_geometry,
                column_count=4,
            ),
        ),
        replace(
            PHOENIX_PROFILE,
            raw_geometry=replace(
                PHOENIX_PROFILE.raw_geometry,
                column_mask=0x0F,
            ),
        ),
        replace(
            PHOENIX_PROFILE,
            raw_geometry=replace(
                PHOENIX_PROFILE.raw_geometry,
                transaction_header_column_count=6,
            ),
        ),
        replace(
            PHOENIX_PROFILE,
            raw_geometry=replace(
                PHOENIX_PROFILE.raw_geometry,
                column_origin=2,
            ),
        ),
    ],
)
def test_invalid_phoenix_profile_fields_are_rejected(profile) -> None:
    with pytest.raises(ValueError, match=r"invalid|requires"):
        validate_device_profile(profile)
