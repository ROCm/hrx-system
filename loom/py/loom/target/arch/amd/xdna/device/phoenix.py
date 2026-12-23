# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Phoenix (NPU1/AIE2) XDNA deployment profile."""

from __future__ import annotations

from loom.target.arch.amd.xdna.array.model import Provenance
from loom.target.arch.amd.xdna.array.npu1 import NPU1_ARRAY_FAMILY
from loom.target.arch.amd.xdna.device.model import (
    DeviceLimits,
    DeviceProfile,
    DmaAddressFacts,
    ExecutionCapability,
    FirmwareProtocol,
    PciIdentity,
    RawArrayGeometry,
    validate_device_profile,
)

# Source pins supporting the Phoenix profile facts.
XDNA_DRIVER_SOURCE_COMMIT = "cf4d4a4078fc179c585b11baeb2fc028a28e5be3"
AIE_RT_SOURCE_COMMIT = "9d399e9f7535c6fff5c8ee2f6696a8ee1d4c00d3"
MLIR_AIE_SOURCE_COMMIT = "2218e863a762bef0359576eb582428036e805914"

# ASCII `AIE2`, followed by the common Phoenix transaction profile revision.
# This matches IREE_XDNA_ELF_PROFILE_AIE2 in the shared executable schema.
PHOENIX_PROFILE_ID = 0x4149453200000001

# ASCII `NPU1`, followed by firmware protocol 5.8. This matches
# IREE_XDNA_ELF_ABI_NPU1_TRANSACTION_0_1 in the shared executable schema.
PHOENIX_FIRMWARE_ABI_ID = 0x4E50553100050008

PHOENIX_TARGET_ID = "amd.xdna.phoenix.1502_00"

PHOENIX_PROFILE = DeviceProfile(
    key=PHOENIX_TARGET_ID,
    revision=1,
    identity=PHOENIX_PROFILE_ID,
    display_name="NPU Phoenix",
    pci=PciIdentity(vendor_id=0x1022, device_id=0x1502, revision=0x00),
    array_family=NPU1_ARRAY_FAMILY,
    physical_column_origin=1,
    available_column_mask=0xF,
    minimum_partition_column_count=1,
    firmware=FirmwareProtocol(
        identity=PHOENIX_FIRMWARE_ABI_ID,
        minimum_major=5,
        minimum_minor=8,
        transaction_device_generation=3,
        transaction_format_major=0,
        transaction_format_minor=1,
    ),
    limits=DeviceLimits(
        minimum_device_memory_alignment=32 * 1024,
        instruction_address_alignment=32 * 1024,
        hardware_context_limit=6,
        context_limit=32,
        temporal_contexts_only=True,
        instruction_byte_length_granularity=4,
    ),
    provenance=(
        Provenance.AIE_RT
        | Provenance.MLIR_AIE
        | Provenance.XDNA_DRIVER
        | Provenance.HARDWARE
    ),
    execution_capabilities=ExecutionCapability.TRANSACTION_INTERPRETER_V1,
    firmware_heap_byte_length=64 * 1024 * 1024,
    dma=DmaAddressFacts(byte_offset=0x80000000, address_bit_count=48),
    # Raw firmware metadata reports physical columns 0..4; compiler placement
    # uses physical columns 1..4. Canonical transaction headers use the raw
    # five-column metadata; firmware also accepts four (ws-31b).
    raw_geometry=RawArrayGeometry(
        column_origin=0,
        column_count=5,
        column_mask=0x1F,
        row_count=6,
        memory_row_count=1,
        transaction_header_column_count=5,
    ),
)

PHOENIX_PROFILE_SELECTORS = (
    "core",
    PHOENIX_TARGET_ID,
    *(f"{PHOENIX_TARGET_ID}:{columns}x6" for columns in range(1, 5)),
)

validate_device_profile(PHOENIX_PROFILE)
