# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared target-family selection for AMDGPU descriptor-derived tables."""

from __future__ import annotations

from dataclasses import dataclass

from loom.target.arch.amdgpu.descriptors import (
    amdgpu_core_descriptor_set_instruction_names_by_isa_key,
)
from loom.target.arch.amdgpu.target_info import (
    AMDGPU_DESCRIPTOR_SET_INFOS,
    AmdgpuDescriptorSetInfo,
    amdgpu_descriptor_set_info_by_generator_target,
    amdgpu_descriptor_set_storage_info_by_generator_target,
    amdgpu_descriptor_set_supported_target_contract_keys,
    amdgpu_descriptor_set_view_infos_by_storage_generator_target,
)

# Instructions synthesized after allocation. Use the same list for ISA fact
# retention, cross-profile encoding verification, and native table emission.
AMDGPU_STRUCTURAL_OPCODES = (
    ("S_MOV_B32", "ENC_SOP1", None),
    ("S_MOV_B64", "ENC_SOP1", None),
    ("S_BREV_B32", "ENC_SOP1", None),
    ("S_BREV_B64", "ENC_SOP1", None),
    ("S_XOR_B32", "ENC_SOP2", None),
    ("S_CMP_EQ_U32", "ENC_SOPC", None),
    ("S_GETPC_B64", "ENC_SOP1", None),
    ("S_SWAPPC_B64", "ENC_SOP1", None),
    ("S_SETPC_B64", "ENC_SOP1", None),
    ("S_ADD_U32", "ENC_SOP2", None),
    ("S_ADDC_U32", "ENC_SOP2", None),
    ("V_MOV_B32", "ENC_VOP1", "default"),
    ("V_SWAP_B32", "ENC_VOP1", "default"),
    ("V_NOP", "ENC_VOP1", "default"),
)


@dataclass(frozen=True, slots=True)
class AmdgpuTargetTableFamily:
    """One storage descriptor set and every view backed by its tables."""

    storage_info: AmdgpuDescriptorSetInfo
    view_infos: tuple[AmdgpuDescriptorSetInfo, ...]
    representation_infos: tuple[AmdgpuDescriptorSetInfo, ...] = ()

    @property
    def descriptor_view_infos(self) -> tuple[AmdgpuDescriptorSetInfo, ...]:
        return (*self.view_infos, *self.representation_infos)

    @property
    def descriptor_set_infos(self) -> tuple[AmdgpuDescriptorSetInfo, ...]:
        return (self.storage_info, *self.descriptor_view_infos)

    @property
    def generator_targets(self) -> tuple[str, ...]:
        return tuple(info.generator_target for info in self.descriptor_set_infos)


def amdgpu_target_table_family(
    storage_generator_target: str,
) -> AmdgpuTargetTableFamily:
    """Resolves one independently selectable storage-target family."""

    descriptor_set_info = amdgpu_descriptor_set_info_by_generator_target(storage_generator_target)
    storage_info = amdgpu_descriptor_set_storage_info_by_generator_target(storage_generator_target)
    if storage_info != descriptor_set_info:
        raise ValueError(f"AMDGPU table target {storage_generator_target} is a view of storage target {storage_info.generator_target}")
    view_infos = amdgpu_descriptor_set_view_infos_by_storage_generator_target(storage_generator_target)
    family_contract_keys = {storage_info.key, *(info.key for info in view_infos)}
    existing_generator_targets = {
        storage_info.generator_target,
        *(info.generator_target for info in view_infos),
    }
    representation_infos = tuple(
        sorted(
            (
                info
                for info in AMDGPU_DESCRIPTOR_SET_INFOS
                if info.member_generator_targets
                and info.generator_target not in existing_generator_targets
                and family_contract_keys.intersection(amdgpu_descriptor_set_supported_target_contract_keys(info))
            ),
            key=lambda info: info.key,
        )
    )
    return AmdgpuTargetTableFamily(
        storage_info=storage_info,
        view_infos=view_infos,
        representation_infos=representation_infos,
    )


def amdgpu_target_table_instruction_names_by_isa_key(
    family: AmdgpuTargetTableFamily,
) -> dict[str, set[str]]:
    """Returns the instruction facts needed by every target-table product."""

    instruction_names_by_isa_key = {isa_key: set(instruction_names) for isa_key, instruction_names in amdgpu_core_descriptor_set_instruction_names_by_isa_key(family.descriptor_set_infos).items()}
    for instruction_names in instruction_names_by_isa_key.values():
        instruction_names.update(name for name, _, _ in AMDGPU_STRUCTURAL_OPCODES)
    return instruction_names_by_isa_key
