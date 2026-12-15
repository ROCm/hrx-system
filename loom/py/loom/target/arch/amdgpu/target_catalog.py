# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compiler-owned AMDGPU artifact target catalog.

The catalog defines the target keys, backend processors, generic code-object
compatibility, target-ID features, and physical revision mappings
understood by the Loom compiler. Build tooling and the runtime AMDGPU driver
own independent catalogs for their narrower concerns. Provider negotiation
joins those catalogs through opaque artifact keys; no consumer imports or
compares another subsystem's catalog.
"""

from __future__ import annotations

from dataclasses import dataclass

from loom.target.arch.amdgpu import processor_data


@dataclass(frozen=True, slots=True)
class AmdgpuGenericCodeObjectInfo:
    """Identity and qualification facts for one generic code-object target."""

    processor: str
    current_version: int
    target_id_features: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AmdgpuExactTargetInfo:
    """Identity, compatibility, and qualification facts for an exact target."""

    exact_processor: str
    code_object_processor: str
    generic_introduction_version: int
    target_id_features: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AmdgpuPhysicalTargetInfo:
    """Maps one physical processor revision to a canonical compiler target."""

    processor: str
    asic_revision: int
    target: str


TARGET_ID_FEATURE_SRAMECC = "sramecc"
TARGET_ID_FEATURE_XNACK = "xnack"
AMDGPU_TARGET_ID_FEATURE_ORDER = (
    TARGET_ID_FEATURE_SRAMECC,
    TARGET_ID_FEATURE_XNACK,
)


# The maintenance generator validates compatibility and revision ownership.
# Keeping the published data local lets the compiler ship independently of HAL.
AMDGPU_GENERIC_CODE_OBJECT_INFOS = tuple(
    AmdgpuGenericCodeObjectInfo(name, version, features)
    for name, _, version, features in processor_data.GENERIC_PROCESSORS
)
AMDGPU_EXACT_TARGET_INFOS = tuple(
    AmdgpuExactTargetInfo(name, code_object, version, features)
    for name, _, code_object, version, features in processor_data.EXACT_PROCESSORS
)
AMDGPU_PHYSICAL_TARGET_INFOS = tuple(
    AmdgpuPhysicalTargetInfo(*row) for row in processor_data.PHYSICAL_TARGETS
)
ELF_MACHINES = {
    **processor_data.OTHER_ELF_MACHINES,
    **{name: machine for name, machine, *_ in processor_data.EXACT_PROCESSORS},
    **{name: machine for name, machine, *_ in processor_data.GENERIC_PROCESSORS},
}

_GENERIC_VERSIONS = {
    info.processor: info.current_version for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS
}
_FEATURES = {
    **{
        info.exact_processor: info.target_id_features
        for info in AMDGPU_EXACT_TARGET_INFOS
    },
    **{
        info.processor: info.target_id_features
        for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS
    },
}


def generic_code_object_current_version(processor: str) -> int:
    return _GENERIC_VERSIONS[processor]


def target_processor(target: str) -> str | None:
    return target if target in _FEATURES else None


def target_id_features_for_processor(processor: str) -> tuple[str, ...]:
    return _FEATURES.get(processor, ())
