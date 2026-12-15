# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Canonical AMDGPU target identity and code-object compatibility facts.

LLVM generic code objects carry a version in the high byte of ELF ``e_flags``.
Each exact processor in a generic family records the first generic version that
can execute on it. A generic code object is compatible with that processor when
its emitted version is greater than or equal to the processor's introduction
version. Target-ID feature support and physical target resolution are shared by
build tools, HAL, and compilers.

This module is deliberately independent of Loom and the runtime generators so
all consumers share the same identity facts without an import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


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
    """Maps one physical processor revision to its canonical target."""

    processor: str
    asic_revision: int
    target: str


@dataclass(frozen=True, slots=True)
class AmdgpuDeviceBinaryTarget:
    """One derived builtin device-library artifact target."""

    name: str
    processor: str


TARGET_ID_FEATURE_SRAMECC = "sramecc"
TARGET_ID_FEATURE_XNACK = "xnack"
AMDGPU_TARGET_ID_FEATURE_ORDER = (
    TARGET_ID_FEATURE_SRAMECC,
    TARGET_ID_FEATURE_XNACK,
)


@dataclass(frozen=True, slots=True)
class ExactProfile:
    """Generic compatibility, ISA family, and public build selector tags."""

    generic: str | None
    introduction_version: int
    architecture: str
    group: str
    product: str
    features: tuple[str, ...] = ()


XNACK = (TARGET_ID_FEATURE_XNACK,)
ECC_XNACK = (TARGET_ID_FEATURE_SRAMECC, TARGET_ID_FEATURE_XNACK)

# The build product tags and the native instruction family are independent.
# A GFX12.5 processor is wave32 CDNA and belongs to the dgpu-all selector.
GFX9 = ExactProfile("gfx9-generic", 1, "gcn", "", "dgpu", XNACK)
GFX9_APU = ExactProfile("gfx9-generic", 1, "gcn", "", "igpu", XNACK)
GFX9_ECC = ExactProfile("gfx9-generic", 1, "gcn", "", "dgpu", ECC_XNACK)
GFX9_EXACT = ExactProfile(None, 0, "cdna", "", "dcgpu", ECC_XNACK)
GFX94X = ExactProfile("gfx9-4-generic", 1, "cdna", "gfx94X", "dcgpu", ECC_XNACK)
GFX950 = ExactProfile("gfx9-4-generic", 1, "cdna", "", "dcgpu", ECC_XNACK)
GFX101X = ExactProfile("gfx10-1-generic", 1, "rdna", "gfx101X", "dgpu", XNACK)
GFX103X = ExactProfile("gfx10-3-generic", 1, "rdna", "gfx103X", "dgpu")
GFX103X_APU = ExactProfile("gfx10-3-generic", 1, "rdna", "gfx103X", "igpu")
GFX110X = ExactProfile("gfx11-generic", 1, "rdna", "gfx110X", "dgpu")
GFX110X_APU = ExactProfile("gfx11-generic", 1, "rdna", "gfx110X", "igpu")
GFX115X = ExactProfile("gfx11-generic", 1, "rdna", "gfx115X", "igpu")
GFX117X = ExactProfile(None, 0, "rdna", "gfx117X", "")
GFX120X = ExactProfile("gfx12-generic", 1, "rdna", "gfx120X", "dgpu")
GFX125X = ExactProfile("gfx12-5-generic", 1, "cdna", "gfx125X", "dgpu")
GFX1250_A0 = ExactProfile(None, 0, "cdna", "gfx125X", "dgpu")

# Exact processor, ELF machine, and compatibility profile in selector order.
# Generic membership is explicit. A shared numeric prefix need not imply
# binary compatibility, even between two revisions of the same processor.
EXACT_PROCESSORS = (
    ("gfx900", 0x02C, GFX9),
    ("gfx902", 0x02D, GFX9),
    ("gfx904", 0x02E, GFX9),
    ("gfx90c", 0x032, GFX9_APU),
    ("gfx906", 0x02F, GFX9_ECC),
    ("gfx908", 0x030, GFX9_EXACT),
    ("gfx909", 0x031, GFX9),
    ("gfx90a", 0x03F, GFX9_EXACT),
    ("gfx940", 0x040, GFX94X),
    ("gfx941", 0x04B, GFX94X),
    ("gfx942", 0x04C, GFX94X),
    ("gfx950", 0x04F, GFX950),
    ("gfx1010", 0x033, GFX101X),
    ("gfx1011", 0x034, GFX101X),
    ("gfx1012", 0x035, GFX101X),
    ("gfx1013", 0x042, GFX101X),
    ("gfx1030", 0x036, GFX103X),
    ("gfx1031", 0x037, GFX103X),
    ("gfx1032", 0x038, GFX103X),
    ("gfx1033", 0x039, GFX103X_APU),
    ("gfx1034", 0x03E, GFX103X),
    ("gfx1035", 0x03D, GFX103X_APU),
    ("gfx1036", 0x045, GFX103X_APU),
    ("gfx1100", 0x041, GFX110X),
    ("gfx1101", 0x046, GFX110X),
    ("gfx1102", 0x047, GFX110X),
    ("gfx1103", 0x044, GFX110X_APU),
    ("gfx1150", 0x043, GFX115X),
    ("gfx1151", 0x04A, GFX115X),
    ("gfx1152", 0x055, GFX115X),
    ("gfx1153", 0x058, GFX115X),
    ("gfx1154", 0x057, GFX115X),
    ("gfx1170", 0x05D, GFX117X),
    ("gfx1171", 0x05E, GFX117X),
    ("gfx1172", 0x05C, GFX117X),
    ("gfx1200", 0x048, GFX120X),
    ("gfx1201", 0x04E, GFX120X),
    ("gfx1250", 0x049, GFX125X),
    ("gfx1250-strict", 0x0EB, GFX1250_A0),
    ("gfx1251", 0x05A, GFX125X),
)

# Generic processor, ELF machine, current ABI version, and target-ID features.
GENERIC_PROCESSORS = (
    ("gfx9-generic", 0x051, 1, ECC_XNACK),
    ("gfx9-4-generic", 0x05F, 1, ECC_XNACK),
    ("gfx10-1-generic", 0x052, 1, XNACK),
    ("gfx10-3-generic", 0x053, 1, ()),
    ("gfx11-generic", 0x054, 1, ()),
    ("gfx12-generic", 0x059, 1, ()),
    ("gfx12-5-generic", 0x05B, 1, ()),
)

# The loader also recognizes these machines. They have no build selector.
DECODE_ONLY_PROCESSORS = (
    ("gfx600", 0x020, ()),
    ("gfx601", 0x021, ()),
    ("gfx602", 0x03A, ()),
    ("gfx700", 0x022, ()),
    ("gfx701", 0x023, ()),
    ("gfx702", 0x024, ()),
    ("gfx703", 0x025, ()),
    ("gfx704", 0x026, ()),
    ("gfx705", 0x03B, ()),
    ("gfx801", 0x028, XNACK),
    ("gfx802", 0x029, ()),
    ("gfx803", 0x02A, ()),
    ("gfx805", 0x03C, ()),
    ("gfx810", 0x02B, XNACK),
    ("gfx1310", 0x050, ()),
    ("gfx11-7-generic", 0x062, ()),
)

AMDGPU_GENERIC_CODE_OBJECT_INFOS = tuple(
    AmdgpuGenericCodeObjectInfo(name, version, features)
    for name, _, version, features in GENERIC_PROCESSORS
)
AMDGPU_EXACT_TARGET_INFOS = tuple(
    AmdgpuExactTargetInfo(
        name, profile.generic or name, profile.introduction_version, profile.features
    )
    for name, _, profile in EXACT_PROCESSORS
)

# Physical discovery resolves directly to a canonical target. Processors absent
# from this table ignore their reported ASIC revision because the revision does
# not participate in their target identity.
AMDGPU_PHYSICAL_TARGET_INFOS = (
    AmdgpuPhysicalTargetInfo(
        processor="gfx1250",
        asic_revision=0,
        target="gfx1250-strict",
    ),
    AmdgpuPhysicalTargetInfo(
        processor="gfx1250",
        asic_revision=1,
        target="gfx1250",
    ),
)


def generic_code_object_current_version(processor: str) -> int:
    for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS:
        if info.processor == processor:
            return info.current_version
    raise ValueError(f"unknown AMDGPU generic code-object processor: {processor}")


def exact_target_info(processor: str) -> AmdgpuExactTargetInfo | None:
    for info in AMDGPU_EXACT_TARGET_INFOS:
        if info.exact_processor == processor:
            return info
    return None


def target_processor(target: str) -> str | None:
    """Returns the backend processor selected by a canonical target."""
    if exact_target_info(target) is not None or generic_code_object_info(target):
        return target
    return None


def physical_target_info(
    processor: str, asic_revision: int
) -> AmdgpuPhysicalTargetInfo | None:
    for info in AMDGPU_PHYSICAL_TARGET_INFOS:
        if info.processor == processor and info.asic_revision == asic_revision:
            return info
    return None


def processor_has_physical_target_infos(processor: str) -> bool:
    return any(info.processor == processor for info in AMDGPU_PHYSICAL_TARGET_INFOS)


def generic_code_object_info(
    processor: str,
) -> AmdgpuGenericCodeObjectInfo | None:
    for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS:
        if info.processor == processor:
            return info
    return None


def target_id_features_for_processor(processor: str) -> tuple[str, ...]:
    exact_info = exact_target_info(processor)
    if exact_info is not None:
        return exact_info.target_id_features
    generic_info = generic_code_object_info(processor)
    if generic_info is not None:
        return generic_info.target_id_features
    return ()


def _validate_target_id_features(
    processor: str, target_id_features: tuple[str, ...]
) -> None:
    if len(set(target_id_features)) != len(target_id_features):
        raise ValueError(f"AMDGPU processor {processor} repeats a target-ID feature")
    unknown_features = sorted(
        set(target_id_features) - set(AMDGPU_TARGET_ID_FEATURE_ORDER)
    )
    if unknown_features:
        raise ValueError(
            f"AMDGPU processor {processor} references unknown target-ID "
            f"features: {', '.join(unknown_features)}"
        )
    canonical_features = tuple(
        feature
        for feature in AMDGPU_TARGET_ID_FEATURE_ORDER
        if feature in target_id_features
    )
    if target_id_features != canonical_features:
        raise ValueError(
            f"AMDGPU processor {processor} target-ID features are not in "
            f"canonical order: {', '.join(canonical_features)}"
        )


def validate_target_map_data(
    generic_infos: Sequence[AmdgpuGenericCodeObjectInfo] = (
        AMDGPU_GENERIC_CODE_OBJECT_INFOS
    ),
    exact_infos: Sequence[AmdgpuExactTargetInfo] = AMDGPU_EXACT_TARGET_INFOS,
    physical_targets: Sequence[AmdgpuPhysicalTargetInfo] = (
        AMDGPU_PHYSICAL_TARGET_INFOS
    ),
) -> None:
    generic_versions: dict[str, int] = {}
    generic_processors: set[str] = set()
    for info in generic_infos:
        if not info.processor.endswith("-generic"):
            raise ValueError(
                f"generic code-object processor is not generic: {info.processor}"
            )
        if info.processor in generic_versions:
            raise ValueError(
                f"duplicate AMDGPU generic code-object processor: {info.processor}"
            )
        if info.current_version < 1 or info.current_version > 255:
            raise ValueError(
                f"AMDGPU generic code-object processor {info.processor} has "
                f"invalid current version {info.current_version}"
            )
        generic_versions[info.processor] = info.current_version
        generic_processors.add(info.processor)
        _validate_target_id_features(info.processor, info.target_id_features)

    exact_processors: set[str] = set()
    referenced_generic_processors: set[str] = set()
    for info in exact_infos:
        if info.exact_processor.endswith("-generic"):
            raise ValueError(
                f"exact AMDGPU processor is generic: {info.exact_processor}"
            )
        if info.exact_processor in exact_processors:
            raise ValueError(
                f"duplicate exact AMDGPU processor: {info.exact_processor}"
            )
        exact_processors.add(info.exact_processor)
        _validate_target_id_features(info.exact_processor, info.target_id_features)

        if info.code_object_processor.endswith("-generic"):
            current_version = generic_versions.get(info.code_object_processor)
            if current_version is None:
                raise ValueError(
                    f"exact AMDGPU processor {info.exact_processor} references "
                    "unknown generic code-object processor "
                    f"{info.code_object_processor}"
                )
            if (
                info.generic_introduction_version < 1
                or info.generic_introduction_version > current_version
            ):
                raise ValueError(
                    f"exact AMDGPU processor {info.exact_processor} has generic "
                    f"introduction version {info.generic_introduction_version} "
                    f"outside {info.code_object_processor}'s supported range "
                    f"1..{current_version}"
                )
            referenced_generic_processors.add(info.code_object_processor)
        elif (
            info.code_object_processor != info.exact_processor
            or info.generic_introduction_version != 0
        ):
            raise ValueError(
                f"exact AMDGPU processor {info.exact_processor} must map to "
                "itself with generic introduction version 0 or map to a "
                "declared generic processor"
            )

    unreferenced_generic_processors = sorted(
        set(generic_versions) - referenced_generic_processors
    )
    if unreferenced_generic_processors:
        raise ValueError(
            "AMDGPU generic code-object processors have no exact members: "
            + ", ".join(unreferenced_generic_processors)
        )

    previous_physical_key: tuple[str, int] | None = None
    physical_keys: set[tuple[str, int]] = set()
    physical_processors: set[str] = set()
    physical_base_targets: set[str] = set()
    for physical_target in physical_targets:
        key = (physical_target.processor, physical_target.asic_revision)
        if physical_target.processor not in exact_processors:
            raise ValueError(
                "AMDGPU physical target references unknown exact processor "
                f"{physical_target.processor}"
            )
        if (
            physical_target.asic_revision < 0
            or physical_target.asic_revision > (2**32) - 1
        ):
            raise ValueError(
                f"AMDGPU processor {physical_target.processor} ASIC revision "
                f"{physical_target.asic_revision} is outside the uint32 range"
            )
        if previous_physical_key is not None and key < previous_physical_key:
            raise ValueError(
                "AMDGPU physical targets are not in canonical processor and "
                "ASIC revision order"
            )
        if key in physical_keys:
            raise ValueError(
                f"AMDGPU processor {physical_target.processor} repeats ASIC "
                f"revision {physical_target.asic_revision}"
            )
        if physical_target.target not in exact_processors:
            raise ValueError(
                f"AMDGPU physical target {physical_target.processor} ASIC "
                f"revision {physical_target.asic_revision} selects unknown "
                f"exact target {physical_target.target}"
            )
        if (
            physical_target.target != physical_target.processor
            and not physical_target.target.startswith(physical_target.processor + "-")
        ):
            raise ValueError(
                f"AMDGPU physical target {physical_target.processor} ASIC "
                f"revision {physical_target.asic_revision} selects exact "
                f"target {physical_target.target} from another processor"
            )
        physical_keys.add(key)
        physical_processors.add(physical_target.processor)
        if physical_target.target == physical_target.processor:
            physical_base_targets.add(physical_target.processor)
        previous_physical_key = key

    missing_physical_base_targets = sorted(physical_processors - physical_base_targets)
    if missing_physical_base_targets:
        raise ValueError(
            "AMDGPU processors with physical target mappings have no revision "
            "selecting their canonical base target: "
            + ", ".join(missing_physical_base_targets)
        )


validate_target_map_data()
