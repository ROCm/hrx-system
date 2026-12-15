#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Generates Loom AMDGPU target configuration fragments.

The root `build_tools/amdgpu` target map owns shared AMDGPU selector vocabulary
and exact-target to code-object mapping. Loom's target-info table owns the
compiler-supported processors and their descriptor-set assignments. This script
projects those facts into one data file shared by Bazel and CMake.

Usage:
    python3 loom/build_tools/amdgpu/target_config.py --check
    python3 loom/build_tools/amdgpu/target_config.py --in-place
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_LOOM_PY_ROOT = Path(__file__).resolve().parents[2] / "py"
if str(_LOOM_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_LOOM_PY_ROOT))

from loom.gen.support.generated_file import (
    GeneratedFileMaintenanceMode,
    GeneratedFileMaintenanceResult,
    GeneratedFileSet,
    maintain_generated_file_set,
)

_AMDGPU_NAMES = None

DESCRIPTION = "AMDGPU target configuration"
REGENERATE_COMMAND = "python3 loom/build_tools/amdgpu/target_config.py --in-place"


def find_repo_root() -> Path:
    current = Path(__file__).resolve()
    while current != current.parent:
        if (current / "loom" / "py" / "loom").is_dir() and (
            current / "build_tools" / "amdgpu" / "target_map.py"
        ).is_file():
            return current
        current = current.parent
    print("error: could not find IREE repository root", file=sys.stderr)
    sys.exit(1)


def load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load module {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def configure_name_helpers(repo_root: Path) -> None:
    global _AMDGPU_NAMES
    _AMDGPU_NAMES = load_module(
        "loom_amdgpu_names",
        repo_root / "loom/py/loom/target/arch/amdgpu/names.py",
    )


def configure_python_paths(repo_root: Path) -> None:
    for path in (
        repo_root,
        repo_root / "loom/py",
        repo_root / "build_tools/amdgpu",
    ):
        path_string = str(path)
        if path_string not in sys.path:
            sys.path.insert(0, path_string)


def name_helpers():
    if _AMDGPU_NAMES is None:
        raise RuntimeError("AMDGPU name helpers were not configured")
    return _AMDGPU_NAMES


def descriptor_set_capability(key: str) -> str:
    return name_helpers().amdgpu_descriptor_set_capability(key)


def is_generic_processor(info) -> bool:
    return info.processor.endswith("-generic")


def processor_descriptor_set_key(info) -> str:
    return info.descriptor_set.key


class TargetConfig:
    def __init__(self, target_info, root_target_map):
        self._target_info = target_info
        self._root_target_map = root_target_map
        self._processor_infos = {
            info.processor: info for info in target_info.AMDGPU_PROCESSOR_INFOS
        }
        self._descriptor_set_infos = {
            info.key: info for info in target_info.AMDGPU_DESCRIPTOR_SET_INFOS
        }
        self._targets = target_info.sorted_target_infos()
        self._validate()

    def _validate(self) -> None:
        exact_targets = set(self._root_target_map.exact_targets())
        code_object_targets = set(self._root_target_map.code_object_targets())
        descriptor_backed_keys = self._validate_processor_infos(
            exact_targets, code_object_targets
        )
        self._validate_generic_descriptor_membership()
        descriptor_backed_keys.update(self._validate_targets())
        self._validate_descriptor_set_defaults(descriptor_backed_keys)

    def _target_descriptor_set_key(self, target) -> str:
        return self._target_info.amdgpu_target_descriptor_set_key(
            target, self._processor_infos[target.processor]
        )

    def _validate_processor_infos(
        self, exact_targets: set[str], code_object_targets: set[str]
    ) -> set[str]:
        seen_processors: set[str] = set()
        descriptor_backed_keys: set[str] = set()
        for processor_info in self._target_info.AMDGPU_PROCESSOR_INFOS:
            if processor_info.processor in seen_processors:
                raise ValueError(
                    f"duplicate processor row for {processor_info.processor}"
                )
            seen_processors.add(processor_info.processor)

            if is_generic_processor(processor_info):
                if processor_info.processor not in code_object_targets:
                    raise ValueError(
                        f"Loom AMDGPU generic processor {processor_info.processor} "
                        "is absent from the shared AMDGPU code-object target map"
                    )
            descriptor_set_key = processor_descriptor_set_key(processor_info)
            if not descriptor_set_key:
                continue
            if is_generic_processor(processor_info):
                if processor_info.processor not in code_object_targets:
                    raise ValueError(
                        f"Loom AMDGPU descriptor-backed generic processor "
                        f"{processor_info.processor} is absent from the shared "
                        "AMDGPU code-object target map"
                    )
            elif processor_info.processor not in exact_targets:
                raise ValueError(
                    f"Loom AMDGPU descriptor-backed processor "
                    f"{processor_info.processor} is absent from the shared AMDGPU "
                    "exact target map"
                )
            if descriptor_set_key not in self._descriptor_set_infos:
                raise ValueError(
                    f"Loom AMDGPU processor {processor_info.processor} references "
                    f"unknown descriptor set {descriptor_set_key}"
                )
            descriptor_backed_keys.add(descriptor_set_key)

        missing_code_object_processors = sorted(code_object_targets - seen_processors)
        if missing_code_object_processors:
            raise ValueError(
                "shared AMDGPU code-object targets missing Loom processor rows: "
                + ", ".join(missing_code_object_processors)
            )
        missing_exact_processors = sorted(exact_targets - seen_processors)
        if missing_exact_processors:
            raise ValueError(
                "shared AMDGPU exact targets missing Loom processor rows: "
                + ", ".join(missing_exact_processors)
            )
        return descriptor_backed_keys

    def _validate_generic_descriptor_membership(self) -> None:
        for descriptor_set_info in self._descriptor_set_infos.values():
            if not descriptor_set_info.member_generator_targets:
                continue
            generic_processors = [
                info
                for info in self._processor_infos.values()
                if (
                    is_generic_processor(info)
                    and processor_descriptor_set_key(info) == descriptor_set_info.key
                )
            ]
            if len(generic_processors) != 1:
                raise ValueError(
                    f"Loom AMDGPU generic descriptor set "
                    f"{descriptor_set_info.key} must be assigned to one generic "
                    "processor"
                )
            generic_processor = generic_processors[0]
            exact_members = [
                compatibility_info.exact_processor
                for compatibility_info in (
                    self._root_target_map.AMDGPU_EXACT_TARGET_INFOS
                )
                if (
                    compatibility_info.code_object_processor
                    == generic_processor.processor
                    and compatibility_info.generic_introduction_version
                    <= generic_processor.elf.generic_version
                )
            ]
            member_generator_targets = tuple(
                sorted(
                    {
                        self._descriptor_set_infos[
                            processor_descriptor_set_key(
                                self._processor_infos[exact_processor]
                            )
                        ].generator_target
                        for exact_processor in exact_members
                    }
                )
            )
            if member_generator_targets != descriptor_set_info.member_generator_targets:
                raise ValueError(
                    f"Loom AMDGPU generic descriptor set "
                    f"{descriptor_set_info.key} members "
                    f"{descriptor_set_info.member_generator_targets} do not "
                    f"match {generic_processor.processor} code-object members "
                    f"{member_generator_targets}"
                )

    def _validate_targets(self) -> set[str]:
        seen_targets: set[str] = set()
        descriptor_set_keys: set[str] = set()
        for target in self._targets:
            if target.target in seen_targets:
                raise ValueError(f"duplicate target row for {target.target}")
            seen_targets.add(target.target)
            canonical_processor = self._root_target_map.target_processor(target.target)
            if canonical_processor is None:
                raise ValueError(
                    f"Loom AMDGPU target {target.target} is absent from the "
                    "shared AMDGPU target map"
                )
            if canonical_processor != target.processor:
                raise ValueError(
                    f"Loom AMDGPU target {target.target} selects processor "
                    f"{target.processor}, expected {canonical_processor}"
                )
            processor_info = self._processor_infos.get(target.processor)
            if processor_info is None:
                raise ValueError(
                    f"Loom AMDGPU target {target.target} has no processor row "
                    f"{target.processor}"
                )
            descriptor_set_key = self._target_descriptor_set_key(target)
            if not descriptor_set_key:
                raise ValueError(
                    f"Loom AMDGPU target {target.target} has no descriptor-set key"
                )
            if descriptor_set_key not in self._descriptor_set_infos:
                raise ValueError(
                    f"Loom AMDGPU target {target.target} references "
                    f"unknown descriptor set {descriptor_set_key}"
                )
            descriptor_set_keys.add(descriptor_set_key)
        return descriptor_set_keys

    def _validate_descriptor_set_defaults(
        self, descriptor_backed_keys: set[str]
    ) -> None:
        default_target_descriptor_set_keys = {
            self._target_descriptor_set_key(target)
            for target in self._targets
            if target.default_for_descriptor_set
        }
        missing_defaults = sorted(
            descriptor_backed_keys - default_target_descriptor_set_keys
        )
        if missing_defaults:
            raise ValueError(
                "descriptor-backed Loom AMDGPU processors need default target "
                "records for descriptor sets: " + ", ".join(missing_defaults)
            )

    @property
    def target_profiles(self) -> dict[str, tuple[str, str, str]]:
        """Instruction, kernel descriptor, and matrix profiles in bytecode order."""
        profiles = {}
        for target in self._targets:
            processor = self._processor_infos[target.processor]
            profiles[target.target] = (
                descriptor_set_capability(self._target_descriptor_set_key(target)),
                processor.kernel_descriptor.profile,
                processor.features.matrix,
            )
        return profiles

    @property
    def dual_wave_kernel_profiles(self) -> list[str]:
        supports = self._target_info.kernel_descriptor_profile_supports_wavefront_size
        return [
            profile
            for profile in sorted(
                {kernel for _, kernel, _ in self.target_profiles.values()}
            )
            if supports(profile, 32) and supports(profile, 64)
        ]

    @property
    def processor_capability_overrides(self) -> list[tuple[str, str]]:
        """Processor descriptors that differ from the named target contract."""
        targets = {
            name: capability
            for name, (capability, _, _) in self.target_profiles.items()
        }
        overrides = []
        for processor, info in self._processor_infos.items():
            key = processor_descriptor_set_key(info)
            if key and descriptor_set_capability(key) != targets.get(processor):
                overrides.append((processor, descriptor_set_capability(key)))
        return overrides

    @property
    def supported_code_object_processors(self) -> list[str]:
        return [
            name
            for name in self._root_target_map.code_object_targets()
            if is_generic_processor(self._processor_infos[name])
            and processor_descriptor_set_key(self._processor_infos[name])
        ]

    @property
    def target_capabilities_by_representation_capability(
        self,
    ) -> list[tuple[str, list[str]]]:
        """Returns target contracts that can consume each representation."""
        return [
            (
                descriptor_set_capability(key),
                [
                    descriptor_set_capability(target_key)
                    for target_key in (
                        key,
                        *self._target_info.amdgpu_descriptor_set_supported_target_contract_keys(
                            self.descriptor_set_info(key)
                        ),
                    )
                ],
            )
            for key in self.descriptor_set_keys
        ]

    @property
    def descriptor_set_keys(self) -> list[str]:
        keys: list[str] = []
        for target in self._targets:
            if target.target != target.processor or is_generic_processor(target):
                continue
            key = processor_descriptor_set_key(self._processor_infos[target.processor])
            if key not in keys:
                keys.append(key)
        for processor_name in self._root_target_map.code_object_targets():
            processor_info = self._processor_infos[processor_name]
            key = processor_descriptor_set_key(processor_info)
            if key and key not in keys:
                keys.append(key)
        for target in self._targets:
            key = self._target_descriptor_set_key(target)
            if key not in keys:
                keys.append(key)
        return keys

    def descriptor_set_info(self, key: str):
        return self._descriptor_set_infos[key]

    @property
    def native_packed_bf16_capabilities(self) -> list[str]:
        flag = self._target_info.AMDGPU_DESCRIPTOR_SET_INFO_FLAG_NATIVE_PACKED_BF16_ARITHMETIC
        return [
            descriptor_set_capability(key)
            for key in self.descriptor_set_keys
            if self.descriptor_set_info(key).flags & flag
        ]


def bzl_list(name: str, values: list[str]) -> str:
    lines = [f"{name} = ["]
    lines.extend([f'    "{value}",' for value in values])
    lines.append("]")
    return "\n".join(lines)


def bzl_dict(name: str, values) -> str:
    lines = [
        "# buildifier: disable=unsorted-dict-items",
        f"{name} = {{",
    ]
    for key, value in values:
        lines.append(f'    "{key}": {json.dumps(value)},')
    lines.append("}")
    return "\n".join(lines)


def render_bzl(config: TargetConfig) -> str:
    contracts = dict(config.target_capabilities_by_representation_capability)
    isa_xml = {}
    descriptors = [
        "# Descriptor key, capability, generator, storage, additional target contracts.",
        "DESCRIPTOR_SETS = [",
    ]
    for key in config.descriptor_set_keys:
        capability = descriptor_set_capability(key)
        info = config.descriptor_set_info(key)
        storage = info.storage_generator_target or info.generator_target
        isa_xml[capability] = [isa.isa_xml_key for isa in info.isa_infos]
        descriptors.append(
            f'    ("{key}", "{capability}", "{info.generator_target}", '
            f'"{storage}", {json.dumps(contracts[capability][1:])}),'
        )
    descriptors.append("]")
    return (
        "\n\n".join(
            [
                "# Generated by loom/build_tools/amdgpu/target_config.py.\n"
                '"""AMDGPU compiler targets and descriptor sets in selection order."""',
                "# Target name to instruction, kernel descriptor, and matrix profiles.\n"
                + bzl_dict("TARGET_PROFILES", config.target_profiles.items()),
                bzl_dict(
                    "PROCESSOR_CAPABILITY_OVERRIDES",
                    config.processor_capability_overrides,
                ),
                bzl_list("GENERIC_PROCESSORS", config.supported_code_object_processors),
                bzl_list("DUAL_WAVE_KERNEL_PROFILES", config.dual_wave_kernel_profiles),
                bzl_list(
                    "NATIVE_PACKED_BF16_CAPABILITIES",
                    config.native_packed_bf16_capabilities,
                ),
                "\n".join(descriptors),
                bzl_dict("ISA_XML_BY_CAPABILITY", isa_xml.items()),
            ]
        )
        + "\n"
    )


def checked_in_file_set(config: TargetConfig | None = None) -> GeneratedFileSet:
    """Returns the complete checked-in target-configuration ownership set."""
    if config is None:
        repo_root = find_repo_root()
        config = load_target_config(repo_root)
    return GeneratedFileSet.from_mapping(
        {"loom/build_tools/amdgpu/target_data.bzl": render_bzl(config)}
    )


def load_target_config(repo_root: Path) -> TargetConfig:
    """Loads and validates the source models for target configuration."""
    configure_python_paths(repo_root)
    configure_name_helpers(repo_root)
    target_info = load_module(
        "loom_amdgpu_target_info",
        repo_root / "loom/py/loom/target/arch/amdgpu/target_info.py",
    )
    root_target_map = load_module(
        "iree_amdgpu_target_map",
        repo_root / "build_tools/amdgpu/target_map.py",
    )
    root_target_map.validate_target_map()
    return TargetConfig(target_info, root_target_map)


def maintain_checked_in_files(
    mode: GeneratedFileMaintenanceMode,
) -> GeneratedFileMaintenanceResult:
    """Checks or updates the checked-in AMDGPU target configuration."""
    repo_root = find_repo_root()
    return maintain_generated_file_set(
        repo_root,
        checked_in_file_set(load_target_config(repo_root)),
        mode=mode,
        description=DESCRIPTION,
        regenerate_command=REGENERATE_COMMAND,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Maintain Loom AMDGPU target configuration fragments."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Check that generated files are up to date without modifying them.",
    )
    mode.add_argument(
        "--in-place",
        action="store_true",
        help="Regenerate checked-in generated files.",
    )
    args = parser.parse_args(argv)

    result = maintain_checked_in_files("update" if args.in_place else "check")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
