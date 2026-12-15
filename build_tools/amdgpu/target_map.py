#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Generates shared AMDGPU target and code-object map fragments.

target_map_data.py owns processor identities and compatibility. Publish those
facts to the compiler before reading its kernel descriptor profiles for the
build and runtime projections. Only regeneration requires both source trees.
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

if __package__:
    from .target_map_data import (
        AMDGPU_EXACT_TARGET_INFOS,
        AMDGPU_PHYSICAL_TARGET_INFOS,
        DECODE_ONLY_PROCESSORS,
        EXACT_PROCESSORS,
        GENERIC_PROCESSORS,
        validate_target_map_data,
    )
    from .target_map_data import (
        target_processor as _target_processor,
    )
else:
    from target_map_data import (
        AMDGPU_EXACT_TARGET_INFOS,
        AMDGPU_PHYSICAL_TARGET_INFOS,
        DECODE_ONLY_PROCESSORS,
        EXACT_PROCESSORS,
        GENERIC_PROCESSORS,
        validate_target_map_data,
    )
    from target_map_data import (
        target_processor as _target_processor,
    )

DEFAULT_TARGET_SELECTIONS = (
    "gfx9-generic",
    "gfx90a",
    "gfx9-4-generic",
    "gfx10-1-generic",
    "gfx10-3-generic",
    "gfx11-generic",
    "gfx12-generic",
)

LOOM_PROCESSOR_DATA = "loom/py/loom/target/arch/amdgpu/processor_data.py"


# Published selectors in expansion order. A name selects a product class, a
# processor, or a group, optionally restricted to one product class.
FAMILY_SELECTORS = (
    "all",
    "dcgpu-all",
    "dgpu-all",
    "gfx900-dgpu",
    "gfx906-dgpu",
    "gfx908-dcgpu",
    "gfx90a-dcgpu",
    "gfx90c-igpu",
    "gfx94X-all",
    "gfx94X-dcgpu",
    "gfx950-all",
    "gfx950-dcgpu",
    "gfx101X-all",
    "gfx101X-dgpu",
    "gfx103X-all",
    "gfx103X-dgpu",
    "gfx103X-igpu",
    "gfx110X-all",
    "gfx110X-dgpu",
    "gfx110X-igpu",
    "gfx115X-all",
    "gfx115X-igpu",
    "gfx117X-all",
    "gfx120X-all",
    "gfx125X-all",
    "igpu-all",
)


def _family_members(selector):
    group, _, product = selector.partition("-")
    return tuple(
        name
        for name, _, profile in EXACT_PROCESSORS
        if selector == "all"
        or (
            group in (name, profile.group, profile.product)
            and product in ("all", profile.product)
        )
    )


TARGET_FAMILIES = {name: _family_members(name) for name in FAMILY_SELECTORS}
EXACT_TARGET_ARCHITECTURES = {
    name: profile.architecture for name, _, profile in EXACT_PROCESSORS
}


def find_repo_root():
    current = Path(__file__).resolve()
    while current != current.parent:
        if (current / "runtime" / "src" / "iree").exists():
            return current
        current = current.parent
    print("error: could not find IREE repository root", file=sys.stderr)
    sys.exit(1)


def exact_targets():
    return [info.exact_processor for info in AMDGPU_EXACT_TARGET_INFOS]


def target_processor(target):
    """Returns the backend processor selected by a canonical target."""
    return _target_processor(target)


def code_object_targets():
    return list(
        dict.fromkeys(info.code_object_processor for info in AMDGPU_EXACT_TARGET_INFOS)
    )


def exact_targets_for_code_object(code_object_target):
    return [
        info.exact_processor
        for info in AMDGPU_EXACT_TARGET_INFOS
        if info.code_object_processor == code_object_target
    ]


def exact_targets_for_selection(selection):
    """Expands one public target selector to compatible physical processors."""
    exact = set(exact_targets())
    code_objects = set(code_object_targets())
    if selection in code_objects:
        return exact_targets_for_code_object(selection)
    if selection in exact:
        return [selection]
    if selection in TARGET_FAMILIES:
        return list(TARGET_FAMILIES[selection])
    available = sorted(code_objects | exact | set(TARGET_FAMILIES))
    raise ValueError(
        "unknown AMDGPU target selector '{}'. Available selectors include: {}".format(
            selection, ", ".join(available)
        )
    )


def expand_device_binary_target_selections(selections):
    """Expands public target selectors to ordered device-binary target names."""
    by_exact = {
        info.exact_processor: info.code_object_processor
        for info in AMDGPU_EXACT_TARGET_INFOS
    }
    targets = {}
    for selection in selections:
        for name in exact_targets_for_selection(selection):
            for variant in AMDGPU_PHYSICAL_TARGET_INFOS:
                if variant.processor == name and variant.target != name:
                    targets[variant.target] = None
            targets[by_exact[name]] = None
    return list(targets)


def target_family_names():
    return list(TARGET_FAMILIES)


def elf_machine_targets():
    return sorted(
        [
            (machine, name, profile.features)
            for name, machine, profile in EXACT_PROCESSORS
        ]
        + [
            (machine, name, features)
            for name, machine, _, features in GENERIC_PROCESSORS
        ]
        + [
            (machine, name, features)
            for name, machine, features in DECODE_ONLY_PROCESSORS
        ]
    )


def validate_target_map():
    validate_target_map_data()
    if len(set(FAMILY_SELECTORS)) != len(FAMILY_SELECTORS):
        raise ValueError("duplicate AMDGPU target family")
    for family, targets in TARGET_FAMILIES.items():
        if not targets:
            raise ValueError(f"empty AMDGPU target family: {family}")

    machines = set()
    processors = set()
    for machine, processor, _ in elf_machine_targets():
        if processor in processors:
            raise ValueError(f"duplicate AMDGPU ELF processor: {processor}")
        if machine in machines or not 0 < machine <= 0xFF:
            raise ValueError(f"invalid or duplicate AMDGPU ELF machine: {machine:#x}")
        processors.add(processor)
        machines.add(machine)


def import_loom_target_info(repo_root):
    repo_root_path = str(repo_root)
    if repo_root_path not in sys.path:
        sys.path.insert(0, repo_root_path)
    loom_python_path = str(repo_root / "loom/py")
    if loom_python_path not in sys.path:
        sys.path.insert(0, loom_python_path)
    from loom.target.arch.amdgpu.target_info import (
        AMDGPU_PROCESSOR_INFOS,
        kernel_descriptor_profile_supports_wavefront_size,
    )

    return AMDGPU_PROCESSOR_INFOS, kernel_descriptor_profile_supports_wavefront_size


def render_processor_data():
    """Projects ABI facts without build policy into the compiler package."""

    def features_tuple(features):
        return repr(features).replace("'", '"')

    lines = [
        "# Generated by build_tools/amdgpu/target_map.py from target_map_data.py.",
        "",
        "# Processor, ELF machine, code object, minimum version, target-ID features.",
        "EXACT_PROCESSORS = (",
    ]
    for name, machine, profile in EXACT_PROCESSORS:
        lines.append(
            f'    ("{name}", 0x{machine:03X}, "{profile.generic or name}", '
            f"{profile.introduction_version}, {features_tuple(profile.features)}),"
        )
    lines.extend(
        [
            ")",
            "",
            "# Processor, ELF machine, current version, target-ID features.",
            "GENERIC_PROCESSORS = (",
        ]
    )
    for name, machine, version, features in GENERIC_PROCESSORS:
        lines.append(
            f'    ("{name}", 0x{machine:03X}, {version}, {features_tuple(features)}),'
        )
    lines.extend([")", "", "OTHER_ELF_MACHINES = {"])
    for name, machine, _ in DECODE_ONLY_PROCESSORS:
        lines.append(f'    "{name}": 0x{machine:03X},')
    lines.extend(
        ["}", "", "# Processor, ASIC revision, exact target.", "PHYSICAL_TARGETS = ("]
    )
    for info in AMDGPU_PHYSICAL_TARGET_INFOS:
        lines.append(
            f'    ("{info.processor}", {info.asic_revision}, "{info.target}"),'
        )
    lines.extend([")", ""])
    return "\n".join(lines)


def render_build_data(repo_root):
    """Publishes everything needed at package load without a Loom dependency."""
    processors, supports_width = import_loom_target_info(repo_root)
    widths = {
        info.processor: (
            info.wavefront.default_size,
            [w for w in (32, 64) if supports_width(info.kernel_descriptor.profile, w)],
        )
        for info in processors
    }

    def native_fields(name, machine, version, features):
        if name not in widths:
            raise ValueError(f"AMDGPU processor {name} needs a Loom wavefront profile")
        default, explicit = widths[name]
        return (
            f'("0x{machine:03x}", {version}, {json.dumps(features)}, '
            f"{default}, {explicit})"
        )

    def bzl_list(name, values):
        return [f"{name} = [", *(f"    {value}," for value in values), "]", ""]

    exact = []
    for name, machine, profile in EXACT_PROCESSORS:
        families = [
            key
            for key, members in TARGET_FAMILIES.items()
            if key != "all" and name in members
        ]
        fields = native_fields(
            name, machine, profile.introduction_version, profile.features
        )
        exact.append(
            f'("{name}", "{profile.generic or name}", {json.dumps(families)}, {fields})'
        )

    generic = [
        f'("{name}", {native_fields(name, machine, 0, features)})'
        for name, machine, _, features in GENERIC_PROCESSORS
    ]
    others = [
        f'("{name}", "0x{machine:03x}", {json.dumps(features)})'
        for name, machine, features in DECODE_ONLY_PROCESSORS
    ]
    revisions = [
        f'("{info.processor}", {info.asic_revision}, "{info.target}")'
        for info in AMDGPU_PHYSICAL_TARGET_INFOS
    ]
    return "\n".join(
        [
            "# Generated by build_tools/amdgpu/target_map.py.",
            '"""AMDGPU build selectors and native code-object facts."""',
            "",
            *bzl_list("DEFAULT_SELECTORS", map(json.dumps, DEFAULT_TARGET_SELECTIONS)),
            *bzl_list("FAMILY_SELECTORS", map(json.dumps, FAMILY_SELECTORS)),
            "# Native fields are ELF machine, generic version floor, features,",
            "# default wavefront size, and explicitly supported wavefront sizes.",
            "# Exact key, preferred code object, selector families, native fields.",
            *bzl_list("EXACT_PROCESSORS", exact),
            "# Generic key and native fields.",
            *bzl_list("GENERIC_PROCESSORS", generic),
            "# Processor, ELF machine, and V3 feature support.",
            *bzl_list("DECODE_ONLY_PROCESSORS", others),
            "# Physical processor, ASIC revision, and exact key.",
            *bzl_list("PHYSICAL_TARGETS", revisions),
        ]
    )


def check_outputs(repo_root, outputs):
    failed = False
    for path, content in outputs.items():
        if not path.exists():
            print("error: {} does not exist".format(path), file=sys.stderr)
            failed = True
            continue
        existing = path.read_text()
        if existing == content:
            continue
        rel_path = path.relative_to(repo_root)
        print("error: {} is out of date".format(rel_path), file=sys.stderr)
        diff = difflib.unified_diff(
            existing.splitlines(keepends=True),
            content.splitlines(keepends=True),
            fromfile=str(rel_path),
            tofile=str(rel_path) + " (generated)",
        )
        sys.stderr.writelines(diff)
        failed = True
    if failed:
        print(
            "Run 'python3 build_tools/amdgpu/target_map.py' to regenerate.",
            file=sys.stderr,
        )
        return 1
    return 0


def write_outputs(outputs):
    for path, content in outputs.items():
        if path.exists() and path.read_text() == content:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        print("Wrote {}".format(path))
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="Generate AMDGPU device binary target map fragments."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check that generated files are up to date without modifying them.",
    )
    args = parser.parse_args()

    repo_root = find_repo_root()
    validate_target_map()
    processor_data = {repo_root / LOOM_PROCESSOR_DATA: render_processor_data()}
    if args.check:
        if check_outputs(repo_root, processor_data):
            return 1
    else:
        write_outputs(processor_data)
    outputs = {
        repo_root / "build_tools/amdgpu/target_data.bzl": render_build_data(repo_root)
    }
    if args.check:
        return check_outputs(repo_root, outputs)
    return write_outputs(outputs)


if __name__ == "__main__":
    sys.exit(main())
