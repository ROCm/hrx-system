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
import re
import sys
from pathlib import Path

if __package__:
    from .target_map_data import (
        AMDGPU_EXACT_TARGET_INFOS,
        AMDGPU_GENERIC_CODE_OBJECT_INFOS,
        AMDGPU_PHYSICAL_TARGET_INFOS,
        DECODE_ONLY_PROCESSORS,
        EXACT_PROCESSORS,
        GENERIC_PROCESSORS,
        TARGET_ID_FEATURE_SRAMECC,
        TARGET_ID_FEATURE_XNACK,
        AmdgpuDeviceBinaryTarget,
        validate_target_map_data,
    )
    from .target_map_data import (
        target_processor as _target_processor,
    )
else:
    from target_map_data import (
        AMDGPU_EXACT_TARGET_INFOS,
        AMDGPU_GENERIC_CODE_OBJECT_INFOS,
        AMDGPU_PHYSICAL_TARGET_INFOS,
        DECODE_ONLY_PROCESSORS,
        EXACT_PROCESSORS,
        GENERIC_PROCESSORS,
        TARGET_ID_FEATURE_SRAMECC,
        TARGET_ID_FEATURE_XNACK,
        AmdgpuDeviceBinaryTarget,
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
        if group in (name, profile.group, profile.product)
        and product in ("all", profile.product)
    )


ALL_EXACT_TARGETS = object()
TARGET_FAMILIES = tuple(
    (name, ALL_EXACT_TARGETS if name == "all" else _family_members(name))
    for name in FAMILY_SELECTORS
)


def find_repo_root():
    current = Path(__file__).resolve()
    while current != current.parent:
        if (current / "runtime" / "src" / "iree").exists():
            return current
        current = current.parent
    print("error: could not find IREE repository root", file=sys.stderr)
    sys.exit(1)


def append_unique(values, new_values):
    for value in new_values:
        if value not in values:
            values.append(value)


def exact_targets():
    return [info.exact_processor for info in AMDGPU_EXACT_TARGET_INFOS]


def target_processor(target):
    """Returns the backend processor selected by a canonical target."""
    return _target_processor(target)


def code_object_targets():
    values = []
    for info in AMDGPU_EXACT_TARGET_INFOS:
        append_unique(values, [info.code_object_processor])
    return values


def device_binary_targets():
    values = []
    names = set()
    for info in AMDGPU_EXACT_TARGET_INFOS:
        for variant in device_binary_variants_for_exact(info.exact_processor):
            if variant.name not in names:
                values.append(variant)
                names.add(variant.name)
        if info.code_object_processor not in names:
            values.append(
                AmdgpuDeviceBinaryTarget(
                    name=info.code_object_processor,
                    processor=info.code_object_processor,
                )
            )
            names.add(info.code_object_processor)
    return values


def device_binary_target_names():
    return [target.name for target in device_binary_targets()]


def device_binary_target(name):
    for target in device_binary_targets():
        if target.name == name:
            return target
    return None


def device_binary_variants_for_exact(exact_target):
    """Returns exact physical variants required before a family fallback."""
    return [
        AmdgpuDeviceBinaryTarget(
            name=physical_target.target,
            processor=physical_target.target,
        )
        for physical_target in AMDGPU_PHYSICAL_TARGET_INFOS
        if physical_target.processor == exact_target
        and physical_target.target != exact_target
    ]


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
    families = {family: family_targets(targets) for family, targets in TARGET_FAMILIES}
    if selection in code_objects:
        return exact_targets_for_code_object(selection)
    if selection in exact:
        return [selection]
    if selection in families:
        return families[selection]
    available = sorted(code_objects | exact | set(families))
    raise ValueError(
        "unknown AMDGPU target selector '{}'. Available selectors include: {}".format(
            selection, ", ".join(available)
        )
    )


def expand_device_binary_target_selections(selections):
    """Expands public target selectors to ordered device-binary target names."""
    exact = set(exact_targets())
    code_objects = set(code_object_targets())
    exact_to_code_object = {
        info.exact_processor: info.code_object_processor
        for info in AMDGPU_EXACT_TARGET_INFOS
    }
    families = {family: family_targets(targets) for family, targets in TARGET_FAMILIES}
    expanded_targets = []

    def append_exact(exact_target):
        append_unique(
            expanded_targets,
            [
                variant.name
                for variant in device_binary_variants_for_exact(exact_target)
            ],
        )
        append_unique(expanded_targets, [exact_to_code_object[exact_target]])

    for selection in selections:
        if selection in code_objects:
            for exact_target in exact_targets_for_code_object(selection):
                append_exact(exact_target)
        elif selection in exact:
            append_exact(selection)
        elif selection in families:
            for exact_target in families[selection]:
                append_exact(exact_target)
        else:
            available = sorted(code_objects | exact | set(families))
            raise ValueError(
                "unknown AMDGPU target selector '{}'. Available selectors "
                "include: {}".format(selection, ", ".join(available))
            )
    return expanded_targets


def family_targets(targets):
    if targets is ALL_EXACT_TARGETS:
        return exact_targets()
    return list(targets)


def target_family_names():
    return [family for family, _ in TARGET_FAMILIES]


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
    for family, targets in TARGET_FAMILIES:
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


def amdgpu_processor_infos(repo_root):
    processor_infos, _ = import_loom_target_info(repo_root)
    return {info.processor: info for info in processor_infos}


def wavefront_size_flags_expr(supports_wavefront_size, processor_info, symbol_prefix):
    flags = []
    if supports_wavefront_size(processor_info.kernel_descriptor.profile, 32):
        flags.append(f"{symbol_prefix}_WAVEFRONT_SIZE_FLAG_32")
    if supports_wavefront_size(processor_info.kernel_descriptor.profile, 64):
        flags.append(f"{symbol_prefix}_WAVEFRONT_SIZE_FLAG_64")
    if not flags:
        return f"{symbol_prefix}_WAVEFRONT_SIZE_FLAG_NONE"
    return " | ".join(flags)


def validate_processor_table_coverage(repo_root):
    processor_infos = amdgpu_processor_infos(repo_root)
    unknown_targets = sorted(
        exact_target
        for exact_target in exact_targets()
        if exact_target not in processor_infos
    )
    if unknown_targets:
        raise ValueError(
            "AMDGPU target map references exact targets missing from the "
            "processor info table: {}".format(", ".join(unknown_targets))
        )


def generated_header(comment_prefix, output_path):
    return "\n".join(
        [
            "{} Generated by build_tools/amdgpu/target_map.py.".format(comment_prefix),
            "{} Do not edit directly; edit the Python source tables and regenerate.".format(
                comment_prefix
            ),
            "{} Output: {}".format(comment_prefix, output_path),
        ]
    )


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


def bzl_list(name, values):
    lines = ["{} = [".format(name)]
    lines.extend(['    "{}",'.format(value) for value in values])
    lines.append("]")
    return "\n".join(lines)


def bzl_string_dict(name, values):
    lines = [
        "# buildifier: disable=unsorted-dict-items",
        "{} = {{".format(name),
    ]
    for key, value in values:
        lines.append('    "{}": "{}",'.format(key, value))
    lines.append("}")
    return "\n".join(lines)


def bzl_string_list_dict(name, values):
    lines = [
        "# buildifier: disable=unsorted-dict-items",
        "{} = {{".format(name),
    ]
    for key, entries in values:
        if len(entries) == 1:
            lines.append('    "{}": ["{}"],'.format(key, entries[0]))
        else:
            lines.append('    "{}": ['.format(key))
            lines.extend(['        "{}",'.format(entry) for entry in entries])
            lines.append("    ],")
    lines.append("}")
    return "\n".join(lines)


def bzl_family_dict(name):
    lines = [
        "# buildifier: disable=unsorted-dict-items",
        "{} = {{".format(name),
    ]
    for family, targets in TARGET_FAMILIES:
        values = family_targets(targets)
        if targets is ALL_EXACT_TARGETS:
            lines.append('    "{}": IREE_AMDGPU_EXACT_TARGETS,'.format(family))
        elif len(values) == 1:
            lines.append('    "{}": ["{}"],'.format(family, values[0]))
        else:
            lines.append('    "{}": ['.format(family))
            lines.extend(['        "{}",'.format(value) for value in values])
            lines.append("    ],")
    lines.append("}")
    return "\n".join(lines)


def render_bzl():
    output_path = "build_tools/amdgpu/target_map.bzl"
    return (
        "\n\n".join(
            [
                generated_header("#", output_path),
                '"""Generated AMDGPU target map data."""',
                bzl_list(
                    "IREE_AMDGPU_DEFAULT_TARGET_SELECTORS",
                    DEFAULT_TARGET_SELECTIONS,
                ),
                bzl_list("IREE_AMDGPU_EXACT_TARGETS", exact_targets()),
                bzl_list("IREE_AMDGPU_CODE_OBJECT_TARGETS", code_object_targets()),
                bzl_list(
                    "IREE_AMDGPU_DEVICE_BINARY_TARGETS",
                    device_binary_target_names(),
                ),
                bzl_string_dict(
                    "IREE_AMDGPU_EXACT_TARGET_CODE_OBJECTS",
                    (
                        (info.exact_processor, info.code_object_processor)
                        for info in AMDGPU_EXACT_TARGET_INFOS
                    ),
                ),
                bzl_string_list_dict(
                    "IREE_AMDGPU_EXACT_TARGET_DEVICE_BINARY_VARIANTS",
                    [
                        (
                            exact_target,
                            [
                                variant.name
                                for variant in device_binary_variants_for_exact(
                                    exact_target
                                )
                            ],
                        )
                        for exact_target in exact_targets()
                        if device_binary_variants_for_exact(exact_target)
                    ],
                ),
                bzl_list("IREE_AMDGPU_TARGET_FAMILY_NAMES", target_family_names()),
                bzl_family_dict("IREE_AMDGPU_TARGET_FAMILIES"),
            ]
        )
        + "\n"
    )


def cmake_list(name, values):
    lines = ["set({}".format(name)]
    lines.extend(['  "{}"'.format(value) for value in values])
    lines.append(")")
    return "\n".join(lines)


def cmake_identifier(value):
    return re.sub(r"[^A-Za-z0-9_]", "_", value)


def render_cmake():
    output_path = "build_tools/amdgpu/target_map.cmake"
    lines = [
        generated_header("#", output_path),
        "",
        cmake_list("_IREE_AMDGPU_EXACT_TARGETS", exact_targets()),
        "",
        cmake_list("_IREE_AMDGPU_CODE_OBJECT_TARGETS", code_object_targets()),
        "",
        cmake_list("_IREE_AMDGPU_DEVICE_BINARY_TARGETS", device_binary_target_names()),
        "",
    ]
    for info in AMDGPU_EXACT_TARGET_INFOS:
        lines.append(
            'set(_IREE_AMDGPU_TARGET_CODE_OBJECT_{} "{}")'.format(
                info.exact_processor, info.code_object_processor
            )
        )
    for exact_target in exact_targets():
        variants = device_binary_variants_for_exact(exact_target)
        if not variants:
            continue
        lines.append(
            cmake_list(
                "_IREE_AMDGPU_TARGET_DEVICE_BINARY_VARIANTS_{}".format(exact_target),
                [variant.name for variant in variants],
            )
        )
    lines.extend(
        [
            "",
            cmake_list("_IREE_AMDGPU_TARGET_FAMILIES", target_family_names()),
            "",
        ]
    )
    for family, targets in TARGET_FAMILIES:
        var_name = "_IREE_AMDGPU_TARGET_FAMILY_{}".format(cmake_identifier(family))
        if targets is ALL_EXACT_TARGETS:
            lines.append("set({}".format(var_name))
            lines.append("  ${_IREE_AMDGPU_EXACT_TARGETS}")
            lines.append(")")
        else:
            lines.append(cmake_list(var_name, family_targets(targets)))
    lines.append("")
    return "\n".join(lines)


def render_runtime_identity_catalog_inl(repo_root, output_path, symbol_prefix):
    lines = [
        generated_header("//", output_path),
        "//",
        "// Define IREE_AMDGPU_TARGET_MAPPING and/or",
        "// IREE_AMDGPU_PHYSICAL_TARGET before including this file.",
        "",
        "// clang-format off",
        "#if defined(IREE_AMDGPU_TARGET_MAPPING)",
    ]
    feature_flag_names = {
        TARGET_ID_FEATURE_SRAMECC: f"{symbol_prefix}_TARGET_FEATURE_SUPPORT_SRAMECC",
        TARGET_ID_FEATURE_XNACK: f"{symbol_prefix}_TARGET_FEATURE_SUPPORT_XNACK",
    }
    processor_info_rows, supports_wavefront_size = import_loom_target_info(repo_root)
    processor_infos = {info.processor: info for info in processor_info_rows}
    target_rows = [
        (
            info.exact_processor,
            info.exact_processor,
            info.code_object_processor,
            info.generic_introduction_version,
            info.target_id_features,
        )
        for info in AMDGPU_EXACT_TARGET_INFOS
    ] + [
        (
            info.processor,
            info.processor,
            info.processor,
            0,
            info.target_id_features,
        )
        for info in AMDGPU_GENERIC_CODE_OBJECT_INFOS
    ]
    for (
        target,
        processor,
        code_object_processor,
        generic_introduction_version,
        features,
    ) in target_rows:
        processor_info = processor_infos[processor]
        feature_flags = " | ".join(feature_flag_names[feature] for feature in features)
        if not feature_flags:
            feature_flags = f"{symbol_prefix}_TARGET_FEATURE_SUPPORT_NONE"
        lines.append(
            'IREE_AMDGPU_TARGET_MAPPING("{}", "{}", "{}", {}, {}, {}, {})'.format(
                target,
                processor,
                code_object_processor,
                generic_introduction_version,
                feature_flags,
                processor_info.wavefront.default_size,
                wavefront_size_flags_expr(
                    supports_wavefront_size, processor_info, symbol_prefix
                ),
            )
        )
    lines.extend(
        [
            "#endif  // IREE_AMDGPU_TARGET_MAPPING",
            "",
            "#if defined(IREE_AMDGPU_PHYSICAL_TARGET)",
        ]
    )
    for info in AMDGPU_PHYSICAL_TARGET_INFOS:
        lines.append(
            'IREE_AMDGPU_PHYSICAL_TARGET("{}", {}, "{}")'.format(
                info.processor,
                info.asic_revision,
                info.target,
            )
        )
    lines.extend(["#endif  // IREE_AMDGPU_PHYSICAL_TARGET", ""])
    return "\n".join(lines)


def render_elf_machine_map_inl():
    output_path = "build_tools/amdgpu/elf_machine_map.inl"
    lines = [
        generated_header("//", output_path),
        "//",
        "// Define IREE_AMDGPU_ELF_MACHINE_TARGET(machine, processor, "
        "sramecc_supported, xnack_supported)",
        "// before including this file.",
        "",
        "// clang-format off",
        "#if defined(IREE_AMDGPU_ELF_MACHINE_TARGET)",
    ]
    for machine, processor, features in elf_machine_targets():
        sramecc = "true" if TARGET_ID_FEATURE_SRAMECC in features else "false"
        xnack = "true" if TARGET_ID_FEATURE_XNACK in features else "false"
        lines.append(
            'IREE_AMDGPU_ELF_MACHINE_TARGET(0x{:03x}u, "{}", {}, {})'.format(
                machine, processor, sramecc, xnack
            )
        )
    lines.extend(
        [
            "#endif  // IREE_AMDGPU_ELF_MACHINE_TARGET",
            "",
        ]
    )
    return "\n".join(lines)


def render_header():
    output_path = "build_tools/amdgpu/target_map.h"
    lines = [
        generated_header("//", output_path),
        "",
        "#ifndef IREE_BUILD_TOOLS_AMDGPU_TARGET_MAP_H_",
        "#define IREE_BUILD_TOOLS_AMDGPU_TARGET_MAP_H_",
        "",
        "#include <stddef.h>",
        "#include <string.h>",
        "",
        "static inline const char* iree_amdgpu_code_object_target_for_exact(",
        "    const char* exact_target) {",
        "  if (!exact_target) {",
        "    return NULL;",
        "  }",
    ]
    for info in AMDGPU_EXACT_TARGET_INFOS:
        lines.extend(
            [
                f'  if (strcmp(exact_target, "{info.exact_processor}") == 0) {{',
                f'    return "{info.code_object_processor}";',
                "  }",
            ]
        )
    lines.extend(
        [
            "  return NULL;",
            "}",
            "",
            "static inline int iree_amdgpu_target_label_fragment(const char* target,",
            "                                                    char* buffer,",
            "                                                    size_t capacity) {",
            "  if (!target || !buffer || capacity == 0) {",
            "    return 0;",
            "  }",
            "  size_t i = 0;",
            "  for (; target[i] != '\\0'; ++i) {",
            "    if (i + 1 >= capacity) {",
            "      buffer[0] = '\\0';",
            "      return 0;",
            "    }",
            "    const char c = target[i];",
            "    buffer[i] = (c == '-' || c == '.') ? '_' : c;",
            "  }",
            "  buffer[i] = '\\0';",
            "  return 1;",
            "}",
            "",
            "#endif  // IREE_BUILD_TOOLS_AMDGPU_TARGET_MAP_H_",
            "",
        ]
    )
    return "\n".join(lines)


def generated_outputs(repo_root):
    build_tools_output_dir = repo_root / "build_tools/amdgpu"
    gpu_catalog_path = "runtime/src/iree/hal/driver/amd/gpu/target/identity_catalog.inl"
    return {
        build_tools_output_dir / "target_map.bzl": render_bzl(),
        build_tools_output_dir / "target_map.cmake": render_cmake(),
        build_tools_output_dir / "elf_machine_map.inl": render_elf_machine_map_inl(),
        build_tools_output_dir / "target_map.h": render_header(),
        repo_root / gpu_catalog_path: render_runtime_identity_catalog_inl(
            repo_root, gpu_catalog_path, "IREE_HAL_AMD_GPU"
        ),
    }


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
    print("AMDGPU target map generated files are up to date.")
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
    validate_processor_table_coverage(repo_root)
    outputs = generated_outputs(repo_root)
    if args.check:
        return check_outputs(repo_root, outputs)
    return write_outputs(outputs)


if __name__ == "__main__":
    sys.exit(main())
