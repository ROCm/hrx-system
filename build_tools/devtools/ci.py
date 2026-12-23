#!/usr/bin/env python3
# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Local runner for source-tree IREE CI jobs."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_PY_ROOT = str(REPO_ROOT)
if _REPO_PY_ROOT not in sys.path:
    sys.path.insert(0, _REPO_PY_ROOT)
_LOOM_PY_ROOT = str(REPO_ROOT / "loom" / "py")
if _LOOM_PY_ROOT not in sys.path:
    sys.path.insert(0, _LOOM_PY_ROOT)

from loom.build_tools import target_presets
from loom.build_tools.bazel import configure as loom_configure
from runtime.build_tools.bazel import configure as runtime_configure

DEFAULT_CMAKE_CI_BUILD_ROOT = Path("build/ci")
TSAN_SUPPRESSIONS_FILE = REPO_ROOT / "build_tools/devtools/tsan.supp"
CMAKE_SANITIZER_OPTIONS = {
    "asan": ("-DIREE_ENABLE_ASAN=ON",),
    "msan": ("-DIREE_ENABLE_MSAN=ON",),
    "tsan": ("-DIREE_ENABLE_TSAN=ON",),
    "ubsan": ("-DIREE_ENABLE_UBSAN=ON",),
}
CMAKE_HAL_DRIVER_DEFINES = tuple(
    (driver, option)
    for option, driver in runtime_configure.DRIVER_DEFINES.items()
    if driver != "task"
)
CMAKE_LOOM_ARCH_DEFINES = tuple(
    (architecture, option)
    for option, architecture in target_presets.ARCH_DEFINES.items()
)
CMAKE_LOOM_EMIT_DEFINES = tuple(
    (artifact_format, option)
    for option, artifact_format in target_presets.EMIT_DEFINES.items()
)
CMAKE_LOOM_EXECUTE_DEFINES = tuple(
    (substrate, option) for option, substrate in target_presets.EXECUTE_DEFINES.items()
)
CMAKE_LOOM_IMPORTER_DEFINES = tuple(
    (importer, option) for option, importer in loom_configure.IMPORT_DEFINES.items()
)
CI_SUPPORTED_HAL_DRIVERS = frozenset(
    ("task", *(driver for driver, _ in CMAKE_HAL_DRIVER_DEFINES))
)
REPOSITORY_BUILD_HAL_DRIVERS = (
    "amd",
    *(
        driver
        for driver in runtime_configure.ALL_DRIVERS
        if driver != "amd" and driver not in runtime_configure.AMD_ENGINES
    ),
)
REPOSITORY_BUILD_LOOM_ARCHITECTURES = loom_configure.ARCHITECTURES
REPOSITORY_BUILD_LOOM_ARTIFACT_FORMATS = loom_configure.ARTIFACT_FORMATS
REPOSITORY_BUILD_LOOM_EXECUTION_SUBSTRATES = loom_configure.EXECUTION_SUBSTRATES
REPOSITORY_BUILD_LOOM_IMPORTERS = loom_configure.IMPORTERS
ROCM_PINNED_DEPENDENCY_MODE_OPTION = "-DIREE_ROCM_DEPENDENCY_MODE=pinned"
BAZEL_COMMANDS = {
    "iree-bazel-amd-client": ("amd-client", None),
    "iree-bazel-amd-client-asan": ("amd-client", "asan"),
    "iree-bazel-xdna": ("xdna", None),
    "iree-bazel-xdna-asan": ("xdna", "asan"),
    "iree-bazel-cpu": ("cpu", None),
    "iree-bazel-repository-build": ("repository-build", None),
    "iree-bazel-repository-integration": ("repository-integration", None),
    "iree-bazel-repository-shared-tools": ("repository-shared-tools", None),
    "iree-bazel-cpu-shared-tools-asan": ("cpu-shared-tools", "asan"),
    "iree-bazel-cpu-asan": ("cpu", "asan"),
    "iree-bazel-cpu-msan": ("cpu", "msan"),
    "iree-bazel-cpu-tsan": ("cpu", "tsan"),
    "iree-bazel-cpu-ubsan": ("cpu", "ubsan"),
    "iree-bazel-cpu-sanitizers": ("cpu", "all"),
    "iree-bazel-amdgpu": ("amdgpu", None),
    "iree-bazel-amdgpu-asan": ("amdgpu", "asan"),
    "iree-bazel-amdgpu-tsan": ("amdgpu", "tsan"),
    "iree-bazel-amdgpu-ubsan": ("amdgpu", "ubsan"),
    "iree-bazel-amdgpu-native": ("amdgpu-native", None),
    "iree-bazel-amdgpu-native-asan": ("amdgpu-native", "asan"),
    "iree-bazel-loom-amdgpu": ("loom-amdgpu", None),
    "iree-bazel-vulkan": ("vulkan", None),
}
CMAKE_COMMANDS = {
    "hrx-cmake-repository-build": ("hrx-repository-build", None),
    "iree-cmake-xdna": ("xdna", None),
    "iree-cmake-xdna-asan": ("xdna", "asan"),
    "iree-cmake-cpu": ("cpu", None),
    "iree-cmake-shared-tools": ("shared-tools", None),
    "iree-cmake-repository-build": ("repository-build", None),
    "iree-cmake-cpu-asan": ("cpu", "asan"),
    "iree-cmake-cpu-msan": ("cpu", "msan"),
    "iree-cmake-cpu-tsan": ("cpu", "tsan"),
    "iree-cmake-cpu-ubsan": ("cpu", "ubsan"),
    "iree-cmake-cpu-sanitizers": ("cpu", "all"),
    "iree-cmake-amdgpu": ("amdgpu", None),
    "iree-cmake-amdgpu-asan": ("amdgpu", "asan"),
    "iree-cmake-amdgpu-msan": ("amdgpu", "msan"),
    "iree-cmake-amdgpu-tsan": ("amdgpu", "tsan"),
    "iree-cmake-amdgpu-ubsan": ("amdgpu", "ubsan"),
    "iree-cmake-amdgpu-sanitizers": ("amdgpu", "all"),
    "iree-cmake-loom-amdgpu": ("loom-amdgpu", None),
    "iree-cmake-vulkan": ("vulkan", None),
    "iree-cmake-vulkan-asan": ("vulkan", "asan"),
    "iree-cmake-vulkan-msan": ("vulkan", "msan"),
    "iree-cmake-vulkan-tsan": ("vulkan", "tsan"),
    "iree-cmake-vulkan-ubsan": ("vulkan", "ubsan"),
    "iree-cmake-vulkan-sanitizers": ("vulkan", "all"),
}
CMAKE_SANITIZER_SMOKE_COMMAND = "iree-cmake-sanitizer-smoke"
if __package__:
    from . import ci_config
else:
    from build_tools.devtools import ci_config

from build_tools.amdgpu import target_map
from build_tools.ci import windows_diagnostics
from build_tools.devtools import (
    bazel_profile_summary,
    bazel_test_results,
    run_requirements,
)


@dataclass(frozen=True)
class RequirementAudit:
    # Read-only command exposing tags before resource filtering.
    argv: tuple[str, ...]
    # Parser that rejects undeclared requirements in the command output.
    validate: Callable[[str], None]


@dataclass(frozen=True)
class CiStep:
    name: str
    argv: tuple[str, ...]
    # Per-step overrides; None removes an inherited variable in this child only.
    env: tuple[tuple[str, str | None], ...] = ()
    # Metadata preflight that must succeed before executing a test command.
    requirement_audit: RequirementAudit | None = None
    # Bazel execution profile summarized after this command completes.
    bazel_profile: Path | None = None
    # Current-invocation Bazel test evidence staged after this command.
    test_results: bazel_test_results.BazelTestResultsCapture | None = None

    def command_line(self) -> str:
        unset_args = tuple(
            arg for key, value in self.env if value is None for arg in ("-u", key)
        )
        env_args = tuple(
            f"{key}={value}" for key, value in self.env if value is not None
        )
        prefix = ("env",) + unset_args if unset_args else ()
        return shlex.join(prefix + env_args + self.argv)


@dataclass(frozen=True)
class StepResult:
    step: CiStep
    returncode: int

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def command_targets(explicit_targets: list[str] | None = None) -> tuple[str, ...]:
    if explicit_targets:
        return tuple(explicit_targets)
    targets = []
    for directory in ci_config.IREE_TARGET_DIRECTORIES:
        if (REPO_ROOT / directory).is_dir():
            targets.append(f"//{directory}/...")
    if not targets:
        raise RuntimeError("no IREE target directories exist in this checkout")
    return tuple(targets)


def dev_command(*args: str) -> tuple[str, ...]:
    return (os.environ.get("IREE_CI_PYTHON", "python3"), "dev.py", *args)


def sanitizer_env(config: str | None) -> tuple[tuple[str, str], ...]:
    if config not in CMAKE_SANITIZER_OPTIONS:
        return ()
    environment = []
    if config == "tsan":
        environment.append(("TSAN_OPTIONS", f"suppressions={TSAN_SUPPRESSIONS_FILE}"))

    # Bazel's test environment does not inherit the host toolchain's PATH.
    # Pass the symbolizer explicitly so sanitizer failures retain source frames.
    symbolizer_key = f"{config.upper()}_SYMBOLIZER_PATH"
    symbolizer = os.environ.get(symbolizer_key)
    if not symbolizer and (rocm_root := os.environ.get("HRX_ROCM_ROOT")):
        executable = (
            "llvm-symbolizer.exe" if sys.platform == "win32" else "llvm-symbolizer"
        )
        candidate = Path(rocm_root) / "lib" / "llvm" / "bin" / executable
        if candidate.is_file():
            symbolizer = str(candidate)
    if not symbolizer:
        symbolizer = shutil.which("llvm-symbolizer")
    if symbolizer:
        environment.append((symbolizer_key, symbolizer))
    return tuple(environment)


def platform_coverage_enabled() -> bool:
    selection = os.environ.get("IREE_CI_PLATFORM_COVERAGE", "0")
    if selection not in ("0", "1"):
        raise ValueError("IREE_CI_PLATFORM_COVERAGE must be 0 or 1")
    return selection == "1"


def platform_coverage_build_steps(step: CiStep) -> list[CiStep]:
    return [step] if platform_coverage_enabled() else []


def codec_options(build_system: str) -> tuple[str, ...]:
    enabled = platform_coverage_enabled()
    groups = (
        ("image", ci_config.OPTIONAL_IMAGE_CODECS),
        ("audio", ci_config.OPTIONAL_AUDIO_CODECS),
    )
    if build_system == "cmake":
        return tuple(
            "-DIREE_CODEC_"
            + kind.upper()
            + "_CODECS="
            + ";".join(codecs if enabled else ())
            for kind, codecs in groups
        )
    return tuple(
        "--//runtime/config/codec:"
        + kind
        + "_codecs="
        + ",".join(codecs if enabled else ())
        for kind, codecs in groups
    )


# Bazel test actions do not inherit the client environment. Preserve the
# selectors that establish the runner's GPU lease without choosing one here.
AMD_DEVICE_VISIBILITY_ENV_VARS = (
    "HAL_AMD_GPU_ASSIGNMENT",
    "HAL_VISIBLE_XDNA_DEVICES",
    "HAL_VISIBLE_RDNA_DEVICES",
    "HAL_VISIBLE_CDNA_DEVICES",
    "HAL_VISIBLE_AMDGPU_DEVICES",
    "AMDF_CTS_GPU_NATIVE_IDENTITY",
)


def amd_test_env() -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, value)
        for name in AMD_DEVICE_VISIBILITY_ENV_VARS
        if (value := os.environ.get(name)) is not None
    )


def amd_cmake_test_env() -> tuple[tuple[str, str | None], ...]:
    environment = amd_test_env()
    if "HAL_AMD_GPU_ASSIGNMENT" not in os.environ:
        return environment
    # CTest inherits the job environment, unlike Bazel test actions. HIP-on-HRX
    # filters the HAL-visible list, so a foreign runtime's original ordinal must
    # not filter that already-assigned list again. Foreign tools keep their own
    # masks, and individual tests may still set masks to exercise HIP behavior.
    return environment + tuple(
        (name, None)
        for name in (
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        )
    )


def amd_gpu_cts_test_env(target_selector: str) -> tuple[tuple[str, str], ...]:
    # Exclude only HAL backend suffixes. Native AQL/PM4/SDMA tests retain their
    # own capability admission regardless of the selected GPU architecture.
    backends = ci_config.AMD_GPU_CTS_BACKENDS
    families = set()
    for selector in re.split("[,;]", target_selector):
        selector = selector.strip()
        if selector in backends:
            families.add(selector)
            continue
        try:
            members = target_map.exact_targets_for_selection(selector)
        except ValueError:
            # Build flags validate selectors. An unclassified request cannot
            # justify removing a backend from the test filter.
            return ()
        families.update(target_map.EXACT_TARGET_ARCHITECTURES[p] for p in members)
    if len(families) != 1 or not families.issubset(backends):
        return ()
    positive, _, negative = os.environ.get("GTEST_FILTER", "*").partition("-")
    exclusions = [negative] if negative else []
    for name in backends:
        if name not in families:
            exclusions.extend((f"CTS*/*/{name}", f"CTS*/*/{name}_*"))
    return (("GTEST_FILTER", positive + "-" + ":".join(exclusions)),)


def vulkan_device_test_env() -> tuple[tuple[str, str], ...]:
    return tuple(
        (name, value)
        for name in (
            "DRI_PRIME",
            "HAL_AMD_GPU_ASSIGNMENT",
            "AMDF_CTS_GPU_NATIVE_IDENTITY",
        )
        if (value := os.environ.get(name))
    )


def cmake_amdgpu_toolchain_options() -> tuple[str, ...]:
    rocm_root = os.environ.get("HRX_ROCM_ROOT")
    rocm_path_option = (
        (f"-DIREE_HAL_AMDGPU_DEVICE_TOOLCHAIN_ROCM_PATH={rocm_root}",)
        if rocm_root
        else ()
    )
    return ("-DIREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=rocm",) + rocm_path_option


def cmake_tests_enabled(sanitizer: str | None) -> bool:
    if sanitizer is None:
        return True
    if sanitizer in ci_config.SANITIZER_TEST_CONFIGS:
        return True
    if sanitizer in ci_config.CMAKE_SANITIZER_BUILD_CONFIGS:
        return False
    raise ValueError(f"unknown CMake sanitizer config: {sanitizer}")


def cmake_dev_command(command_name: str, *args: str) -> tuple[str, ...]:
    build_root = Path(
        os.environ.get("IREE_CI_CMAKE_BUILD_ROOT", DEFAULT_CMAKE_CI_BUILD_ROOT)
    )
    build_dir = build_root / command_name
    return dev_command("--cmake-build-dir", str(build_dir), "cmake", *args)


def validate_enabled_drivers(enabled_drivers: tuple[str, ...]) -> frozenset[str]:
    enabled_driver_set = frozenset(enabled_drivers)
    unsupported_drivers = enabled_driver_set.difference(CI_SUPPORTED_HAL_DRIVERS)
    if unsupported_drivers:
        raise ValueError(
            "unsupported CI HAL driver(s): " + ", ".join(sorted(unsupported_drivers))
        )
    if "amd" in enabled_driver_set:
        enabled_driver_set |= {"amd-gpu", "amd-xdna"}
    return enabled_driver_set


def amd_gpu_device_compiler_options() -> tuple[str, ...]:
    # The native HAL consumes HIP code objects without loading ROCr. Its CTS
    # still compiles real HIP inputs with the installed ROCm device toolchain.
    options = ("--repo_env=IREE_HAL_AMDGPU_DEVICE_TOOLCHAIN=rocm",)
    if rocm_root := os.environ.get("HRX_ROCM_ROOT"):
        options += (f"--repo_env=IREE_ROCM_PATH={rocm_root}",)
    return options


def amd_gpu_windows_weights_step(
    options: tuple[str, ...], config: str | None
) -> CiStep:
    return bazel_test_step(
        "Test AMD GPU weight streaming",
        (ci_config.AMD_GPU_WEIGHTS_TARGET,),
        config=config,
        available_resources=ci_config.AMDGPU_WINDOWS_RESOURCES,
        test_env=amd_test_env(),
        bazel_options=options
        + (
            "--test_arg=--weight_device_uri=rdna",
            "--test_filter=Streaming/*",
        ),
    )


def bazel_configure_step(
    enabled_drivers: tuple[str, ...] = (),
    *,
    enabled_loom_architectures: tuple[str, ...] | None = None,
    enabled_loom_artifact_formats: tuple[str, ...] | None = None,
    enabled_loom_execution_substrates: tuple[str, ...] | None = None,
    enabled_loom_importers: tuple[str, ...] | None = None,
    extra_options: tuple[str, ...] = (),
) -> CiStep:
    enabled_driver_set = validate_enabled_drivers(enabled_drivers)
    drivers = sorted((enabled_driver_set | {"task"}) - {"amd"})
    command = [
        "bazel",
        "configure",
        runtime_configure.NATIVE_DRIVER_FLAG + "=" + ",".join(drivers),
    ]
    if "amd-gpu" in enabled_driver_set:
        command.append(ROCM_PINNED_DEPENDENCY_MODE_OPTION)
        rocm_root = os.environ.get("HRX_ROCM_ROOT")
        if rocm_root:
            command.append(f"-DIREE_ROCM_PATH={rocm_root}")
    if enabled_loom_architectures is not None:
        command.append(
            loom_configure.NATIVE_ARCH_FLAG + "=" + ",".join(enabled_loom_architectures)
        )
    if enabled_loom_artifact_formats is not None:
        command.append(
            loom_configure.NATIVE_EMIT_FLAG
            + "="
            + ",".join(enabled_loom_artifact_formats)
        )
    if enabled_loom_execution_substrates is not None:
        command.append(
            loom_configure.NATIVE_EXECUTE_FLAG
            + "="
            + ",".join(enabled_loom_execution_substrates)
        )
    if enabled_loom_importers is not None:
        command.append(
            loom_configure.NATIVE_IMPORT_FLAG + "=" + ",".join(enabled_loom_importers)
        )
    return CiStep(
        "Configure Bazel",
        dev_command(*command, *codec_options("bazel"), *extra_options),
    )


def bazel_build_step(
    name: str,
    targets: tuple[str, ...],
    config: str | None = None,
    bazel_options: tuple[str, ...] = (),
) -> CiStep:
    command = [
        "bazel",
        "build",
        *ci_config.BAZEL_DEFAULT_OPTIONS,
        *codec_options("bazel"),
    ]
    if config is not None:
        command.append(f"--config={config}")
    command.extend(bazel_options)
    if any(target.startswith("-") for target in targets):
        command.append("--")
    command.extend(targets)
    return CiStep(name, dev_command(*command))


def bazel_fuzz_build_step() -> CiStep:
    return CiStep(
        "Build repository fuzz targets",
        dev_command(
            "bazel",
            "fuzz",
            "--compile-only",
            *ci_config.BAZEL_DEFAULT_OPTIONS,
            "--//loom/config/import:enable=cxx",
            *codec_options("bazel"),
            "//...",
        ),
    )


def bazel_test_step(
    name: str,
    targets: tuple[str, ...],
    config: str | None = None,
    test_tag_filters: tuple[str, ...] = (),
    test_language_filters: tuple[str, ...] = (),
    test_env: tuple[tuple[str, str], ...] = (),
    bazel_options: tuple[str, ...] = (),
    available_resources: tuple[str, ...] = (),
    build_all_requested_targets: bool = False,
) -> CiStep:
    for option_name, argument_name in (
        ("--test_tag_filters", "test_tag_filters"),
        ("--test_lang_filters", "test_language_filters"),
    ):
        if any(option.split("=", 1)[0] == option_name for option in bazel_options):
            raise ValueError(f"Use {argument_name} to compose Bazel test filters")
    options = list(ci_config.BAZEL_DEFAULT_OPTIONS)
    options.extend(codec_options("bazel"))
    if config is not None:
        options.append(f"--config={config}")
    for key, value in sanitizer_env(config) + test_env:
        options.append(f"--test_env={key}={value}")
    options.extend(bazel_options)
    if not build_all_requested_targets:
        options.append("--build_tests_only")
    # Focus filters compose with mandatory all-participant admission.
    test_tag_filters = tuple(
        dict.fromkeys(
            test_tag_filters + run_requirements.bazel_exclusions(available_resources)
        )
    )
    if test_tag_filters:
        options.append("--test_tag_filters=" + ",".join(test_tag_filters))
    if test_language_filters:
        options.append("--test_lang_filters=" + ",".join(test_language_filters))
    command = ["bazel", "test", *options]
    if any(target.startswith("-") for target in targets):
        command.append("--")
    command.extend(targets)
    return CiStep(
        name,
        dev_command(*command),
        requirement_audit=RequirementAudit(
            dev_command(
                "bazel", "query", *run_requirements.bazel_audit_query_args(targets)
            ),
            run_requirements.audit_bazel_json,
        ),
    )


def bazel_run_step(
    name: str,
    target: str,
    program_args: tuple[str, ...] = (),
    bazel_options: tuple[str, ...] = (),
) -> CiStep:
    command = [
        "bazel",
        "run",
        *ci_config.BAZEL_DEFAULT_OPTIONS,
        *codec_options("bazel"),
        *bazel_options,
        target,
    ]
    if program_args:
        command.extend(("--", *program_args))
    return CiStep(name, dev_command(*command))


def cmake_configure_step(
    command_name: str,
    *,
    enabled_drivers: tuple[str, ...] = (),
    enabled_loom_architectures: tuple[str, ...] | None = None,
    enabled_loom_artifact_formats: tuple[str, ...] | None = None,
    enabled_loom_execution_substrates: tuple[str, ...] | None = None,
    enabled_loom_importers: tuple[str, ...] | None = None,
    amdgpu_target_selector: str | None = ci_config.DEFAULT_AMDGPU_TARGET_SELECTOR,
    sanitizer: str | None = None,
    build_tests: bool | None = None,
    build_libhrx: bool = False,
    extra_options: tuple[str, ...] = (),
) -> CiStep:
    enabled_driver_set = validate_enabled_drivers(enabled_drivers)
    loom_capability_axes = (
        enabled_loom_architectures,
        enabled_loom_artifact_formats,
        enabled_loom_execution_substrates,
    )
    if any(axis is not None for axis in loom_capability_axes) and any(
        axis is None for axis in loom_capability_axes
    ):
        raise ValueError(
            "CMake Loom capability selection requires architecture, artifact, "
            "and execution lists together"
        )
    tests_enabled = (
        cmake_tests_enabled(sanitizer) if build_tests is None else build_tests
    )
    command = [
        "configure",
        "--fresh",
        "-GNinja",
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        f"-DIREE_BUILD_TESTS={'ON' if tests_enabled else 'OFF'}",
        f"-DIREE_BUILD_BENCHMARKS={'ON' if tests_enabled else 'OFF'}",
        "-DIREE_ENABLE_LIBBACKTRACE=OFF",
        f"-DLIBHRX_BUILD={'ON' if build_libhrx else 'OFF'}",
        "-DIREE_ENABLE_VULKAN=OFF",
        "-DIREE_ENABLE_D3D12=OFF",
        *codec_options("cmake"),
    ]
    for driver, define in CMAKE_HAL_DRIVER_DEFINES:
        command.append(f"-D{define}={'ON' if driver in enabled_driver_set else 'OFF'}")
    if enabled_loom_architectures is not None:
        command.append("-DLOOM_TARGET_DEFAULT=OFF")
        enabled_loom_architecture_set = frozenset(enabled_loom_architectures)
        for architecture, define in CMAKE_LOOM_ARCH_DEFINES:
            command.append(
                f"-D{define}={'ON' if architecture in enabled_loom_architecture_set else 'OFF'}"
            )
    if enabled_loom_artifact_formats is not None:
        enabled_loom_artifact_format_set = frozenset(enabled_loom_artifact_formats)
        for artifact_format, define in CMAKE_LOOM_EMIT_DEFINES:
            command.append(
                f"-D{define}={'ON' if artifact_format in enabled_loom_artifact_format_set else 'OFF'}"
            )
    if enabled_loom_execution_substrates is not None:
        enabled_loom_execution_substrate_set = frozenset(
            enabled_loom_execution_substrates
        )
        for substrate, define in CMAKE_LOOM_EXECUTE_DEFINES:
            command.append(
                f"-D{define}={'ON' if substrate in enabled_loom_execution_substrate_set else 'OFF'}"
            )
    if enabled_loom_importers is not None:
        enabled_loom_importer_set = frozenset(enabled_loom_importers)
        for importer, define in CMAKE_LOOM_IMPORTER_DEFINES:
            command.append(
                f"-D{define}={'ON' if importer in enabled_loom_importer_set else 'OFF'}"
            )
    if "amd-gpu" in enabled_driver_set:
        command.append(ROCM_PINNED_DEPENDENCY_MODE_OPTION)
        if amdgpu_target_selector is not None:
            command.append(f"-DIREE_HAL_AMD_GPU_TARGETS={amdgpu_target_selector}")
    if sanitizer is not None:
        command.append("-DIREE_ENABLE_ASSERTIONS=ON")
        command.extend(CMAKE_SANITIZER_OPTIONS[sanitizer])
    return CiStep(
        "Configure CMake", cmake_dev_command(command_name, *command, *extra_options)
    )


def cmake_build_step(
    command_name: str,
    name: str,
    targets: tuple[str, ...] = (),
) -> CiStep:
    parallelism = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL")
    parallel_args = ("--parallel", parallelism) if parallelism else ("--parallel",)
    return CiStep(
        name,
        cmake_dev_command(command_name, "build", *targets, *parallel_args),
    )


def cmake_explicit_build_steps(
    command_name: str,
    name: str,
    targets: tuple[str, ...] = (),
    *,
    tests_enabled: bool,
) -> list[CiStep]:
    step = cmake_build_step(command_name, name, targets)
    if not tests_enabled:
        return [step]
    return platform_coverage_build_steps(step)


def combine_ctest_regex(*regexes: str) -> str:
    return "|".join(f"({regex})" for regex in regexes if regex)


def cmake_test_step(
    command_name: str,
    name: str,
    *,
    regex: str | None = None,
    label_regex: str | None = None,
    label_exclude_regex: str | None = None,
    exclude_regex: str = "",
    env: tuple[tuple[str, str | None], ...] = (),
    parallelism: int = 8,
    available_resources: tuple[str, ...] = (),
) -> CiStep:
    command = ["test", "--parallel", str(parallelism), "--no-tests=error"]
    if regex:
        command.extend(["-R", regex])
    if exclude_regex:
        command.extend(["-E", exclude_regex])
    if label_regex:
        command.extend(["-L", label_regex])
    if label_exclude_regex:
        command.extend(["-LE", label_exclude_regex])
    audit_command = cmake_dev_command(command_name, *command, "--show-only=json-v1")
    # CTest -LE accepts one regex; combine admission with caller exclusions.
    unavailable = run_requirements.ctest_exclusion_regex(available_resources)
    if unavailable:
        if label_exclude_regex:
            command[-1] = combine_ctest_regex(label_exclude_regex, unavailable)
        else:
            command.extend(["-LE", unavailable])
    return CiStep(
        name,
        cmake_dev_command(command_name, *command),
        env=env,
        requirement_audit=RequirementAudit(
            audit_command, run_requirements.audit_ctest_json
        ),
    )


def cpu_steps(targets: tuple[str, ...]) -> list[CiStep]:
    scoped_targets = targets + ci_config.CPU_BAZEL_TARGET_EXCLUDES
    return [
        bazel_configure_step(),
        # Negative target patterns keep XFAILs out of execution but also remove
        # them from this test graph. The separate platform build owns compile
        # coverage for those excluded targets.
        *platform_coverage_build_steps(bazel_build_step("Build IREE", scoped_targets)),
        bazel_test_step(
            "Test IREE",
            scoped_targets + ci_config.CPU_XFAIL_TARGETS,
            test_tag_filters=ci_config.CPU_RESOURCE_TAG_EXCLUDES,
        ),
    ]


def repository_configure_step() -> CiStep:
    return bazel_configure_step(
        enabled_drivers=REPOSITORY_BUILD_HAL_DRIVERS,
        enabled_loom_architectures=REPOSITORY_BUILD_LOOM_ARCHITECTURES,
        enabled_loom_artifact_formats=REPOSITORY_BUILD_LOOM_ARTIFACT_FORMATS,
        enabled_loom_execution_substrates=REPOSITORY_BUILD_LOOM_EXECUTION_SUBSTRATES,
        enabled_loom_importers=REPOSITORY_BUILD_LOOM_IMPORTERS,
        extra_options=ci_config.REPOSITORY_BAZEL_OPTIONS,
    )


def repository_device_build_options(amdgpu_target_selector: str) -> tuple[str, ...]:
    if not os.environ.get("HRX_ROCM_ROOT"):
        raise ValueError("repository device compilation requires HRX_ROCM_ROOT")
    return (
        runtime_configure.NATIVE_AMDGPU_TARGETS_FLAG + "=" + amdgpu_target_selector,
    )


def repository_build_steps(
    amdgpu_target_selector: str | None = None,
    compilation_mode: str | None = None,
) -> list[CiStep]:
    targets = ("//...",)
    options = ci_config.REPOSITORY_BUILD_BAZEL_OPTIONS
    if compilation_mode is not None:
        options += (f"--compilation_mode={compilation_mode}",)
    if amdgpu_target_selector is not None:
        targets += ci_config.BAZEL_REPOSITORY_DEVICE_TARGETS
        options += repository_device_build_options(amdgpu_target_selector)
    return [
        repository_configure_step(),
        bazel_build_step("Build repository", targets, bazel_options=options),
    ]


def repository_integration_steps(
    amdgpu_target_selector: str | None = None,
) -> list[CiStep]:
    platform_coverage = platform_coverage_enabled()
    test_tag_filters = ci_config.CPU_RESOURCE_TAG_EXCLUDES
    test_language_filters: tuple[str, ...] = ()
    if not platform_coverage:
        # The secondary compiler lane keeps focused native tests while the
        # platform lane owns portable Python and corpus scenario coverage.
        test_tag_filters += ("-loom-corpus",)
        test_language_filters = ci_config.PYTHON_TEST_BAZEL_LANGUAGE_EXCLUSIONS
    steps = [
        repository_configure_step(),
        # The integration lane owns both complete compiler coverage and host
        # tests. One Bazel graph lets tests start as soon as their prerequisites
        # complete while still building targets filtered from execution.
        bazel_test_step(
            "Test repository",
            ci_config.BAZEL_REPOSITORY_TEST_TARGETS,
            test_tag_filters=test_tag_filters,
            test_language_filters=test_language_filters,
            bazel_options=ci_config.REPOSITORY_BUILD_BAZEL_OPTIONS,
            build_all_requested_targets=True,
        ),
    ]
    if amdgpu_target_selector is not None:
        # The device probe is manual and needs an explicit target selector.
        # Keep that setting off the complete repository graph so the preceding
        # combined build-and-test graph retains one host configuration.
        steps.append(
            bazel_build_step(
                "Build repository AMDGPU device probe",
                ci_config.BAZEL_REPOSITORY_DEVICE_TARGETS,
                bazel_options=ci_config.REPOSITORY_BUILD_BAZEL_OPTIONS
                + repository_device_build_options(amdgpu_target_selector),
            )
        )
    return steps


def shared_tool_bazel_step(
    config: str | None = None, bazel_options: tuple[str, ...] = ()
) -> CiStep:
    return bazel_test_step(
        "Test shared Loom tools",
        (
            "//loom/src/loom/tools/loom-compile:execution_test",
            "//loom/src/loom/tools/loom-opt:execution_test",
            "//loom/src/loom/tools/loom-format:execution_test",
            "//loom/src/loom/tools/loom-link:cli_test",
            "//loom/src/loom/tools/loom-run:execution_test",
            "//loom/src/loom/tools/loom-analyze:execution_test",
            "//loom/src/loom/tools/loom-reduce:execution_test",
            "//loom/src/loom/tooling/target/cpu/test:run_cxx_input_test",
            "//loom/src/loom/import/cxx/binding/test/contracts:contracts_export_test",
            "//loom/src/loom/import/cxx/binding/test/data:views_export_test",
            "//loom/src/loom/import/cxx/binding/test/kernel:kernel_export_test",
            "//loom/src/loom/import/cxx/binding/test/pipeline:command_export_test",
            "//loom/src/loom/import/cxx/lifetime/test:destruction_export_test",
            "//loom/src/loom/import/cxx/symbol/test:symbol_export_test",
            "//loom/src/loom/import/cxx/value/test/vector:vector_export_test",
            "//loom/src/loom/tools/loom-import-cxx:execution_test",
            "//loom/src/loom/tools/loom-serve:execution_test",
            "//loom/src/loom/tools/loom-check:execution_test",
            "//loom/src/loom/tools/loom-check/test:core_test",
            "//loom/src/loom/tools/loom-test:execution_test",
            "//loom/src/loom/tools/loom-test:scenario_execution_test",
            "//loom/src/loom/tools/loom-benchmark:execution_test",
            "//loom/src/loom/tooling/execution/hal:command_scenario_execution_test",
            "//loom/src/loom/tooling/execution/hal:command_scenario_specialization_test",
            "//loom/src/loom/tools/loom-benchmark/test:benchmark_scenario_correctness_test",
            "//loom/src/loom/tooling/target/cpu/serve:all",
        ),
        config=config,
        bazel_options=bazel_options + ("--//loom/config:shared_tools",),
    )


def cpu_sanitizer_steps(targets: tuple[str, ...]) -> list[CiStep]:
    steps = [bazel_configure_step()]
    for config in ci_config.BAZEL_CPU_SANITIZER_TEST_TAG_FILTERS:
        steps.extend(cpu_config_steps(targets, config))
    return steps


def cpu_config_steps(targets: tuple[str, ...], config: str) -> list[CiStep]:
    if config not in ci_config.BAZEL_CPU_SANITIZER_TEST_TAG_FILTERS:
        raise ValueError(f"unknown Bazel sanitizer config: {config}")
    test_tag_filters = ci_config.BAZEL_CPU_SANITIZER_TEST_TAG_FILTERS[config]
    scoped_targets = targets + ci_config.CPU_BAZEL_TARGET_EXCLUDES
    steps = []
    # Focused categories can use Python harnesses to launch instrumented native
    # subjects. Their tags own admission independently of the harness language.
    test_language_filters = ()
    if not test_tag_filters:
        # Negative sanitizer XFAIL patterns are absent from the test graph, so
        # the separate platform build owns their compile coverage.
        steps.extend(
            platform_coverage_build_steps(
                bazel_build_step(
                    f"Build IREE with {config.upper()}",
                    scoped_targets,
                    config=config,
                )
            )
        )
        if config == "asan":
            steps.extend(platform_coverage_build_steps(bazel_fuzz_build_step()))
        scoped_targets += ci_config.CPU_SANITIZERS_XFAIL_TARGETS
        test_language_filters = ci_config.PYTHON_TEST_BAZEL_LANGUAGE_EXCLUSIONS
    steps.append(
        bazel_test_step(
            f"Test IREE with {config.upper()}",
            scoped_targets,
            config=config,
            test_tag_filters=test_tag_filters + ci_config.CPU_RESOURCE_TAG_EXCLUDES,
            test_language_filters=test_language_filters,
        )
    )
    return steps


def xdna_steps(targets: tuple[str, ...], config: str | None) -> list[CiStep]:
    config_name = f" / {config.upper()}" if config is not None else ""
    # Native ELF consumers and the HAL share the XDNA provider.
    options = (
        "--//libamdf/config:families=xdna",
        "--//runtime/config/hal:drivers=task,amd-xdna",
    )
    return [
        bazel_configure_step(
            enabled_loom_architectures=("aie2p", "vm"),
            enabled_loom_artifact_formats=("elf", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
            extra_options=options,
        ),
        bazel_test_step(
            f"Test IREE / XDNA{config_name}",
            targets,
            config=config,
            test_tag_filters=ci_config.XDNA_BAZEL_TEST_TAG_FILTERS,
            available_resources=ci_config.XDNA_RESOURCES,
            test_env=amd_test_env(),
            bazel_options=options,
            build_all_requested_targets=platform_coverage_enabled(),
        ),
    ]


def amd_client_steps(targets: tuple[str, ...], config: str | None) -> list[CiStep]:
    config_name = f" / {config.upper()}" if config is not None else ""
    options = ci_config.AMD_CLIENT_BAZEL_OPTIONS
    default_targets = ci_config.AMD_CLIENT_BAZEL_TARGETS
    resources = ci_config.XDNA_RESOURCES
    test_tag_filters = ci_config.XDNA_BAZEL_TEST_TAG_FILTERS
    native_options = ()
    if sys.platform == "win32":
        options = ci_config.AMD_CLIENT_WINDOWS_BAZEL_OPTIONS
        default_targets = ci_config.AMD_CLIENT_WINDOWS_BAZEL_TARGETS
        resources = ci_config.AMD_CLIENT_WINDOWS_RESOURCES
        test_tag_filters += (
            ci_config.VULKAN_BAZEL_TEST_TAG_FILTERS
            + (ci_config.AMD_GPU_RUN_REQUIREMENT_TAG,)
            + ci_config.AMD_GPU_WINDOWS_TEST_TAG_FILTERS
        )
        native_options = (
            ci_config.AMD_CLIENT_GPU_BAZEL_OPTIONS + amd_gpu_device_compiler_options()
        )
    additional_steps = []
    if sys.platform == "win32" and not targets:
        additional_steps.append(
            amd_gpu_windows_weights_step(options + native_options, config)
        )
    targets = targets or default_targets
    return [
        bazel_configure_step(extra_options=options),
        bazel_test_step(
            f"Test IREE / AMD RDNA+XDNA{config_name}",
            targets,
            config=config,
            test_tag_filters=test_tag_filters,
            available_resources=resources,
            test_env=amd_test_env() + amd_gpu_cts_test_env("rdna"),
            bazel_options=options + native_options,
            build_all_requested_targets=platform_coverage_enabled(),
        ),
        *additional_steps,
    ]


def amdgpu_steps(
    targets: tuple[str, ...],
    target_selector: str,
    enabled_loom_importers: tuple[str, ...] | None = None,
    *,
    config: str | None = None,
    build_only: bool = False,
) -> list[CiStep]:
    config_name = f" / {config.upper()}" if config is not None else ""
    configure = bazel_configure_step(
        enabled_drivers=("amd-gpu",),
        enabled_loom_architectures=("amdgpu", "vm"),
        enabled_loom_artifact_formats=("elf", "vm"),
        enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
        enabled_loom_importers=enabled_loom_importers,
    )
    bazel_options = (
        ci_config.AMDGPU_BAZEL_OPTIONS
        + amd_gpu_device_compiler_options()
        + (
            # Compiler compatibility and hardware execution share one target
            # selector so other architectures are rejected during analysis.
            "--//loom/config/arch/amdgpu:targets=" + target_selector,
            "--//runtime/src/iree/hal/driver/amd/gpu:targets=" + target_selector,
            "--//runtime/config/hal:drivers=task,amd-gpu",
        )
    )
    scoped_targets = (
        targets if build_only else targets + ci_config.AMDGPU_BAZEL_TARGET_EXCLUDES
    )
    build = bazel_build_step(
        f"Build IREE / AMDGPU{config_name}",
        scoped_targets,
        config=config,
        bazel_options=bazel_options,
    )
    if build_only:
        return [configure, build]

    if config is None:
        xfail_targets = ci_config.AMDGPU_XFAIL_TARGETS
    elif config == "tsan":
        xfail_targets = ci_config.AMDGPU_TSAN_SANITIZERS_XFAIL_TARGETS
    else:
        xfail_targets = ci_config.AMDGPU_SANITIZERS_XFAIL_TARGETS
    xfail_targets += ci_config.amdgpu_bazel_xfail_targets(target_selector)
    host_sanitizer_tag_filters = (
        (f"-{ci_config.HOST_TSAN_INCOMPATIBLE_TEST_LABEL}",) if config == "tsan" else ()
    )
    return [
        configure,
        # Keep XFAILed tests in compile coverage even though their negative
        # target patterns remove them from the execution graph.
        *platform_coverage_build_steps(build),
        bazel_test_step(
            f"Test IREE / AMDGPU{config_name}",
            scoped_targets + xfail_targets,
            config=config,
            test_tag_filters=(
                ci_config.AMDGPU_BAZEL_TEST_TAG_FILTERS + host_sanitizer_tag_filters
            ),
            available_resources=ci_config.AMDGPU_RESOURCES,
            test_env=amd_test_env() + amd_gpu_cts_test_env(target_selector),
            bazel_options=bazel_options,
        ),
    ]


def amdgpu_windows_steps(
    targets: tuple[str, ...], target_selector: str, config: str | None
) -> list[CiStep]:
    target_options = tuple(
        f"--test_arg=--amdf_gpu_target={target}"
        for selector in target_selector.split(",")
        for target in target_map.exact_targets_for_selection(selector)
    )
    options = (
        ci_config.AMDGPU_WINDOWS_BAZEL_OPTIONS
        + amd_gpu_device_compiler_options()
        + (
            "--//loom/config/arch/amdgpu:targets=" + target_selector,
            "--//runtime/src/iree/hal/driver/amd/gpu:targets=" + target_selector,
        )
    )
    config_name = f" / {config.upper()}" if config is not None else ""
    # A required finite PM4 copy establishes a usable GPU in the selected target
    # family. SDMA remains capability-admitted; its skip is not a proof.
    queue_options = (
        options
        + target_options
        + (
            "--test_arg=--amdf_require_test=Pm4KernelQueueTest.ExecutesMaterializedCopyData",
            "--test_arg=--gtest_fail_fast=1",
        )
    )
    steps = [
        bazel_configure_step(extra_options=ci_config.AMDGPU_WINDOWS_BAZEL_OPTIONS),
        bazel_test_step(
            "Query Windows GPU native queue capabilities",
            ("//libamdf/src/gpu/umd/wddm/provider:adapter_info_system_test",),
            config=config,
            available_resources=ci_config.AMDGPU_WINDOWS_RESOURCES,
            test_env=amd_test_env(),
            bazel_options=options + target_options + ("--test_output=all",),
        ),
        bazel_run_step(
            "Enumerate Windows GPU queue families",
            "//libamdf/examples:enumerate",
            bazel_options=options
            + ((f"--config={config}",) if config is not None else ()),
        ),
    ]
    for lifetime in ("process", "instance"):
        steps.append(
            bazel_test_step(
                f"Check Windows GPU finite copies / {lifetime}{config_name}",
                (ci_config.AMDGPU_WINDOWS_QUEUE_TARGET,),
                config=config,
                available_resources=ci_config.AMDGPU_WINDOWS_RESOURCES,
                test_env=amd_test_env(),
                bazel_options=queue_options
                + (
                    f"--test_arg=--amdf_native_lifetime={lifetime}",
                    "--test_filter=" + ci_config.AMDGPU_WINDOWS_COPY_FILTER,
                ),
            )
        )
    steps.append(
        bazel_test_step(
            f"Test Windows GPU coherent signals{config_name}",
            ("//libamdf/cts/gpu/pm4:pm4_dynamic",),
            config=config,
            available_resources=ci_config.AMDGPU_WINDOWS_RESOURCES,
            test_env=amd_test_env(),
            bazel_options=options
            + target_options
            + (
                "--test_env=GTEST_FAIL_FAST=1",
                "--test_filter=*Pm4AtomicStoreTest.*:*Pm4WaitTest.*:"
                "Pm4UnconditionalWaitTest.*",
            ),
        )
    )
    steps.append(
        bazel_test_step(
            f"Test IREE / Windows AMDGPU{config_name}",
            targets or ci_config.AMDGPU_WINDOWS_BAZEL_TARGETS,
            config=config,
            test_tag_filters=ci_config.AMD_GPU_WINDOWS_TEST_TAG_FILTERS,
            available_resources=ci_config.AMDGPU_WINDOWS_RESOURCES,
            test_env=amd_test_env() + amd_gpu_cts_test_env(target_selector),
            bazel_options=options + ("--test_env=GTEST_FAIL_FAST=1",),
        )
    )
    steps.append(
        bazel_test_step(
            f"Test Windows GPU queues / instance{config_name}",
            (ci_config.AMDGPU_WINDOWS_QUEUE_TARGET,),
            config=config,
            available_resources=ci_config.AMDGPU_WINDOWS_RESOURCES,
            test_env=amd_test_env(),
            bazel_options=queue_options
            + ("--test_arg=--amdf_native_lifetime=instance",),
        )
    )
    if not targets:
        steps.append(amd_gpu_windows_weights_step(options, config))
    return steps


def loom_amdgpu_bazel_steps() -> list[CiStep]:
    return [
        bazel_configure_step(
            enabled_loom_architectures=("amdgpu", "vm"),
            enabled_loom_artifact_formats=("elf", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
        ),
        bazel_test_step(
            "Test Loom AMDGPU compile coverage",
            ci_config.LOOM_AMDGPU_BAZEL_COMPILE_TEST_TARGETS,
            test_tag_filters=ci_config.CPU_RESOURCE_TAG_EXCLUDES,
        ),
    ]


def vulkan_steps(targets: tuple[str, ...]) -> list[CiStep]:
    scoped_targets = targets + ci_config.VULKAN_BAZEL_TARGET_EXCLUDES
    compile_xfails_separately = bool(ci_config.VULKAN_XFAIL_TARGETS)
    # A container that cannot create namespaces must fail instead of silently
    # downgrading to processwrapper-sandbox and hiding source-access problems.
    api_options = ("--//build_tools/vulkan/config:enabled=true",)
    bazel_options = api_options + (
        ("--spawn_strategy=linux-sandbox",) if sys.platform == "linux" else ()
    )
    compile_steps = (
        platform_coverage_build_steps(
            bazel_build_step(
                "Build IREE / Vulkan",
                scoped_targets,
                bazel_options=bazel_options,
            )
        )
        if compile_xfails_separately
        else []
    )
    return [
        bazel_configure_step(
            enabled_drivers=("vulkan",),
            enabled_loom_architectures=("spirv", "vm"),
            enabled_loom_artifact_formats=("spirv", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
            extra_options=api_options,
        ),
        *compile_steps,
        bazel_test_step(
            "Test IREE / Vulkan",
            scoped_targets + ci_config.VULKAN_XFAIL_TARGETS,
            test_tag_filters=ci_config.VULKAN_BAZEL_TEST_TAG_FILTERS,
            available_resources=ci_config.VULKAN_RESOURCES,
            test_env=vulkan_device_test_env(),
            bazel_options=bazel_options,
            build_all_requested_targets=(
                platform_coverage_enabled() and not compile_xfails_separately
            ),
        ),
    ]


def cmake_cpu_steps(command_name: str, sanitizer: str | None) -> list[CiStep]:
    sanitizer_name = f" with {sanitizer.upper()}" if sanitizer is not None else ""
    tests_enabled = cmake_tests_enabled(sanitizer)
    xfail_regex = (
        ci_config.CPU_SANITIZERS_CTEST_EXCLUDE_REGEX
        if sanitizer is not None
        else ci_config.CPU_CTEST_EXCLUDE_REGEX
    )
    exclude_regex = combine_ctest_regex(
        xfail_regex,
        ci_config.NON_CPU_HAL_DRIVER_CTEST_REGEX,
    )
    steps = [
        cmake_configure_step(command_name, sanitizer=sanitizer),
        *cmake_explicit_build_steps(
            command_name,
            f"Build IREE CMake{sanitizer_name}",
            tests_enabled=tests_enabled,
        ),
    ]
    if tests_enabled:
        steps.append(
            cmake_test_step(
                command_name,
                f"Test IREE CMake{sanitizer_name}",
                exclude_regex=exclude_regex,
                env=sanitizer_env(sanitizer),
                label_exclude_regex=combine_ctest_regex(
                    ci_config.CTEST_RESOURCE_LABEL_EXCLUDE_REGEX,
                    ci_config.CTEST_MANUAL_LABEL_EXCLUDE_REGEX,
                    (
                        ci_config.PYTHON_TEST_CTEST_LABEL_REGEX
                        if sanitizer is not None
                        else ""
                    ),
                ),
            )
        )
    return steps


def cmake_shared_tool_steps(command_name: str) -> list[CiStep]:
    return [
        cmake_configure_step(
            command_name,
            extra_options=("-DLOOM_LINK_SHARED_TOOLS=ON", "-DLOOM_IMPORT_CXX=ON"),
        ),
        cmake_build_step(
            command_name,
            "Build shared Loom tools",
            (
                "loom-compile",
                "loom-opt",
                "loom-format",
                "loom-link",
                "loom-run",
                "loom-analyze",
                "loom-reduce",
                "loom-import-cxx",
                "loom-serve",
                "loom-check",
                "loom-check-test",
                "loom-test",
                "loom-benchmark",
            ),
        ),
        cmake_test_step(
            command_name,
            "Test shared Loom tools",
            regex=(
                r"^(loom/tools/(loom-compile|loom-opt|loom-format|loom-link|loom-import-cxx|loom-run|loom-analyze|loom-reduce|loom-serve|loom-check|loom-test|loom-benchmark)/(execution_test|scenario_execution_test)"
                r"|loom/tools/loom-check/test/.*"
                r"|loom/tooling/execution/hal/command_scenario_(execution|specialization)_test"
                r"|loom/tools/loom-benchmark/test/benchmark_scenario_correctness_test"
                r"|loom/tooling/target/cpu/test/run_cxx_input_test"
                r"|loom/tooling/target/cpu/serve/serve_command_test)$"
            ),
        ),
    ]


def cmake_repository_build_steps(
    command_name: str, *, build_libhrx: bool = False
) -> list[CiStep]:
    enabled_drivers = REPOSITORY_BUILD_HAL_DRIVERS
    extra_options = (
        "-DIREE_HAL_DRIVER_TASK=ON",
        "-DIREE_ENABLE_VULKAN=ON",
        "-DIREE_ENABLE_D3D12=ON",
    )
    if build_libhrx and sys.platform == "darwin":
        # LibAMDF providers are supported on Linux and Windows. The macOS
        # repository build still covers the portable runtime, Loom, and LibHRX
        # products without inventing an unavailable AMD device provider.
        enabled_drivers = ("task",)
        extra_options = (
            "-DAMDF_BUILD=OFF",
            "-DIREE_HAL_DRIVER_TASK=ON",
            "-DLIBHRX_BUILD_HIP_BINDING=OFF",
        )
    smoke_regexes = (
        ci_config.CMAKE_HRX_REPOSITORY_SMOKE_CTEST_REGEXES
        if build_libhrx
        else ci_config.CMAKE_REPOSITORY_SMOKE_CTEST_REGEXES
    )
    return [
        cmake_configure_step(
            command_name,
            enabled_drivers=enabled_drivers,
            enabled_loom_architectures=REPOSITORY_BUILD_LOOM_ARCHITECTURES,
            enabled_loom_artifact_formats=REPOSITORY_BUILD_LOOM_ARTIFACT_FORMATS,
            enabled_loom_execution_substrates=REPOSITORY_BUILD_LOOM_EXECUTION_SUBSTRATES,
            enabled_loom_importers=REPOSITORY_BUILD_LOOM_IMPORTERS,
            amdgpu_target_selector=None,
            build_libhrx=build_libhrx,
            extra_options=extra_options,
        ),
        cmake_build_step(command_name, "Build repository"),
        cmake_test_step(
            command_name,
            "Test repository smoke",
            regex=combine_ctest_regex(*smoke_regexes),
            label_exclude_regex=combine_ctest_regex(
                ci_config.CTEST_RESOURCE_LABEL_EXCLUDE_REGEX,
                ci_config.CTEST_MANUAL_LABEL_EXCLUDE_REGEX,
            ),
            parallelism=2,
        ),
    ]


def cmake_xdna_steps(command_name: str, sanitizer: str | None) -> list[CiStep]:
    sanitizer_name = f" with {sanitizer.upper()}" if sanitizer is not None else ""
    tests_enabled = cmake_tests_enabled(sanitizer)
    package_regex = combine_ctest_regex(
        ci_config.AMDF_CTEST_REGEX, ci_config.XDNA_CTEST_PACKAGE_REGEX
    )
    steps = [
        cmake_configure_step(
            command_name,
            enabled_drivers=("amd-xdna",),
            enabled_loom_architectures=("aie2p", "vm"),
            enabled_loom_artifact_formats=("elf", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
            sanitizer=sanitizer,
            extra_options=(
                "-DAMDF_FAMILY_RDNA=OFF",
                "-DAMDF_FAMILY_CDNA=OFF",
                "-DAMDF_FAMILY_XDNA=ON",
                "-DLOOM_BUILD=ON",
            ),
        ),
        *cmake_explicit_build_steps(
            command_name,
            f"Build IREE CMake XDNA{sanitizer_name}",
            ci_config.XDNA_CMAKE_BUILD_TARGETS,
            tests_enabled=tests_enabled,
        ),
    ]
    if not tests_enabled:
        return steps

    steps.extend(
        [
            cmake_test_step(
                command_name,
                f"Test IREE CMake XDNA package tests{sanitizer_name}",
                regex=package_regex,
                label_exclude_regex=combine_ctest_regex(
                    ci_config.CTEST_MANUAL_LABEL_EXCLUDE_REGEX,
                    ci_config.CTEST_RESOURCE_LABEL_EXCLUDE_REGEX,
                ),
                parallelism=1,
            ),
            cmake_test_step(
                command_name,
                f"Test IREE CMake XDNA resource tests{sanitizer_name}",
                label_regex=ci_config.XDNA_CTEST_RESOURCE_LABEL,
                available_resources=ci_config.XDNA_RESOURCES,
                label_exclude_regex=ci_config.CTEST_MANUAL_LABEL_EXCLUDE_REGEX,
                parallelism=1,
            ),
        ]
    )
    return steps


def cmake_amdgpu_steps(
    command_name: str, sanitizer: str | None, target_selector: str
) -> list[CiStep]:
    sanitizer_name = f" with {sanitizer.upper()}" if sanitizer is not None else ""
    tests_enabled = cmake_tests_enabled(sanitizer)
    if sanitizer == "tsan":
        xfail_regex = ci_config.AMDGPU_TSAN_SANITIZERS_CTEST_EXCLUDE_REGEX
    elif sanitizer is not None:
        xfail_regex = ci_config.AMDGPU_SANITIZERS_CTEST_EXCLUDE_REGEX
    else:
        xfail_regex = ci_config.AMDGPU_CTEST_EXCLUDE_REGEX
    build_targets = ci_config.AMDGPU_CMAKE_BUILD_TARGETS
    steps = [
        cmake_configure_step(
            command_name,
            enabled_drivers=("amd-gpu",),
            amdgpu_target_selector=target_selector,
            enabled_loom_architectures=("amdgpu", "vm"),
            enabled_loom_artifact_formats=("elf", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
            sanitizer=sanitizer,
            extra_options=(
                "-DAMDF_BUILD=ON",
                "-DAMDF_FAMILY_RDNA=ON",
                "-DAMDF_FAMILY_CDNA=ON",
                "-DAMDF_FAMILY_XDNA=OFF",
                "-DLOOM_BUILD=ON",
                "-DLOOM_ARCH_AMDGPU_TARGETS=" + target_selector,
            )
            + cmake_amdgpu_toolchain_options(),
        ),
        *cmake_explicit_build_steps(
            command_name,
            f"Build IREE CMake AMDGPU{sanitizer_name}",
            build_targets,
            tests_enabled=tests_enabled,
        ),
    ]
    if not tests_enabled:
        return steps

    steps.append(
        cmake_test_step(
            command_name,
            f"Test IREE CMake AMDGPU package tests{sanitizer_name}",
            regex=ci_config.AMDGPU_CMAKE_PACKAGE_REGEX,
            exclude_regex=xfail_regex,
            available_resources=ci_config.AMDGPU_RESOURCES,
            env=sanitizer_env(sanitizer)
            + amd_cmake_test_env()
            + amd_gpu_cts_test_env(target_selector),
            parallelism=1,
        )
    )
    resource_exclude_regex = combine_ctest_regex(
        ci_config.AMDGPU_CMAKE_PACKAGE_REGEX,
        xfail_regex,
    )
    resource_label_exclude_regex = ci_config.CTEST_MANUAL_LABEL_EXCLUDE_REGEX
    if sanitizer == "tsan":
        resource_label_exclude_regex = combine_ctest_regex(
            resource_label_exclude_regex, ci_config.HOST_TSAN_INCOMPATIBLE_TEST_LABEL
        )
    steps.append(
        cmake_test_step(
            command_name,
            f"Test IREE CMake AMDGPU resource tests{sanitizer_name}",
            label_regex=ci_config.AMDGPU_CTEST_RESOURCE_LABEL_REGEX,
            label_exclude_regex=resource_label_exclude_regex,
            exclude_regex=resource_exclude_regex,
            available_resources=ci_config.AMDGPU_RESOURCES,
            env=sanitizer_env(sanitizer)
            + amd_cmake_test_env()
            + amd_gpu_cts_test_env(target_selector),
            parallelism=1,
        )
    )
    return steps


def cmake_loom_amdgpu_steps(command_name: str) -> list[CiStep]:
    return [
        cmake_configure_step(
            command_name,
            enabled_loom_architectures=("amdgpu", "vm"),
            enabled_loom_artifact_formats=("elf", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
        ),
        cmake_test_step(
            command_name,
            "Test Loom CMake AMDGPU compile coverage",
            regex=combine_ctest_regex(
                *ci_config.LOOM_AMDGPU_CMAKE_COMPILE_CTEST_REGEXES
            ),
            label_exclude_regex=ci_config.CTEST_RESOURCE_LABEL_EXCLUDE_REGEX,
        ),
    ]


def cmake_vulkan_steps(command_name: str, sanitizer: str | None) -> list[CiStep]:
    sanitizer_name = f" with {sanitizer.upper()}" if sanitizer is not None else ""
    tests_enabled = cmake_tests_enabled(sanitizer)
    build_targets = ci_config.VULKAN_CMAKE_DRIVER_TARGETS
    steps = [
        cmake_configure_step(
            command_name,
            enabled_drivers=("vulkan",),
            enabled_loom_architectures=("spirv", "vm"),
            enabled_loom_artifact_formats=("spirv", "vm"),
            enabled_loom_execution_substrates=("iree_hal", "iree_vm"),
            sanitizer=sanitizer,
            extra_options=("-DIREE_ENABLE_VULKAN=ON",),
        ),
        *cmake_explicit_build_steps(
            command_name,
            f"Build IREE CMake Vulkan{sanitizer_name}",
            build_targets,
            tests_enabled=tests_enabled,
        ),
    ]
    if tests_enabled:
        steps.append(
            cmake_test_step(
                command_name,
                f"Test IREE CMake Vulkan package tests{sanitizer_name}",
                regex=ci_config.VULKAN_CTEST_REGEX,
                available_resources=ci_config.VULKAN_RESOURCES,
                env=sanitizer_env(sanitizer) + vulkan_device_test_env(),
            )
        )
        steps.append(
            cmake_test_step(
                command_name,
                f"Test IREE CMake Vulkan resource tests{sanitizer_name}",
                label_regex=ci_config.VULKAN_CTEST_RESOURCE_LABEL_REGEX,
                label_exclude_regex=ci_config.CTEST_MANUAL_LABEL_EXCLUDE_REGEX,
                exclude_regex=ci_config.VULKAN_CTEST_REGEX,
                available_resources=ci_config.VULKAN_RESOURCES,
                env=sanitizer_env(sanitizer) + vulkan_device_test_env(),
            )
        )
    return steps


def cmake_target_steps(
    command_name: str,
    target_group: str,
    sanitizer: str | None,
    amdgpu_target_selector: str = ci_config.DEFAULT_AMDGPU_TARGET_SELECTOR,
) -> list[CiStep]:
    if target_group == "cpu":
        return cmake_cpu_steps(command_name, sanitizer)
    if target_group == "shared-tools":
        return cmake_shared_tool_steps(command_name)
    if target_group == "repository-build":
        if sanitizer is not None:
            raise ValueError("CMake repository builds do not support sanitizers")
        return cmake_repository_build_steps(command_name)
    if target_group == "hrx-repository-build":
        if sanitizer is not None:
            raise ValueError("CMake repository builds do not support sanitizers")
        return cmake_repository_build_steps(command_name, build_libhrx=True)
    if target_group == "amdgpu":
        return cmake_amdgpu_steps(command_name, sanitizer, amdgpu_target_selector)
    if target_group == "xdna":
        return cmake_xdna_steps(command_name, sanitizer)
    if target_group == "loom-amdgpu":
        if sanitizer is not None:
            raise ValueError("Loom AMDGPU CMake CI does not support sanitizers")
        return cmake_loom_amdgpu_steps(command_name)
    if target_group == "vulkan":
        return cmake_vulkan_steps(command_name, sanitizer)
    raise ValueError(f"unknown CMake CI target: {target_group}")


def cmake_sanitizer_steps(
    prefix: str,
    target_group: str,
    amdgpu_target_selector: str = ci_config.DEFAULT_AMDGPU_TARGET_SELECTOR,
) -> list[CiStep]:
    steps = []
    for config in ci_config.SANITIZER_TEST_CONFIGS:
        command_name = f"{prefix}-{config}"
        steps.extend(
            cmake_target_steps(
                command_name, target_group, config, amdgpu_target_selector
            )
        )
    return steps


def cmake_sanitizer_smoke_steps() -> list[CiStep]:
    steps = []
    test_regex = combine_ctest_regex(*ci_config.CMAKE_SANITIZER_SMOKE_CTEST_REGEXES)
    for config in ci_config.SANITIZER_TEST_CONFIGS:
        command_name = f"{CMAKE_SANITIZER_SMOKE_COMMAND}-{config}"
        steps.extend(
            [
                cmake_configure_step(
                    command_name,
                    sanitizer=config,
                    build_tests=True,
                ),
                cmake_test_step(
                    command_name,
                    f"Test IREE CMake sanitizer smoke with {config.upper()}",
                    regex=test_regex,
                    env=sanitizer_env(config),
                    parallelism=2,
                ),
            ]
        )
    return steps


def _steps_from_args(args: argparse.Namespace) -> list[CiStep]:
    bazel_target_group = BAZEL_COMMANDS.get(args.command, (None, None))[0]
    cmake_target_group = CMAKE_COMMANDS.get(args.command, (None, None))[0]
    if args.build_target and bazel_target_group != "amdgpu":
        raise ValueError("--build-target requires a Linux AMDGPU Bazel profile")
    if args.compilation_mode is not None and bazel_target_group != "repository-build":
        raise ValueError(
            "--compilation-mode is only supported for Bazel repository-build commands"
        )
    amdgpu_target_bazel_groups = (
        "amdgpu",
        "amdgpu-native",
        "repository-build",
        "repository-integration",
    )
    accepts_amdgpu_target = (
        bazel_target_group in amdgpu_target_bazel_groups
        or cmake_target_group == "amdgpu"
    )
    if args.amdgpu_target is not None and not accepts_amdgpu_target:
        raise ValueError(
            "--amdgpu-target is only supported for AMDGPU and repository CI commands"
        )
    if args.loom_importer is not None and bazel_target_group != "amdgpu":
        raise ValueError(
            "--loom-importer is only supported for AMDGPU Bazel CI commands"
        )
    amdgpu_target_selector = (
        args.amdgpu_target or ci_config.DEFAULT_AMDGPU_TARGET_SELECTOR
    )
    enabled_loom_importers = (
        tuple(args.loom_importer) if args.loom_importer is not None else None
    )

    if args.command == CMAKE_SANITIZER_SMOKE_COMMAND:
        if args.target:
            raise ValueError("--target is only supported for Bazel CI commands")
        return cmake_sanitizer_smoke_steps()

    if args.command in CMAKE_COMMANDS:
        if args.target:
            raise ValueError("--target is only supported for Bazel CI commands")
        target_group, sanitizer = CMAKE_COMMANDS[args.command]
        if sanitizer == "all":
            prefix = args.command.removesuffix("-sanitizers")
            return cmake_sanitizer_steps(prefix, target_group, amdgpu_target_selector)
        return cmake_target_steps(
            args.command, target_group, sanitizer, amdgpu_target_selector
        )

    bazel_target, sanitizer = BAZEL_COMMANDS[args.command]
    if bazel_target == "amd-client":
        return amd_client_steps(
            tuple(args.target or ()),
            sanitizer,
        )
    if bazel_target == "amdgpu-native":
        if sys.platform != "win32":
            raise ValueError("Native kernel-queue CI requires Windows")
        if args.amdgpu_target is None:
            raise ValueError("Windows GPU CI requires an explicit --amdgpu-target")
        return amdgpu_windows_steps(
            tuple(args.target or ()), amdgpu_target_selector, sanitizer
        )
    if bazel_target == "xdna":
        return xdna_steps(
            tuple(args.target) if args.target else ci_config.XDNA_BAZEL_TARGETS,
            sanitizer,
        )
    if bazel_target == "loom-amdgpu":
        if args.target:
            raise ValueError("--target is not supported by Loom AMDGPU CI")
        if sanitizer is not None:
            raise ValueError("Loom AMDGPU Bazel CI does not support sanitizers")
        return loom_amdgpu_bazel_steps()
    if bazel_target == "repository-build":
        if args.target:
            raise ValueError(
                "--target is not supported by the repository-wide build command"
            )
        return repository_build_steps(args.amdgpu_target, args.compilation_mode)
    if bazel_target == "repository-integration":
        if args.target:
            raise ValueError(
                "--target is not supported by the repository-wide integration command"
            )
        return repository_integration_steps(args.amdgpu_target)
    if bazel_target in ("repository-shared-tools", "cpu-shared-tools"):
        if args.target:
            raise ValueError("--target is not supported by shared-tool CI commands")
        if bazel_target == "repository-shared-tools":
            return [
                repository_configure_step(),
                shared_tool_bazel_step(
                    bazel_options=ci_config.REPOSITORY_BAZEL_OPTIONS
                ),
            ]
        return [
            bazel_configure_step(enabled_loom_importers=("cxx",)),
            shared_tool_bazel_step(config=sanitizer),
        ]
    if bazel_target == "amdgpu":
        targets = command_targets(args.build_target or args.target)
        if not (args.build_target or args.target):
            targets += ci_config.AMDF_BAZEL_TARGETS
        return amdgpu_steps(
            targets,
            amdgpu_target_selector,
            enabled_loom_importers=enabled_loom_importers,
            config=sanitizer,
            build_only=bool(args.build_target),
        )
    targets = command_targets(args.target)
    if bazel_target == "cpu":
        if sanitizer == "all":
            return cpu_sanitizer_steps(targets)
        if sanitizer is not None:
            return [bazel_configure_step(), *cpu_config_steps(targets, sanitizer)]
        return cpu_steps(targets)
    if bazel_target == "vulkan":
        return vulkan_steps(targets)
    raise ValueError(f"unknown Bazel CI target: {bazel_target}")


def add_bazel_profiles(steps: list[CiStep], profile_dir: Path) -> list[CiStep]:
    profiled_steps = []
    profile_owners = {}
    for step in steps:
        if step.argv[1:4] not in (
            ("dev.py", "bazel", "build"),
            ("dev.py", "bazel", "run"),
            ("dev.py", "bazel", "test"),
        ):
            profiled_steps.append(step)
            continue

        if any(
            arg == "--profile" or arg.startswith("--profile=") for arg in step.argv[4:]
        ):
            raise ValueError(f"{step.name} already configures a Bazel profile")
        profile_stem = "-".join(
            token.lower() for token in re.findall(r"[A-Za-z0-9]+", step.name)
        )
        if not profile_stem:
            raise ValueError(f"cannot derive a Bazel profile name from {step.name!r}")
        profile_path = profile_dir / f"{profile_stem}.profile.gz"
        if previous_owner := profile_owners.get(profile_path):
            raise ValueError(
                f"Bazel profile path collision between {previous_owner!r} and "
                f"{step.name!r}: {profile_path}"
            )
        profile_owners[profile_path] = step.name
        profiled_steps.append(
            replace(
                step,
                argv=step.argv[:4] + (f"--profile={profile_path}",) + step.argv[4:],
                bazel_profile=profile_path,
            )
        )
    return profiled_steps


def add_bazel_test_results(steps: list[CiStep], output_dir: Path) -> list[CiStep]:
    captured_steps = []
    event_owners = {}
    for step in steps:
        if step.argv[1:4] != ("dev.py", "bazel", "test"):
            captured_steps.append(step)
            continue

        if any(
            arg == "--build_event_json_file"
            or arg.startswith("--build_event_json_file=")
            for arg in step.argv[4:]
        ):
            raise ValueError(f"{step.name} already configures a Bazel build event file")
        event_stem = "-".join(
            token.lower() for token in re.findall(r"[A-Za-z0-9]+", step.name)
        )
        if not event_stem:
            raise ValueError(
                f"cannot derive a Bazel build event name from {step.name!r}"
            )
        event_path = output_dir / ".events" / f"{event_stem}.json"
        if previous_owner := event_owners.get(event_path):
            raise ValueError(
                f"Bazel build event path collision between {previous_owner!r} and "
                f"{step.name!r}: {event_path}"
            )
        event_owners[event_path] = step.name
        captured_steps.append(
            replace(
                step,
                argv=step.argv[:4]
                + (f"--build_event_json_file={event_path}",)
                + step.argv[4:],
                test_results=bazel_test_results.BazelTestResultsCapture(
                    build_event_path=event_path,
                    output_dir=output_dir / event_stem,
                ),
            )
        )
    if not event_owners:
        raise ValueError("Bazel test result capture requires a Bazel test phase")
    return captured_steps


def bazel_profile_dir(args: argparse.Namespace) -> Path | None:
    if args.bazel_profile_dir is None:
        return None
    return args.bazel_profile_dir.expanduser().resolve()


def bazel_test_results_dir(args: argparse.Namespace) -> Path | None:
    directory = args.bazel_test_results_dir or args.bazel_failure_results_dir
    if directory is None:
        return None
    return directory.expanduser().resolve()


def steps_from_args(args: argparse.Namespace) -> list[CiStep]:
    profile_dir = bazel_profile_dir(args)
    test_results_dir = bazel_test_results_dir(args)
    if profile_dir is not None and args.command not in BAZEL_COMMANDS:
        raise ValueError("--bazel-profile-dir is only supported for Bazel CI commands")
    if test_results_dir is not None and args.command not in BAZEL_COMMANDS:
        raise ValueError(
            "Bazel test result capture is only supported for Bazel CI commands"
        )
    steps = _steps_from_args(args)
    if args.keep_going:
        # Continue independent actions inside each phase as well as subsequent
        # phases. This lets actions finish normal output-stream cleanup before
        # the next phase reuses Bazel's action log directory.
        for index, step in enumerate(steps):
            if step.argv[1:4] in (
                ("dev.py", "bazel", "build"),
                ("dev.py", "bazel", "test"),
                ("dev.py", "bazel", "run"),
            ):
                steps[index] = replace(
                    step, argv=step.argv[:4] + ("--keep_going",) + step.argv[4:]
                )
            elif step.argv[1:3] == ("dev.py", "--cmake-build-dir") and step.argv[
                4:6
            ] == ("cmake", "build"):
                # CI CMake configurations use Ninja. Pass native build options
                # after CMake's argument separator.
                steps[index] = replace(step, argv=step.argv + ("--", "-k", "0"))
    else:
        for index, step in enumerate(steps):
            if step.argv[1:4] == ("dev.py", "bazel", "test"):
                # Bazel continues after test failures independently of its
                # build keep-going policy. End the phase so its owner can
                # preserve diagnostics before starting more work.
                steps[index] = replace(
                    step,
                    argv=step.argv[:4] + ("--notest_keep_going",) + step.argv[4:],
                )
    if profile_dir is not None:
        steps = add_bazel_profiles(steps, profile_dir)
    if test_results_dir is not None:
        steps = add_bazel_test_results(steps, test_results_dir)
    return steps


def github_actions_enabled() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def print_group_start(name: str) -> None:
    if github_actions_enabled():
        print(f"::group::{name}")


def print_group_end() -> None:
    if github_actions_enabled():
        print("::endgroup::")


def audit_requirements(
    audit: RequirementAudit, environment: dict[str, str] | None
) -> int:
    completed = subprocess.run(
        audit.argv,
        cwd=REPO_ROOT,
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
    )
    if completed.returncode:
        return completed.returncode
    try:
        audit.validate(completed.stdout)
    except (ValueError, KeyError, TypeError) as error:
        print(f"Invalid test run requirements: {error}", file=sys.stderr)
        return 1
    return 0


def publish_bazel_profile(step: CiStep) -> None:
    """Publishes the cost summary for a completed profiled Bazel phase."""
    if step.bazel_profile is None:
        return
    summary = bazel_profile_summary.summarize(step.bazel_profile)
    output_path = bazel_profile_summary.summary_path(step.bazel_profile)
    bazel_profile_summary.write(summary, output_path)
    print(bazel_profile_summary.render_console(summary, step.name), flush=True)
    github_summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if github_summary_path:
        with Path(github_summary_path).open("a", encoding="utf-8") as stream:
            stream.write(bazel_profile_summary.render_markdown(summary, step.name))
            stream.write("\n")


def stage_test_results(capture: bazel_test_results.BazelTestResultsCapture) -> bool:
    started = time.monotonic()
    try:
        staged = bazel_test_results.stage(capture.build_event_path, capture.output_dir)
    except (bazel_test_results.BazelTestResultsError, OSError) as error:
        print(f"[fail] Stage Bazel test results: {error}", file=sys.stderr)
        return False
    print(
        f"[artifact] Staged {staged.output_count} current Bazel test "
        f"outputs in {time.monotonic() - started:.1f}s "
        f"(BEP observation of {staged.observation_byte_length} bytes "
        f"in {staged.observation_seconds * 1000:.1f} ms)",
        flush=True,
    )
    return True


def run_step(
    step: CiStep, verbose: bool, *, defer_successful_results: bool = False
) -> StepResult:
    print(f"[run] {step.name}", flush=True)
    if verbose or github_actions_enabled():
        print("  " + step.command_line(), flush=True)
    start_time = time.monotonic()
    if step.env:
        environment = os.environ.copy()
        for key, value in step.env:
            if value is None:
                environment.pop(key, None)
            elif key == "TSAN_OPTIONS" and environment.get(key):
                environment[key] = value + " " + environment[key]
            else:
                environment[key] = value
    else:
        environment = None
    if step.requirement_audit is not None:
        print("[check] Declared test run requirements", flush=True)
        if verbose or github_actions_enabled():
            print("  " + shlex.join(step.requirement_audit.argv), flush=True)
        audit_result = audit_requirements(step.requirement_audit, environment)
        if audit_result:
            print(f"[fail] {step.name}: run-requirement audit", flush=True)
            return StepResult(step, audit_result)
    artifact_dir = os.environ.get(windows_diagnostics.ARTIFACT_DIR_ENV)
    if artifact_dir:
        build_dir = None
        if "--cmake-build-dir" in step.argv:
            build_dir = REPO_ROOT / step.argv[step.argv.index("--cmake-build-dir") + 1]
        returncode = windows_diagnostics.run(
            step.argv,
            cwd=REPO_ROOT,
            env=environment,
            artifact_dir=Path(artifact_dir),
            label=step.name,
            build_dir=build_dir,
        )
    else:
        returncode = subprocess.run(
            step.argv, cwd=REPO_ROOT, env=environment
        ).returncode
    if step.bazel_profile is not None:
        try:
            publish_bazel_profile(step)
        except (bazel_profile_summary.BazelProfileSummaryError, OSError) as error:
            print(f"[fail] Summarize Bazel profile: {error}", file=sys.stderr)
            if returncode == 0:
                returncode = 1
    if step.test_results is not None and (returncode or not defer_successful_results):
        if not stage_test_results(step.test_results):
            returncode = returncode or 1
    elapsed_seconds = time.monotonic() - start_time
    result = StepResult(step, returncode)
    if result.ok:
        print(f"[ok] {step.name} ({elapsed_seconds:.1f}s)", flush=True)
    else:
        print(
            f"[fail] {step.name} ({elapsed_seconds:.1f}s, exit {returncode})",
            flush=True,
        )
        print("  " + step.command_line(), flush=True)
    return result


def run_steps(
    steps: list[CiStep],
    *,
    dry_run: bool,
    keep_going: bool,
    verbose: bool,
    failure_results_only: bool = False,
) -> int:
    if dry_run:
        for step in steps:
            print(step.command_line())
        return 0

    print("== IREE CI ==", flush=True)
    failures = []
    # Another test phase can overwrite the same test.log and test.xml.
    # Only the last test phase can leave its results in place until a failure.
    last_test = (
        next((step for step in reversed(steps) if step.test_results is not None), None)
        if failure_results_only
        else None
    )
    pending_results = None
    for step in steps:
        print_group_start(step.name)
        try:
            defer_results = step is last_test and not failures
            result = run_step(
                step, verbose=verbose, defer_successful_results=defer_results
            )
            if result.ok and defer_results:
                pending_results = step.test_results
            elif not result.ok and pending_results is not None:
                stage_test_results(pending_results)
                pending_results = None
        finally:
            print_group_end()
        if not result.ok:
            if not keep_going:
                return result.returncode
            failures.append(result)

    if failures:
        print("", flush=True)
        print("Failed phases:", flush=True)
        for failure in failures:
            print(f"  {failure.step.name}: {failure.returncode}", flush=True)
        return failures[-1].returncode
    return 0


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run source-tree IREE CI command groups locally.",
    )
    parser.add_argument(
        "command",
        choices=(
            *BAZEL_COMMANDS,
            *CMAKE_COMMANDS,
            CMAKE_SANITIZER_SMOKE_COMMAND,
        ),
        help="CI command group to run.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the underlying dev.py commands without executing them.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help=(
            "Run every phase, let build tools finish independent actions after failures, "
            "and report failures at the end."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print each underlying command before running it.",
    )
    parser.add_argument(
        "--compilation-mode",
        choices=("fastbuild", "dbg", "opt"),
        help=(
            "Bazel compilation mode for the repository-wide build command. "
            "Defaults to the configured Bazel mode."
        ),
    )
    parser.add_argument(
        "--amdgpu-target",
        help=(
            "Exact AMDGPU target or family selector for AMDGPU and "
            "repository-integration CI commands. "
            f"Defaults to {ci_config.DEFAULT_AMDGPU_TARGET_SELECTOR}."
        ),
    )
    parser.add_argument(
        "--loom-importer",
        action="append",
        choices=REPOSITORY_BUILD_LOOM_IMPORTERS,
        help=(
            "Loom importer to enable for AMDGPU Bazel CI commands. May be "
            "specified more than once."
        ),
    )
    parser.add_argument(
        "--bazel-profile-dir",
        type=Path,
        help=(
            "Write one compressed Bazel execution profile per build/test/run phase "
            "to this directory. Only supported for Bazel CI commands."
        ),
    )
    results = parser.add_mutually_exclusive_group()
    results.add_argument(
        "--bazel-test-results-dir",
        type=Path,
        help=(
            "Stage test.log and test.xml outputs named by the current Bazel "
            "invocation into this fresh directory. Only supported for Bazel "
            "CI commands."
        ),
    )
    results.add_argument(
        "--bazel-failure-results-dir",
        type=Path,
        help=(
            "Preserve Bazel test results for failed CI runs. Earlier test "
            "phases are staged before a later test can overwrite them."
        ),
    )
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument(
        "--target",
        action="append",
        help=(
            "Bazel target pattern to build/test. Defaults to the IREE target "
            "directories present in the checkout."
        ),
    )
    targets.add_argument(
        "--build-target",
        action="append",
        help="Build only these targets with the selected Linux AMDGPU Bazel profile.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    steps = steps_from_args(args)
    profile_dir = bazel_profile_dir(args)
    test_results_dir = bazel_test_results_dir(args)
    if profile_dir is not None and not args.dry_run:
        profile_dir.mkdir(parents=True, exist_ok=True)
    if test_results_dir is not None and not args.dry_run:
        bazel_test_results.prepare_output_directory(test_results_dir)
    return run_steps(
        steps,
        dry_run=args.dry_run,
        keep_going=args.keep_going,
        verbose=args.verbose,
        failure_results_only=args.bazel_failure_results_dir is not None,
    )


if __name__ == "__main__":
    sys.exit(main())
