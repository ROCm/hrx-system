# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Authoritative checked-in Loom generated-artifact registry."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

from loom.gen import bootstrap as _bootstrap
from loom.gen.cxx import intrinsics as cxx_intrinsics
from loom.gen.editor import textmate
from loom.gen.ops import c_tables
from loom.gen.python import builders_pyi, package_inits
from loom.gen.support.generated_file import (
    GeneratedFileFamily,
    GeneratedFileMaintenanceMode,
    GeneratedFileMaintenanceResult,
    maintain_generated_file_families,
)
from loom.gen.target import capability_presets
from loom.gen.target.arch.x86 import x86_packed_dot_contract

_AMDGPU_TARGET_CONFIG_MODULE_NAME = "loom_build_tools_amdgpu_target_config"
# Source checkouts and declared build trees preserve paths below top-level loom.
_AMDGPU_TARGET_CONFIG_PATH = Path(__file__).resolve().parents[3] / "build_tools/amdgpu/target_config.py"

_PYTHON_GENERATOR_SUPPORT_ROOT = "loom/py/loom/gen/support"
_PYTHON_MODEL_ROOT = "loom/py/loom"


def _load_amdgpu_target_config() -> ModuleType:
    existing_module = sys.modules.get(_AMDGPU_TARGET_CONFIG_MODULE_NAME)
    if existing_module is not None:
        return existing_module
    spec = importlib.util.spec_from_file_location(
        _AMDGPU_TARGET_CONFIG_MODULE_NAME,
        _AMDGPU_TARGET_CONFIG_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {_AMDGPU_TARGET_CONFIG_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def checked_in_artifact_families(*, repository_root: Path | None = None) -> tuple[GeneratedFileFamily, ...]:
    """Returns each family, discovering obsolete files when a root is given."""
    amdgpu_target_config = _load_amdgpu_target_config()
    return (
        GeneratedFileFamily(
            description=capability_presets.DESCRIPTION,
            regenerate_command=capability_presets.REGENERATE_COMMAND,
            file_set=capability_presets.checked_in_file_set(),
            input_roots=(
                "loom/py/loom/build_tools/target_presets.py",
                "loom/py/loom/gen/target/capability_presets.py",
            ),
        ),
        GeneratedFileFamily(
            description=cxx_intrinsics.DESCRIPTION,
            regenerate_command=cxx_intrinsics.REGENERATE_COMMAND,
            file_set=cxx_intrinsics.checked_in_file_set(),
            input_roots=(
                "loom/py/loom/dialect/scalar",
                "loom/py/loom/dsl.py",
                "loom/py/loom/gen/cxx",
                "loom/py/loom/gen/ops/model.py",
                _PYTHON_GENERATOR_SUPPORT_ROOT,
            ),
        ),
        GeneratedFileFamily(
            description=package_inits.DESCRIPTION,
            regenerate_command=package_inits.REGENERATE_COMMAND,
            file_set=package_inits.checked_in_file_set(),
            input_roots=(
                "loom/py/loom/gen/python/package_inits.py",
                _PYTHON_GENERATOR_SUPPORT_ROOT,
            ),
        ),
        GeneratedFileFamily(
            description=builders_pyi.DESCRIPTION,
            regenerate_command=builders_pyi.REGENERATE_COMMAND,
            file_set=builders_pyi.checked_in_file_set(repository_root),
            input_roots=(_PYTHON_MODEL_ROOT,),
        ),
        GeneratedFileFamily(
            description=c_tables.DESCRIPTION,
            regenerate_command=c_tables.REGENERATE_COMMAND,
            file_set=c_tables.checked_in_file_set(),
            input_roots=(_PYTHON_MODEL_ROOT,),
        ),
        GeneratedFileFamily(
            description=amdgpu_target_config.DESCRIPTION,
            regenerate_command=amdgpu_target_config.REGENERATE_COMMAND,
            file_set=amdgpu_target_config.checked_in_file_set(),
            input_roots=(
                "build_tools/amdgpu/target_map.py",
                "build_tools/amdgpu/target_map_data.py",
                "loom/build_tools/amdgpu/target_config.py",
                "loom/py/loom/target/arch/amdgpu",
            ),
        ),
        GeneratedFileFamily(
            description=textmate.DESCRIPTION,
            regenerate_command=textmate.REGENERATE_COMMAND,
            file_set=textmate.checked_in_file_set(repository_root),
            input_roots=(_PYTHON_MODEL_ROOT,),
        ),
        GeneratedFileFamily(
            description=x86_packed_dot_contract.DESCRIPTION,
            regenerate_command=x86_packed_dot_contract.REGENERATE_COMMAND,
            file_set=x86_packed_dot_contract.checked_in_file_set(),
            input_roots=(
                _PYTHON_GENERATOR_SUPPORT_ROOT,
                "loom/py/loom/gen/target/arch/x86/x86_packed_dot_contract.py",
                "loom/py/loom/target/arch/x86",
                "loom/py/loom/target/low_descriptors.py",
            ),
        ),
    )


def maintain_checked_in_artifacts(
    mode: GeneratedFileMaintenanceMode,
    *,
    selected_paths: Sequence[str] | None = None,
) -> GeneratedFileMaintenanceResult:
    """Checks all families or updates families affected by selected paths."""
    repository_root = _bootstrap.find_repo_root()
    families = checked_in_artifact_families(repository_root=repository_root)
    if mode == "update" and selected_paths is not None:
        families = tuple(family for family in families if family.is_affected_by(selected_paths))
    return maintain_generated_file_families(
        repository_root,
        families,
        mode=mode,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Maintain all checked-in Loom generated artifacts.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--in-place", action="store_true")
    args = parser.parse_args(argv)

    result = maintain_checked_in_artifacts("update" if args.in_place else "check")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
