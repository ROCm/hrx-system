# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Projects AMDGPU build declarations into the current CMake configuration."""

import sys
from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_ROOT = _PACKAGE.parents[1]
sys.path.insert(0, str(_ROOT))

from build_tools.bazel_to_cmake import bazel_to_cmake_loads


def emit_variable(name, value):
    if isinstance(value, dict):
        for key, item in value.items():
            emit_variable(f"{name}_{key}", item)
    else:
        values = [value] if isinstance(value, str) else value
        print(f'set(_{name} "{";".join(values)}")')


def emit_file(filename, lines):
    print(f'file(CONFIGURE OUTPUT "build_tools/amdgpu/{filename}"')
    print("  CONTENT [=[" + "\n".join(lines) + "]=] @ONLY)")


def configure(module):
    loader = bazel_to_cmake_loads.ModuleLoader(_ROOT, bindings={})
    for name, value in loader.load_file(module).items():
        if name.startswith(("IREE_AMDGPU_", "LOOM_AMDGPU_")):
            emit_variable(name, value)

    if module == _PACKAGE / "target_map.bzl":
        native = loader.load_file(_PACKAGE / "native_tables.bzl")
        for filename, lines in native["iree_amdgpu_native_tables"]().items():
            emit_file(filename, lines)
        print("if(IREE_BUILD_TESTS)")
        emit_file("processor_test_data.h", native["iree_amdgpu_processor_test_data"]())
        print("endif()")

    inputs = loader.inputs | {Path(__file__), Path(bazel_to_cmake_loads.__file__)}
    print("set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS")
    for path in sorted(inputs):
        print(f'  "{path.as_posix()}"')
    print(")")


if __name__ == "__main__":
    configure(Path(sys.argv[1]).resolve())
