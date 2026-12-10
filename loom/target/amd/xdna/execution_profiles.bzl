# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Public execution profiles owned by the Loom XDNA target provider."""

load("//build_tools/bazel:test_resources.bzl", "GPU_DEVICE_RESOURCE_GROUP")
load("//libamdf/requirements:defs.bzl", "LIBAMDF", "LIBAMDF_XDNA", "XDNA_RESOURCE")
load("//loom/build_tools/bazel:defs.bzl", "loom_execution_profile")
load(
    "//loom/requirements:defs.bzl",
    "ARCH_AIE2P",
    "ARCH_VM",
    "ARCH_XDNA",
    "ARTIFACT_AIE2P_ELF",
    "ARTIFACT_VM_BINARY",
    "ARTIFACT_XDNA_ELF",
    "EXECUTE_IREE_HAL",
    "EXECUTE_IREE_VM",
)
load("//runtime/requirements:defs.bzl", "HAL_AMD_XDNA")

def xdna_hardware_profile(name, columns = None, portable = False):
    """Selects a live XDNA partition and the compilers required by the source."""
    device = "xdna" if columns == None else "xdna://0?columns=%s" % columns
    return loom_execution_profile(
        name = name,
        build_requirements = [
            LIBAMDF,
            LIBAMDF_XDNA,
            ARCH_XDNA if portable else ARCH_AIE2P,
            ARCH_VM,
            ARTIFACT_XDNA_ELF if portable else ARTIFACT_AIE2P_ELF,
            ARTIFACT_VM_BINARY,
            EXECUTE_IREE_HAL,
            EXECUTE_IREE_VM,
            HAL_AMD_XDNA,
        ],
        executor = "hardware",
        resource_group = GPU_DEVICE_RESOURCE_GROUP,
        run_requirements = [XDNA_RESOURCE],
        runner_args = ["--device=" + device],
        target_class = "npu",
        target_family = "xdna",
    )

# Source with generation-specific requirements needs the matching compiler.
XDNA_HARDWARE_PROFILE = xdna_hardware_profile("xdna_hardware")

# The live HAL target selects the compiler for architecture-neutral source.
XDNA_PORTABLE_HARDWARE_PROFILE = xdna_hardware_profile("xdna_hardware", portable = True)
