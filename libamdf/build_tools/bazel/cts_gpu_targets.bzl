# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Physical compiler products and wave-mode selection for GPU CTS fixtures."""

load(
    "//loom/build_tools/amdgpu:target_config.bzl",
    "LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITY_BY_TARGET",
    "LOOM_AMDGPU_DUAL_WAVE_KERNEL_PROFILES",
    "LOOM_AMDGPU_KERNEL_DESCRIPTOR_PROFILE_BY_TARGET",
    "LOOM_AMDGPU_SUPPORTED_CODE_OBJECT_PROCESSORS",
    "LOOM_AMDGPU_SUPPORTED_TARGETS",
)

AMDF_CTS_GPU_KERNEL_TARGETS = sorted([
    target
    for target in LOOM_AMDGPU_SUPPORTED_TARGETS
    if target not in LOOM_AMDGPU_SUPPORTED_CODE_OBJECT_PROCESSORS
])

# Match the kernel descriptor layouts represented by Pm4CommandProfile.
AMDF_CTS_GPU_PM4_TARGETS = [
    target
    for target in AMDF_CTS_GPU_KERNEL_TARGETS
    if LOOM_AMDGPU_KERNEL_DESCRIPTOR_PROFILE_BY_TARGET[target] in ["gfx11", "gfx12", "gfx125"]
]

AMDF_CTS_GPU_DUAL_WAVE_TARGETS = [
    target
    for target in AMDF_CTS_GPU_PM4_TARGETS
    if LOOM_AMDGPU_KERNEL_DESCRIPTOR_PROFILE_BY_TARGET[target] in LOOM_AMDGPU_DUAL_WAVE_KERNEL_PROFILES
]

# Include the alternate wave64 cases once across selected capabilities.
AMDF_CTS_GPU_DUAL_WAVE_CONFIGS = sorted({
    "//loom/config/arch/amdgpu:" + LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITY_BY_TARGET[target]: True
    for target in AMDF_CTS_GPU_DUAL_WAVE_TARGETS
})
