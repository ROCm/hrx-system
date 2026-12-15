# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Ordered AMDGPU compiler selections shared by Bazel and CMake."""

load(":target_data.bzl", "DESCRIPTOR_SETS", "GENERIC_PROCESSORS", "PROCESSOR_CAPABILITY_OVERRIDES", "TARGET_CAPABILITIES")

LOOM_AMDGPU_TARGET_SOURCE_LOOM_DEFAULTS = "loom_defaults"
LOOM_AMDGPU_TARGET_SOURCE_IREE_HAL = "iree_hal"
LOOM_AMDGPU_TARGET_SOURCE_SELECTORS = [LOOM_AMDGPU_TARGET_SOURCE_LOOM_DEFAULTS, LOOM_AMDGPU_TARGET_SOURCE_IREE_HAL]
LOOM_AMDGPU_DEFAULT_TARGET_SELECTORS = [LOOM_AMDGPU_TARGET_SOURCE_LOOM_DEFAULTS]

LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITY_BY_TARGET = TARGET_CAPABILITIES
LOOM_AMDGPU_SUPPORTED_TARGETS = list(TARGET_CAPABILITIES)
LOOM_AMDGPU_SUPPORTED_CODE_OBJECT_PROCESSORS = GENERIC_PROCESSORS

LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITY_BY_KEY = {
    key: capability
    for key, capability, _, _, _ in DESCRIPTOR_SETS
}
LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITIES = list(LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITY_BY_KEY.values())
LOOM_AMDGPU_DESCRIPTOR_SET_GENERATOR_TARGETS = {
    capability: generator
    for _, capability, generator, _, _ in DESCRIPTOR_SETS
}
LOOM_AMDGPU_TARGET_CAPABILITIES_BY_REPRESENTATION_CAPABILITY = {
    capability: [capability] + others
    for _, capability, _, _, others in DESCRIPTOR_SETS
}
LOOM_AMDGPU_DESCRIPTOR_SET_DEFINES = {
    capability: "LOOM_AMDGPU_" + capability.upper()
    for capability in LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITIES
}
LOOM_AMDGPU_LOW_DESCRIPTOR_HEADERS = {
    capability: "loom/target/arch/amdgpu/descriptors/{}_descriptors.h".format(generator)
    for capability, generator in LOOM_AMDGPU_DESCRIPTOR_SET_GENERATOR_TARGETS.items()
}
LOOM_AMDGPU_LOW_DESCRIPTOR_PROVIDER_SYMBOLS = {
    capability: "loom_amdgpu_" + capability[len("descriptor_set_"):] + "_descriptor_set"
    for capability in LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITIES
}

def _storage_capabilities():
    groups = {}
    for _, capability, _, storage, _ in DESCRIPTOR_SETS:
        groups.setdefault(storage, []).append(capability)
    return {name: groups[name] for name in sorted(groups)}

LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITIES_BY_STORAGE_GENERATOR_TARGET = _storage_capabilities()

def _processor_selections():
    # Keep each processor in its primary descriptor set when enumerating
    # processors. Selecting a qualified target also enables its own contract.
    primary = dict(TARGET_CAPABILITIES)
    primary.update(PROCESSOR_CAPABILITY_OVERRIDES)
    grouped = {cap: [] for cap in LOOM_AMDGPU_DESCRIPTOR_SET_CAPABILITIES}
    for name in sorted(primary):
        grouped[primary[name]].append(name)
    processors = [name for group in grouped.values() for name in group]
    exact = [name for name in processors if name not in GENERIC_PROCESSORS]
    exact_by_set = {cap: [] for cap in grouped}
    generic_by_set = {cap: [] for cap in grouped}
    for name in exact:
        exact_by_set[primary[name]].append(name)
    for name in GENERIC_PROCESSORS:
        generic_by_set[primary[name]].append(name)
    for name, capability in TARGET_CAPABILITIES.items():
        if name in PROCESSOR_CAPABILITY_OVERRIDES and name not in GENERIC_PROCESSORS:
            exact_by_set[capability].append(name)
    return processors, exact, exact_by_set, generic_by_set

(
    LOOM_AMDGPU_SUPPORTED_DESCRIPTOR_BACKED_PROCESSORS,
    LOOM_AMDGPU_SUPPORTED_EXACT_PROCESSORS,
    LOOM_AMDGPU_DESCRIPTOR_SET_EXACT_PROCESSORS,
    LOOM_AMDGPU_DESCRIPTOR_SET_GENERIC_PROCESSORS,
) = _processor_selections()
