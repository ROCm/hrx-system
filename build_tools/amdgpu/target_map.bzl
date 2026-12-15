# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Ordered AMDGPU target selections shared by the build systems."""

load(":target_data.bzl", "DEFAULT_SELECTORS", "EXACT_PROCESSORS", "FAMILY_SELECTORS", "PHYSICAL_TARGETS")

IREE_AMDGPU_DEFAULT_TARGET_SELECTORS = DEFAULT_SELECTORS
IREE_AMDGPU_TARGET_FAMILY_NAMES = FAMILY_SELECTORS
IREE_AMDGPU_EXACT_TARGET_CODE_OBJECTS = {
    name: code_object
    for name, code_object, _, _ in EXACT_PROCESSORS
}
IREE_AMDGPU_EXACT_TARGETS = list(IREE_AMDGPU_EXACT_TARGET_CODE_OBJECTS)
IREE_AMDGPU_CODE_OBJECT_TARGETS = list({name: True for name in IREE_AMDGPU_EXACT_TARGET_CODE_OBJECTS.values()})

def _families():
    families = {name: [] for name in FAMILY_SELECTORS}
    families["all"] = IREE_AMDGPU_EXACT_TARGETS
    for name, _, selectors, _ in EXACT_PROCESSORS:
        for selector in selectors:
            families[selector].append(name)
    return families

def _device_binaries():
    variants = {}
    for processor, _, target in PHYSICAL_TARGETS:
        if processor != target:
            variants.setdefault(processor, []).append(target)
    binaries = {}
    for processor, code_object in IREE_AMDGPU_EXACT_TARGET_CODE_OBJECTS.items():
        # Revision-specific images must precede the generic fallback.
        for variant in variants.get(processor, []):
            binaries[variant] = True
        binaries[code_object] = True
    return variants, list(binaries)

IREE_AMDGPU_TARGET_FAMILIES = _families()

IREE_AMDGPU_EXACT_TARGET_DEVICE_BINARY_VARIANTS, IREE_AMDGPU_DEVICE_BINARY_TARGETS = _device_binaries()
