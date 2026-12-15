# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Native table projections shared by Bazel and CMake."""

load(":target_data.bzl", "DECODE_ONLY_PROCESSORS", "EXACT_PROCESSORS", "GENERIC_PROCESSORS", "PHYSICAL_TARGETS")

def _flags(prefix, values):
    return " | ".join([prefix + str(value).upper() for value in values]) if values else prefix + "NONE"

def _identity(name, code_object, native):
    _, version, features, default, widths = native
    return 'IREE_AMDGPU_TARGET_MAPPING("{}", "{}", {}, {}, {}, {})'.format(
        name,
        code_object,
        version,
        _flags("IREE_HAL_AMD_GPU_TARGET_FEATURE_SUPPORT_", features),
        default,
        _flags("IREE_HAL_AMD_GPU_WAVEFRONT_SIZE_FLAG_", widths),
    )

def _elf_machine(name, machine, features):
    return 'IREE_AMDGPU_ELF_MACHINE_TARGET({}u, "{}", {}, {})'.format(
        machine,
        name,
        "true" if "sramecc" in features else "false",
        "true" if "xnack" in features else "false",
    )

def iree_amdgpu_native_tables():
    """Projects the native code-object and device identities.

    Returns:
      A dictionary mapping each include filename to its C source lines.
    """
    machines = []
    identities = ["#if defined(IREE_AMDGPU_TARGET_MAPPING)"]
    targets = [(name, code_object, native) for name, code_object, _, native in EXACT_PROCESSORS]
    targets += [(name, name, native) for name, native in GENERIC_PROCESSORS]
    for name, code_object, native in targets:
        machine, _, features, _, _ = native
        machines.append(_elf_machine(name, machine, features))
        identities.append(_identity(name, code_object, native))
    for name, machine, features in DECODE_ONLY_PROCESSORS:
        machines.append(_elf_machine(name, machine, features))

    identities.extend(["#endif", "", "#if defined(IREE_AMDGPU_PHYSICAL_TARGET)"])
    for processor, revision, target in PHYSICAL_TARGETS:
        identities.append('IREE_AMDGPU_PHYSICAL_TARGET("{}", {}, "{}")'.format(processor, revision, target))
    identities.extend(["#endif", ""])

    return {
        "elf_machine_map.inl": sorted(machines) + [""],
        "identity_catalog.inl": identities,
    }

_PROCESSOR_TEST_DATA = """\
#ifndef IREE_BUILD_TOOLS_AMDGPU_PROCESSOR_TEST_DATA_H_
#define IREE_BUILD_TOOLS_AMDGPU_PROCESSOR_TEST_DATA_H_

#include <stdint.h>

namespace amdgpu::testing {

struct Processor {
  // Unqualified compiler target name.
  const char* name;
  // GFX IP major version.
  uint32_t major;
  // GFX IP minor version.
  uint32_t minor;
  // GFX IP stepping, spelled in hexadecimal in the target name.
  uint32_t stepping;
};

inline constexpr Processor kProcessors[] = {
%s
};

}  // namespace amdgpu::testing

#endif  // IREE_BUILD_TOOLS_AMDGPU_PROCESSOR_TEST_DATA_H_
"""

def iree_amdgpu_processor_test_data():
    """Returns named compiler IPs for native tests, one per base processor."""

    # A revision-specific artifact has its base processor's compiler IP.
    # Physical GC revisions and their aliases are independent hardware facts.
    variants = [target for processor, _, target in PHYSICAL_TARGETS if processor != target]
    rows = [
        '  {"%s", %d, %d, %d},' % (name, int(name[3:-2]), int(name[-2]), int(name[-1], 16))
        for name, _, _, _ in EXACT_PROCESSORS
        if name not in variants
    ]
    return (_PROCESSOR_TEST_DATA % "\n".join(rows)).split("\n")
