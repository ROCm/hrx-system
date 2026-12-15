// Copyright 2022 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/base/internal/cpu_x86_64_cpuid.h"

#if defined(IREE_ARCH_X86_64)

#if defined(IREE_COMPILER_GCC_COMPAT)
#include <cpuid.h>

iree_cpu_x86_64_registers_t iree_cpu_x86_64_cpuid(uint32_t leaf,
                                                  uint32_t subleaf) {
  iree_cpu_x86_64_registers_t registers;
  __cpuid_count(leaf, subleaf, registers.eax, registers.ebx, registers.ecx,
                registers.edx);
  return registers;
}
#elif defined(IREE_COMPILER_MSVC_COMPAT)
#include <intrin.h>
#include <string.h>

#include "iree/base/attributes.h"

// Inlining __cpuidex under MSVC can produce incorrect EDX feature bits.
IREE_ATTRIBUTE_NOINLINE iree_cpu_x86_64_registers_t
iree_cpu_x86_64_cpuid(uint32_t leaf, uint32_t subleaf) {
  int eax, ecx;
  memcpy(&eax, &leaf, sizeof(eax));
  memcpy(&ecx, &subleaf, sizeof(ecx));
  int register_values[4];
  __cpuidex(register_values, eax, ecx);
  iree_cpu_x86_64_registers_t registers;
  memcpy(&registers, register_values, sizeof(registers));
  return registers;
}
#else
#error No CPUID intrinsic available for this compiler.
#endif  // IREE_COMPILER_GCC_COMPAT || IREE_COMPILER_MSVC_COMPAT

#endif  // IREE_ARCH_X86_64
