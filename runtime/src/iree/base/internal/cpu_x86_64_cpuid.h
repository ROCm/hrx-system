// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_BASE_INTERNAL_CPU_X86_64_CPUID_H_
#define IREE_BASE_INTERNAL_CPU_X86_64_CPUID_H_

#include <stdint.h>

#include "iree/base/target_platform.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Register outputs from one CPUID leaf and subleaf.
typedef struct iree_cpu_x86_64_registers_t {
  // EAX output.
  uint32_t eax;
  // EBX output.
  uint32_t ebx;
  // ECX output.
  uint32_t ecx;
  // EDX output.
  uint32_t edx;
} iree_cpu_x86_64_registers_t;

#if defined(IREE_ARCH_X86_64)
// Reads CPUID on the executing CPU. The caller checks leaf availability and
// any OS state required by the instructions it intends to use.
iree_cpu_x86_64_registers_t iree_cpu_x86_64_cpuid(uint32_t leaf,
                                                  uint32_t subleaf);
#endif  // IREE_ARCH_X86_64

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_BASE_INTERNAL_CPU_X86_64_CPUID_H_
