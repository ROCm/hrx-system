// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_CTS_GPU_UTIL_TARGET_H_
#define AMDF_CTS_GPU_UTIL_TARGET_H_

#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

#include "amdf/gpu.h"

namespace amdf::cts {

// Returns the exact compiler target for filtering, reporting, and selecting
// test images. An unknown revision of a qualified processor has no exact key.
inline std::string ExactGpuTarget(const amdf_gpu_endpoint_info_t& endpoint) {
  static constexpr struct {
    // Unqualified GFX IP name reported by discovery.
    std::string_view processor;
    // ASIC revision required to select the target.
    uint32_t revision;
    // Canonical code generation target.
    const char* target;
  } kRevisions[] = {
#define IREE_AMDGPU_PHYSICAL_TARGET(processor, revision, target) \
  {processor, revision, target},
#include "build_tools/amdgpu/identity_catalog.inl"
#undef IREE_AMDGPU_PHYSICAL_TARGET
  };
  const auto& ip = endpoint.gfx_ip;
  char processor[32];
  std::snprintf(processor, sizeof(processor), "gfx%u%u%x", ip.major, ip.minor,
                ip.stepping);
  bool requires_revision = false;
  for (const auto& entry : kRevisions) {
    if (entry.processor != processor) {
      continue;
    }
    requires_revision = true;
    if (entry.revision == endpoint.asic_revision) {
      return entry.target;
    }
  }
  return requires_revision ? "" : processor;
}

}  // namespace amdf::cts

#endif  // AMDF_CTS_GPU_UTIL_TARGET_H_
