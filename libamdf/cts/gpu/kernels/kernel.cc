// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/cts/gpu/kernels/kernel.h"

#include "libamdf/cts/gpu/util/target.h"

namespace kernels {

const Kernel* KernelSet::Find(const amdf_gpu_endpoint_info_t& endpoint) const {
  const auto target = amdf::cts::ExactGpuTarget(endpoint);
  if (target.empty()) {
    return nullptr;
  }
  for (const Kernel& kernel : variants) {
    if (target == kernel.target) {
      return &kernel;
    }
  }
  return nullptr;
}

}  // namespace kernels
