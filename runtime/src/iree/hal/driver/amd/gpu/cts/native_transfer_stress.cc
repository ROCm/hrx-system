// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/cts/native_transfer_test_base.h"

namespace {

class GpuNativeTransferStressTest
    : public iree::hal::amd::gpu::cts::GpuNativeTransferTest {};

TEST_P(GpuNativeTransferStressTest, SustainedConcurrentStagingPressure) {
  RunConcurrentTransfers(8, 16);
}

INSTANTIATE_TEST_SUITE_P(Boundaries, GpuNativeTransferStressTest,
                         GpuNativeTransferStressTest::Cases(),
                         GpuNativeTransferStressTest::BoundaryName);

}  // namespace
