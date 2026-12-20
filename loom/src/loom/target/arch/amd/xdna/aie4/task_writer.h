// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TASK_WRITER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TASK_WRITER_H_

#include "loom/codegen/low/builder.h"

// Builds a closed Low worker. The controller supplies the argument record
// and one finish-on-TLAST receiver in column SRAM. All placements with
// the same task format share the compiled image.
iree_status_t loom_aie4_build_task_writer(loom_builder_t* builder,
                                          loom_region_t* region,
                                          uint32_t argument_address,
                                          uint32_t mode);

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_TASK_WRITER_H_
