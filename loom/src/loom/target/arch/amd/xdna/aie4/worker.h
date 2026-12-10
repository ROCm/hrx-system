// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_WORKER_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_WORKER_H_

#include "loom/target/arch/amd/xdna/array/artifact.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie4_workers_t {
  // Indexed target facts and Low versions for this ELF.
  loom_xdna_sources_t* sources;
  // Completed instruction images indexed by symbol. Empty until the first run.
  iree_const_byte_span_t* images;
} loom_aie4_workers_t;

// Resolves and encodes a closed tile program. All compute rows use the same
// program aperture. Repeated references borrow the same scratch-arena bytes.
// A diagnosed rejection returns an empty span.
iree_status_t loom_aie4_worker_image(const loom_target_emit_request_t* request,
                                     loom_aie4_workers_t* workers,
                                     const loom_op_t* run,
                                     loom_symbol_ref_t symbol,
                                     uint32_t capacity,
                                     iree_const_byte_span_t* out_contents);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_WORKER_H_
