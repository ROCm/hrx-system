// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_SAMPLING_H_
#define LOOM_SERVE_SERVICE_TEXT_SAMPLING_H_

#include "iree/base/api.h"
#include "iree/vm/environment.h"
#include "iree/vm/module.h"

#ifdef __cplusplus
extern "C" {
#endif

// Creates sampling.logit_bias(request: buffer, vocabulary: i64,
// capacity: i64) -> (buffer, i64 count).
//
// request is one complete UTF-8 JSON request object. Its optional top-level
// logit_bias member follows OpenAI semantics: an object mapping canonical
// decimal token IDs to finite numbers from -100 through 100. Absent, null and
// empty maps return an empty buffer and count zero. Otherwise the owned result
// contains count records of a little-endian u32 token ID followed by its
// little-endian F32 bias, in ascending token order. IDs are below vocabulary
// and unique. The source supplies vocabulary as its logit width, from one
// through 2^31, and capacity as the most entries it accepts, from zero through
// vocabulary. Malformed maps, out-of-range values, unknown or repeated IDs and
// excess entries fail with INVALID_ARGUMENT before any record is published.
//
// Source explicitly selects this codec by importing it; native chat and raw
// completion admission do not interpret the field. Applying the bias to logits
// before candidate selection belongs to the source sampler. The environment
// outlives the module and every returned buffer.
iree_status_t loom_serve_text_sampling_module_create(
    iree_vm_environment_t* environment, iree_allocator_t host_allocator,
    iree_vm_module_t** out_module);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_TEXT_SAMPLING_H_
