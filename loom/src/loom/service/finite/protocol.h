// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_FINITE_PROTOCOL_H_
#define LOOM_SERVICE_FINITE_PROTOCOL_H_

#include "iree/base/api.h"
#include "iree/vm/buffer.h"
#include "loom/service/kind.h"

// Initial member of each modality's request. The source packet and protocol
// metadata survive until the service releases the request's final CPU borrower,
// including cancelled peers.
typedef struct loom_service_finite_request_t {
  // Owned read-only source packet, with modality-defined indexed records.
  iree_vm_buffer_t* input;
  // Expected result rows in this request's original order.
  iree_host_size_t count;
} loom_service_finite_request_t;

// Native modality wiring for the shared finite cohort service, not a model
// plugin interface. Source programs still own preparation and learned math.
typedef struct loom_service_finite_protocol_t {
  // Native finite semantic role, independent of transport selection.
  loom_service_kind_t kind;
  // Client-visible output modality with static storage.
  iree_string_view_t output_modality;
  // Complete concrete request size, including its initial finite request
  // member.
  iree_host_size_t request_size;
  // Initializes zeroed concrete storage. Malformed input returns OK and
  // transfers an owned diagnostic through out_rejection; host/allocation
  // failure returns through the function result. Either failure leaves the
  // request deinitializable.
  iree_status_t (*initialize)(iree_string_view_t body,
                              iree_allocator_t host_allocator,
                              loom_service_finite_request_t* out_request,
                              iree_status_t* out_rejection);
  // Releases all concrete request storage, including its source input buffer.
  void (*deinitialize)(loom_service_finite_request_t* request);
  // Encodes trusted row spans from the checked source plan in client order as
  // one top-level JSON object ending in '}' with no trailing bytes. The service
  // appends terminal metadata at that boundary. Semantic result failures
  // propagate; no native neural postprocessing occurs.
  iree_status_t (*response)(const loom_service_finite_request_t* request,
                            iree_string_view_t model,
                            const iree_const_byte_span_t* rows,
                            uint64_t input_tokens,
                            iree_string_builder_t* output);
} loom_service_finite_protocol_t;

#endif  // LOOM_SERVICE_FINITE_PROTOCOL_H_
