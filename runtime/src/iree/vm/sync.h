// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_VM_SYNC_H_
#define IREE_VM_SYNC_H_

#include "iree/vm/process.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Synchronously invokes |function| through the asynchronous execution core.
// Uses the same disjoint storage, argument consumption and result publication
// rules as iree_vm_invocation_start. On OK, inspect *out_raise before using
// the ordinary results. A nonempty error transfers one owner and leaves the
// results untouched. Terminal non-OK leaves all outputs untouched. The
// caller has exclusive access to |invocation| for the complete call and must
// not request cancellation concurrently. This method may deadlock when the
// host cannot make provider progress while the calling thread blocks.
//
// A host returning a single C status can consume the error at this boundary.
//
//   iree_vm_variant_t arguments[] = {iree_vm_variant_from_i32(value)};
//   iree_vm_variant_t results[1] = {0};
//   iree_vm_error_t* raised = NULL;
//   iree_status_t status = iree_vm_invoke(
//       invocation, function, iree_vm_variant_span_from_array(arguments),
//       iree_vm_variant_span_from_array(results), &raised);
//   iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
//   if (iree_status_is_ok(status) && raised) {
//     status = iree_vm_error_consume_status(raised);
//   }
//   if (iree_status_is_ok(status)) {
//     status = iree_vm_i32_from_variant(results[0], &result);
//   }
//   iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
//
// The argument reset releases owners only when structural rejection occurred;
// otherwise invoke already emptied the carriers. The result reset is safe
// because non-OK never modified the initially empty cells.
IREE_API_EXPORT iree_status_t iree_vm_invoke(iree_vm_invocation_t* invocation,
                                             iree_vm_function_t function,
                                             iree_vm_variant_span_t arguments,
                                             iree_vm_variant_span_t results,
                                             iree_vm_error_t** out_raise);

// Synchronously constructs and initializes one process through the
// asynchronous execution core. |arguments| must exactly match the optional
// executable initializer and is consumed on every well-formed return.
// Both receivers are required. After storage validation, |out_process| stays
// null until successful initialization. OK transfers either the process or
// the initializer's raise. Terminal failure leaves |out_raise| untouched. The
// caller has exclusive access to |invocation| for the complete call and must
// not request cancellation concurrently. This method may deadlock when the
// host cannot make provider progress while the calling thread blocks.
IREE_API_EXPORT iree_status_t iree_vm_process_create(
    iree_vm_program_t* program, iree_vm_invocation_t* invocation,
    iree_vm_variant_span_t arguments, iree_allocator_t host_allocator,
    iree_vm_process_t** out_process, iree_vm_error_t** out_raise);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_VM_SYNC_H_
