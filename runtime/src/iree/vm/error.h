// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_VM_ERROR_H_
#define IREE_VM_ERROR_H_

#include "iree/vm/variant.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// An immutable sequence of native diagnostics. NULL denotes success. An error
// may outlive the program that produced it. Any storage borrowed by a native
// status or its allocator must remain live for that lifetime.
typedef struct iree_vm_error_t iree_vm_error_t;

IREE_VM_DEFINE_TYPE_ADAPTERS(iree_vm_error, iree_vm_ref_types_t, error,
                             iree_vm_error_t)

// Consumes |status|. Success writes an owner or NULL for OK. If the VM cannot
// allocate an owner, returns the original failure and writes NULL. The caller
// supplies empty output storage.
IREE_API_EXPORT iree_status_t iree_vm_error_from_status_move(
    iree_status_t status, iree_allocator_t host_allocator,
    iree_vm_error_t** out_error);

// Borrows both inputs and returns an owner of their diagnostics, in order.
// NULL is the identity. Failure leaves |out_error| empty.
IREE_API_EXPORT iree_status_t iree_vm_error_join(
    iree_vm_error_t* first, iree_vm_error_t* second,
    iree_allocator_t host_allocator, iree_vm_error_t** out_error);

// Adds or releases one owner. Both operations accept NULL.
IREE_API_EXPORT void iree_vm_error_retain(iree_vm_error_t* error);
IREE_API_EXPORT void iree_vm_error_release(iree_vm_error_t* error);

// Returns the first diagnostic's code, or OK for NULL.
IREE_API_EXPORT iree_status_code_t
iree_vm_error_code(const iree_vm_error_t* error);

// Returns the number of original diagnostics, or zero for NULL.
IREE_API_EXPORT iree_host_size_t
iree_vm_error_diagnostic_count(const iree_vm_error_t* error);

// Borrows the status at |ordinal| while |error| is live. The caller may
// inspect its message and payloads. |ordinal| must be less than the count.
IREE_API_EXPORT const iree_status_t* iree_vm_error_diagnostic_at(
    const iree_vm_error_t* error, iree_host_size_t ordinal);

// Consumes one owner at a host boundary requiring a linear C status. Moves
// uniquely owned diagnostics and snapshots shared ones. The status clone and
// join operations can render payloads as text. Keep the VM error when access
// to each original, structured diagnostic is required. NULL yields OK.
IREE_API_EXPORT IREE_MUST_USE_RESULT iree_status_t
iree_vm_error_consume_status(iree_vm_error_t* error);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_VM_ERROR_H_
