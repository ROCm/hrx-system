// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_VM_INVOCATION_STORAGE_H_
#define IREE_VM_INVOCATION_STORAGE_H_

#include "iree/vm/invocation.h"
#include "iree/vm/process_storage.h"

// Private invocation representation shared with process construction and
// provider execution. No declaration in this file is part of the public ABI.

typedef uint8_t iree_vm_invocation_state_t;
enum iree_vm_invocation_state_e {
  IREE_VM_INVOCATION_STATE_IDLE = 0u,
  IREE_VM_INVOCATION_STATE_RUNNING = 1u,
  IREE_VM_INVOCATION_STATE_SUSPENDED = 2u,
};

typedef uint8_t iree_vm_invocation_operation_t;
enum iree_vm_invocation_operation_e {
  IREE_VM_INVOCATION_OPERATION_NONE = 0u,
  IREE_VM_INVOCATION_OPERATION_CALL = 1u,
  IREE_VM_INVOCATION_OPERATION_PROCESS_CREATE = 2u,
};

// Driver-local child call requested by one module callback.
typedef struct iree_vm_call_request_t {
  // Resolved child module or null when no request is pending.
  const iree_vm_linked_module_t* linked_module;
  // Stable physical banks copied from the requesting callback.
  iree_vm_call_packet_t packet;
  // Module-local child function ordinal.
  uint16_t function_ordinal;
  // Whether the child may yield.
  bool may_yield;
} iree_vm_call_request_t;

// Native-stack context valid only during one module callback.
typedef struct iree_vm_callback_context_t {
  // Driver-local child request published by call helpers.
  iree_vm_call_request_t* call_request;
  // Whether the current function may yield.
  bool may_yield;
} iree_vm_callback_context_t;

struct iree_vm_frame_t {
  // Stack cursor restored when this frame is removed.
  uint8_t* allocation_begin;
  // Aligned module-owned payload.
  void* storage;
  // Exact parent frame at the pre-callee boundary.
  iree_vm_frame_t* parent;
  // Sole linked-module and resume-routing identity.
  const iree_vm_linked_module_t* linked_module;
  // No-fail cleanup for the module-owned payload.
  iree_vm_frame_cleanup_fn_t cleanup;
  // Module-local function ordinal.
  uint16_t function_ordinal;
  // Whether the framed function may yield.
  bool may_yield;
};

struct iree_vm_invocation_t {
  // First byte in the complete caller-provided storage span.
  uint8_t* storage_begin;
  // One-past-last byte in the complete storage span.
  uint8_t* storage_end;
  // Current composite frame-stack allocation cursor.
  uint8_t* stack_cursor;
  // Current top module-owned frame.
  iree_vm_frame_t* top_frame;
  // Process borrowed by calls or owned while construction is unpublished.
  iree_vm_process_t* process;
  // Native-stack callback context or null outside a module callback.
  const iree_vm_callback_context_t* callback_context;
  // Program-linked callable ABI borrowed for the active root operation.
  const iree_vm_program_callable_abi_t* root_callable_abi;
  // Wake callback stable for the complete active operation.
  iree_vm_invocation_wake_callback_t wake_callback;
  // IDLE sentinel, active NONE, or the first cancellation reason.
  iree_atomic_int32_t cancel_reason;
  // Current exclusive-driver state.
  iree_vm_invocation_state_t state;
  // Current root operation kind.
  iree_vm_invocation_operation_t operation;
  // Whether root staging contains a nonnull external borrowed ref.
  bool has_external_borrowed_arguments;
  // Whether storage was returned by |iree_vm_invocation_allocate|.
  bool is_allocated;
};

static_assert(sizeof(void*) != 8 || sizeof(iree_vm_frame_t) <= 48,
              "64-bit generic frames must fit in 48 bytes");

// Private atomic sentinel distinguishing idle from active uncancelled state.
#define IREE_VM_INVOCATION_CANCEL_REASON_IDLE INT32_MAX

// Returns the max-aligned base of invocation-owned root call banks.
static inline uint8_t* iree_vm_invocation_stack_base(
    iree_vm_invocation_t* invocation) {
  return (uint8_t*)invocation + iree_sizeof_struct(*invocation);
}

// Returns whether |invocation| can accept a new operation.
bool iree_vm_invocation_is_idle(const iree_vm_invocation_t* invocation);

// Removes complete frames above |stack_cursor| in exact LIFO order.
void iree_vm_invocation_unwind_to(iree_vm_invocation_t* invocation,
                                  uint8_t* stack_cursor);

// Validates public span storage without changing invocation or caller bytes.
iree_status_t iree_vm_invocation_validate_boundary(
    const iree_vm_invocation_t* invocation, iree_vm_variant_span_t arguments,
    iree_vm_variant_span_t results, iree_byte_span_t outcome_storage,
    iree_vm_error_t** out_raise);

// Releases all valid carriers in a well-formed public argument span.
void iree_vm_invocation_consume_arguments(iree_vm_variant_span_t arguments);

// Validates one root call before process allocation or provider entry. A
// semantic failure consumes |arguments|; success leaves them unchanged.
iree_status_t iree_vm_invocation_preflight_root(
    iree_vm_invocation_t* invocation, const iree_vm_program_t* program,
    uint64_t target_bits, const iree_vm_program_callable_abi_t* callable_abi,
    iree_vm_variant_span_t arguments, iree_vm_variant_span_t results,
    bool* out_has_external_borrowed_arguments);

// Stages and consumes a preflighted root call and publishes active state.
iree_vm_call_packet_t iree_vm_invocation_commit_root(
    iree_vm_invocation_t* invocation, iree_vm_invocation_operation_t operation,
    iree_vm_process_t* process,
    const iree_vm_program_callable_abi_t* callable_abi,
    iree_vm_variant_span_t arguments,
    iree_vm_invocation_wake_callback_t wake_callback,
    bool has_external_borrowed_arguments);

// Drives an already committed root target until completion or suspension.
iree_status_t iree_vm_invocation_drive_start(
    iree_vm_invocation_t* invocation, uint64_t target_bits,
    const iree_vm_call_packet_t* root_packet,
    iree_vm_execution_outcome_t* out_outcome);

// Drives suspended frames until the root completes or suspends again.
iree_status_t iree_vm_invocation_drive_resume(
    iree_vm_invocation_t* invocation, iree_vm_execution_outcome_t* out_outcome);

// Reconstitutes the durable packet for a resumed call or initializer.
iree_vm_call_packet_t iree_vm_invocation_root_packet(
    iree_vm_invocation_t* invocation);

// Validates staged results before publication. Returns the nonempty designated
// cause's slot through |out_raised_ref| or NULL for ordinary completion.
iree_status_t iree_vm_invocation_validate_root_results(
    iree_vm_invocation_t* invocation, const iree_vm_call_packet_t* packet,
    iree_vm_ref_t** out_raised_ref);

// Atomically claims completion and moves the validated cause to the host.
// Cancellation leaves every staged owner in place for abort.
iree_status_t iree_vm_invocation_claim_completion(
    iree_vm_invocation_t* invocation, iree_vm_ref_t* raised_ref,
    iree_vm_error_t** out_raise);

// Releases root ownership and returns an already closed operation to idle.
void iree_vm_invocation_finish(iree_vm_invocation_t* invocation);

// Atomically closes, unwinds, and returns one failed operation to idle.
void iree_vm_invocation_abort(iree_vm_invocation_t* invocation);

// Converts one winning cancellation reason into its terminal status.
iree_status_t iree_vm_invocation_cancel_status(
    iree_vm_cancel_reason_t cancel_reason);

#endif  // IREE_VM_INVOCATION_STORAGE_H_
