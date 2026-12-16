// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PROGRAM_MODULE_H_
#define LOOM_RUNTIME_PROGRAM_MODULE_H_

#include "iree/hal/vm/types.h"
#include "iree/vm/module.h"
#include "loom/runtime/command/program.h"
#include "loom/runtime/execution/dispatch.h"

#ifdef __cplusplus
extern "C" {
#endif

// A prepared stage selected by its index in one model residency.
typedef struct loom_runtime_stage_t {
  // Reusable commands retained by the module; NULL for a direct stage.
  iree_hal_command_buffer_t* command_buffer;
  // Exact number of model-provided buffers, excluding private workspace.
  uint16_t binding_count;
  // Compiler-owned private binding, inserted by the runner when nonempty.
  loom_cmd_program_transient_requirement_t transient;
  // Retained native stage, mutually exclusive with command_buffer. Direct
  // stages have no compiler-planned global transient workspace.
  loom_runtime_dispatch_t* dispatch;
} loom_runtime_stage_t;

// Reserves a replacement's command workspace after all fallible table
// preparation. Success commits both the reservation and the bindings on
// this owner turn. Failure leaves the preceding reservation and table intact.
typedef struct loom_runtime_module_workspace_t {
  // Borrowed model owner, valid across all stage bindings.
  void* self;
  // Registers execution geometry and checks the owner's admission budget.
  // NULL registers geometry directly with the execution.
  iree_status_t (*reserve)(void* self,
                           iree_hal_pool_reservation_request_t requirement);
} loom_runtime_module_workspace_t;

// Cold capabilities shared by every invocation of one model program.
typedef struct loom_runtime_module_options_t {
  // Released service modules declare owning HAL arguments. Both conventions
  // use the same synchronous operations and preserve queue ownership.
  bool owned_hal_arguments;
  // Largest typed execute_N import exposed, independent of loaded stage count.
  // Every arity from zero through this value is available, including branches
  // whose stages are not loaded. UINT16_MAX is not a valid capacity.
  uint16_t binding_capacity;
  // Initial command table; indices are local to this module, not handles.
  struct {
    // Number of prepared stages.
    iree_host_size_t count;
    // Stage descriptors copied and commands retained at creation.
    const loom_runtime_stage_t* values;
  } stages;
  // Initial feedback destinations shared by serialized model invocations.
  struct {
    // Number of addressable feedback slots.
    iree_host_size_t count;
    // Descriptors are copied; payload storage remains borrowed through all
    // accepted feedback, including partial submission failure and teardown.
    const iree_byte_span_t* values;
  } feedback;
  // Optional owner of admission across initial and replacement stage tables.
  loom_runtime_module_workspace_t workspace;
} loom_runtime_module_options_t;

// Creates the runner-local native "runner" module. execute_N exports
// (i32 stage, ptr<hal.buffer>, ... N slots ...) -> i64. Linking checks
// reference types; calls check the stage's exact arity and reject null buffers
// before enqueuing without waiting. Private transient bindings are
// queue-allocated around each execute and are not model VM arguments.
//
// feedback(i32 slot, ptr<hal.buffer> source, i64 offset, i64 length) -> i64
// downloads into a registered host span from its beginning. Host bounds are
// checked here; HAL checks device ranges. Feedback advances only the
// independent feedback timeline. Returned values identify accepted submissions
// in |execution| only. The host retains that context when interpreting results;
// they are not global handles.
//
// fence(i64 work) -> ref<hal.fence> retains an accepted work timepoint,
// rejecting values beyond this execution's submitted work. It excludes later
// work and the independent feedback branch. join(ptr<hal.fence>) imports an
// external completion set into subsequent model work without a CPU wait or a
// global device barrier. A null fence represents an empty dependency set.
// Neither operation establishes ownership of other operations' storage.
//
// timestamp(ptr<hal.buffer> target, i64 byte_offset) -> i64 enqueues a
// queue-clock capture on the work timeline. Its result is an accepted work
// value, not the tick. The source owns the destination and can return samples
// through normal feedback. timestamp_clock() -> (i64 frequency_hz, i32 bits)
// queries the immutable dispatch-family clock. Zero frequency/width means no
// clock is advertised; an unsupported capture fails through HAL. Ticks are
// comparable only within that family and elapsed differences wrap at bits.
// A captured zero is valid; successful completion establishes sample validity.
//
// HAL arguments borrow the caller's handles for the synchronous invocation.
// Accepted queue operations retain their own resources through completion.
// Fence results transfer an owner to the source.
//
// The module retains |execution| and stage commands. Its declarations are
// immutable. Per-invocation binding scratch lives in the process storage, so
// sessions sharing one model process need no VM state or allocation of their
// own. Registered HAL types must outlive this module and all its references.
iree_status_t loom_runtime_module_create(const iree_hal_vm_types_t* types,
                                         loom_runtime_execution_t* execution,
                                         loom_runtime_module_options_t options,
                                         iree_allocator_t host_allocator,
                                         iree_vm_module_t** out_module);

// Rebinds an existing feedback slot between serialized invocations. The owner
// has retired all feedback and host consumers of the previous destination and
// keeps the new storage alive through actual queue retirement, including on
// failure. Slot belongs to the module's original feedback table. No allocation
// or device wait occurs; source feedback still checks its requested byte
// extent.
void loom_runtime_module_bind_feedback(iree_vm_module_t* module,
                                       iree_host_size_t slot,
                                       iree_byte_span_t destination);

// Rebinds the native stages of a module created above without changing its VM
// declarations, process storage, feedback destinations or execution timeline.
// The nonempty table may grow or shrink; each stage's model-buffer arity must
// fit the original binding capacity. Commands, direct executables and private
// workspace requirements may change. The owner updates source stage indices
// together with the table, never midway through an invocation using them.
// All validation and workspace reservation precede publication. Failure leaves
// the previous bindings usable; success retains the new commands/executables.
// Accepted queue work retains its previous resources independently.
//
// The model owner serializes this call with VM invocations at a semantic model
// boundary. No device wait occurs. Buffer contents and parameter/state layout
// compatibility belong to that owner, not the native submission module.
iree_status_t loom_runtime_module_bind_stages(
    iree_vm_module_t* module, iree_host_size_t stage_count,
    const loom_runtime_stage_t* stages);

// Releases the copied stage table and every retained code reference at the
// same owner boundary as bind_stages, without allocation or a device wait.
// Submitted work retains its resources independently. Source execution rejects
// every stage until the owner binds a new table; VM declarations remain linked.
void loom_runtime_module_clear_stages(iree_vm_module_t* module);

// Maximum private allocation among the bound stages. Calls on the module's
// work timeline are ordered, so private storage is a peak, not a sum over
// stages or invocations. Model-owned inputs, outputs, and state are additional
// live storage. The owner captures this fact when binding the table; querying
// does not walk commands, allocate, or inspect HAL pool availability.
iree_hal_pool_reservation_request_t loom_runtime_module_workspace_requirement(
    const iree_vm_module_t* module);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PROGRAM_MODULE_H_
