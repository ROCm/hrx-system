// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVICE_EXECUTABLES_H_
#define LOOM_SERVICE_EXECUTABLES_H_

#include "loom/runtime/device/device.h"
#include "loom/runtime/parameter/bank.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/program/jit.h"
#include "loom/runtime/program/module.h"
#include "loom/runtime/program/preparation.h"
#include "loom/runtime/program/stage_table.h"
#include "loom/service/execution_reconfiguration.h"
#include "loom/service/specialization.h"

#ifdef __cplusplus
extern "C" {
#endif

// Code ownership for one serialized model. Management selects a source
// generation for future invocations; preparation retains its own generation.
// Device results have no dependency on this owner after producer retirement.
typedef struct loom_service_executables_t loom_service_executables_t;

typedef struct loom_service_executable_options_t {
  // Shared device and compiler host, borrowed through destruction.
  loom_runtime_device_t* device;
  // Explicit storage and admission owner, borrowed through destruction.
  loom_runtime_pool_t* pool;
  // Original indexed source generation; its report outlives this owner.
  loom_runtime_jit_t* jit;
  // Original policy/checkpoint namespace, copied during allocation. Files stay
  // immutable while registered; replacement native providers do not replace it.
  const loom_runtime_sources_t* sources;
  // Borrowed execution and cold working set, outliving every request choice.
  loom_runtime_execution_t* execution;
  // Default admission, including every root reachable through cold ordinals.
  loom_runtime_residency_t* residency;
  // Immutable cold declarations, borrowed through every replacement job.
  const loom_runtime_preparation_t* preparation;
  // Immutable cold source catalog, borrowed through every request choice.
  loom_runtime_parameter_sources_t* parameter_sources;
  // Borrowed checkpoint owner and placement, live through every recording.
  // NULL for a parameter-free model.
  const loom_runtime_parameter_bank_t* parameters;
  // Original recorded table, borrowed until terminal retirement.
  const loom_runtime_stage_table_t* stages;
  // Recording and workspace ownership policy shared by every generation.
  loom_runtime_stage_record_options_t recording;
  // Borrowed runner, initially bound to stages and alive through retirement.
  iree_vm_module_t* runner;
  // Borrowed demand-read capability, bound alongside each invocation's code.
  iree_vm_module_t* parameter_module;
  // Bounds reusable request products without restricting one active request.
  loom_runtime_variant_cache_options_t cache;
  // Independent bounds on retained checkpoint entries and final packed bytes.
  // One active request may exceed these idle retention limits.
  loom_runtime_variant_cache_options_t parameter_cache;
} loom_service_executable_options_t;

iree_status_t loom_service_executables_allocate(
    const loom_service_executable_options_t* options,
    iree_allocator_t host_allocator,
    loom_service_executables_t** out_executables);

// All accepted compilation and invocation execution has retired. Management
// payloads have been disposed; a captured invocation may remain after a
// terminal submission failure. NULL is accepted.
void loom_service_executables_retire(loom_service_executables_t* executables);
bool loom_service_executables_is_retired(
    loom_service_executables_t* executables);
iree_status_t loom_service_executables_await_retirement(
    loom_service_executables_t* executables);
// Native release failure preserves the owner and outstanding banks for retry.
iree_status_t loom_service_executables_free(
    loom_service_executables_t* executables);

// Collects idle bank retirement on the serialized owner. Pending release owns
// its wake; a new checkpoint miss waits for it before allocating another bank.
iree_status_t loom_service_executables_query_status(
    loom_service_executables_t* executables);
bool loom_service_executables_is_pending(
    const loom_service_executables_t* executables);

// Captured invocation working set, including cold and selected checkpoints.
// Called after successful advance and before releasing the invocation.
loom_runtime_residency_t* loom_service_executables_residency(
    const loom_service_executables_t* executables);

// Model-wide management counts each bank once, including idle entries; request
// residencies overlap and must never be summed for physical accounting.
loom_runtime_residency_snapshot_t loom_service_executables_parameters(
    const loom_service_executables_t* executables);
void loom_service_executables_set_pinned(
    loom_service_executables_t* executables, bool pinned);
iree_status_t loom_service_executables_deactivate(
    loom_service_executables_t* executables, bool* out_complete);

loom_service_execution_update_t loom_service_executables_update(
    loom_service_executables_t* executables);

// Begins the sole invocation's code borrow before source preparation. The
// previous invocation has been released. Serialized with management selection.
void loom_service_executables_capture(loom_service_executables_t* executables);

// Transfers source declarations after CPU preparation, including NULL for a
// cold-table invocation. Command stages select checkpoint domains by source
// identity; new banks are prepared on demand. Omitted declarations preserve the
// whole original layout. All request stages share one binding map. Serialized
// with owner advance and selection.
void loom_service_executables_declare(loom_service_executables_t* executables,
                                      loom_runtime_preparation_t* preparation);

// Installs a nonblocking owner wake before accepting compilations. Detachment
// follows terminal advance of every accepted request compilation.
void loom_service_executables_set_observer(
    loom_service_executables_t* executables,
    loom_runtime_wake_callback_t observer);

// Resolves request declarations and binds the captured table before parameter
// admission. A miss submits compilation without waiting; completion schedules
// another owner turn. Cancellation skips unstarted work but joins accepted
// producers. A failed captured choice leaves the shared executable owner
// reusable and returns its diagnostic in out_result. Shared cache/parameter
// retirement failure returns through the function result. Either failure
// retains the invocation until release. New banks reserve their final storage
// and prepare source plans; checkpoint payload I/O and execution admission
// remain separate.
iree_status_t loom_service_executables_advance(
    loom_service_executables_t* executables,
    loom_service_specialization_flags_t flags,
    loom_service_specialization_result_t* out_result);

// Resolved arena-relative byte offsets in capture-ordinal order, encoded as
// little-endian u64 values. Borrowed after successful advance until invocation
// release; no selections yields an empty span. A VM consumer copies this span
// into an owned read-only buffer before passing it to model source.
iree_const_byte_span_t loom_service_executables_parameter_offsets(
    const loom_service_executables_t* executables);

// Releases an unsubmitted or fully retired invocation; no compiler/device wait.
void loom_service_executables_release(loom_service_executables_t* executables);

// Borrows an invocation-workspace stage's launch facts. Resolution succeeded,
// and the invocation retains its table through producer retirement.
// Runner-owned workspace stages use source ordinals directly without an
// additional mapping.
const loom_runtime_stage_launch_t* loom_service_executables_stage(
    const loom_service_executables_t* executables, uint32_t ordinal);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVICE_EXECUTABLES_H_
