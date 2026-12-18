// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PARAMETER_INPUTS_H_
#define LOOM_RUNTIME_PARAMETER_INPUTS_H_

#include "iree/io/parameter_index.h"
#include "iree/io/parameter_provider.h"
#include "iree/vm/process.h"
#include "loom/runtime/parameter/sources.h"
#include "loom/runtime/program/preparation.h"

#ifdef __cplusplus
extern "C" {
#endif

// Immutable source-selected read ranges. Keys and metadata borrow retained
// indexes; captured host buffers own snapshots independent of the policy VM.
typedef struct loom_runtime_weight_inputs_t loom_runtime_weight_inputs_t;

// Retains the selected indexes and providers in policy-local input order.
// Input ordinals were checked at the source declaration boundary. The catalog
// and declaration may retire independently after this call; unused peers are
// not retained by the plan.
iree_status_t loom_runtime_weight_inputs_allocate(
    const loom_runtime_preparation_parameter_t* parameter,
    loom_runtime_parameter_sources_t* sources, iree_allocator_t host_allocator,
    loom_runtime_weight_inputs_t** out_inputs);
void loom_runtime_weight_inputs_free(loom_runtime_weight_inputs_t* inputs);

// Borrows one indexed source, with ordinal established by declaration capture.
// The final source, when present, privately owns generated host snapshots.
iree_io_parameter_provider_t* loom_runtime_weight_inputs_provider(
    const loom_runtime_weight_inputs_t* inputs, uint32_t source);
uint32_t loom_runtime_weight_inputs_source_count(
    const loom_runtime_weight_inputs_t* inputs);

// Checks an implicit source-zero read against the external checkpoint index
// during preparation. A larger entry is valid; only the requested prefix is
// read. Empty input recipes use this for unchanged or in-place prepared bytes.
iree_status_t loom_runtime_weight_inputs_validate_direct(
    const loom_runtime_weight_inputs_t* inputs, iree_string_view_t key,
    iree_device_size_t byte_length);

// One validated source range for a final tensor or a preparation command.
typedef struct loom_runtime_weight_input_t {
  // Canonical source key and metadata, borrowed from its immutable index.
  const iree_io_parameter_index_entry_t* entry;
  // Byte placement relative to the tensor or its command's input staging.
  iree_io_parameter_span_t span;
  // Independent checkpoint ordinal; identical keys in peers remain distinct.
  uint32_t source;
} loom_runtime_weight_input_t;

// Captured input extent for one output range. A command consumes these bytes
// through staging; without a command they cover the complete tensor directly.
// Empty recipes use canonical source-zero reads, with optional equal-size
// in-place preparation.
typedef struct loom_runtime_weight_input_recipe_t {
  // First input ordinal in the plan's immutable range table.
  uint32_t first;
  // Number of consecutive input ranges in declaration order.
  uint32_t count;
  // Captured extent, including source-selected alignment gaps.
  iree_device_size_t byte_length;
  // Captured payload bytes, excluding alignment gaps.
  iree_device_size_t payload_length;
  // Maximum input alignment within this recipe.
  iree_device_size_t alignment;
} loom_runtime_weight_input_recipe_t;

// One application of a tensor's preparation command.
typedef struct loom_runtime_weight_slice_t {
  // Bytes produced at the next contiguous output position.
  iree_device_size_t byte_length;
  // Reads relative to the beginning of one staging lane.
  loom_runtime_weight_input_recipe_t inputs;
} loom_runtime_weight_slice_t;

typedef struct loom_runtime_weight_slices_t {
  // Number of explicitly closed output slices.
  iree_host_size_t count;
  // Owned in declaration order, allocated only for explicit output slices.
  loom_runtime_weight_slice_t* values;
} loom_runtime_weight_slices_t;

typedef struct loom_runtime_weight_capture_t {
  // Entire tensor's inputs for implicit output, empty after explicit output.
  loom_runtime_weight_input_recipe_t pending;
  // Total byte length of the explicit slices.
  iree_device_size_t byte_length;
  // Individual input recipes and their output sizes.
  loom_runtime_weight_slices_t slices;
  // Number of uint32_t result words written by each command application.
  uint32_t status_count;
} loom_runtime_weight_capture_t;

// Checks the complete policy result against one reflected tensor. Input
// ranges and staging offsets have already been checked during capture.
iree_status_t loom_runtime_weight_capture_validate(
    const loom_runtime_weight_capture_t* capture, bool has_command,
    int64_t policy_length, iree_string_view_t key,
    iree_device_size_t tensor_length);

// Includes a command's captured recipe in reusable staging geometry. Direct
// recipes need no staging. Rejects unaddressable combined lane alignment.
iree_status_t loom_runtime_weight_inputs_reserve_staging(
    loom_runtime_weight_inputs_t* inputs,
    loom_runtime_weight_input_recipe_t recipe);

// Borrows a validated range after policy capture has completed.
const loom_runtime_weight_input_t* loom_runtime_weight_inputs_at(
    const loom_runtime_weight_inputs_t* inputs, uint32_t ordinal);

// Largest staged input extent, aligned for reuse by independent lanes.
// Zero means no out-of-place preparation. No allocation occurs here.
iree_device_size_t loom_runtime_weight_inputs_staging_length(
    const loom_runtime_weight_inputs_t* inputs);
iree_device_size_t loom_runtime_weight_inputs_staging_alignment(
    const loom_runtime_weight_inputs_t* inputs);

// Links the source-facing "weights" capability beside "prepare":
//   count() -> i32
//   parameter(i32 source, buffer key, i64 key_offset, i64 key_length)
//     -> (buffer metadata, i64 byte_length)
//   input(i32 source, buffer key, i64 key_offset, i64 key_length,
//         i64 offset, i64 length, i64 alignment) -> i64
//   input_buffer(buffer data, i64 alignment) -> i64
//   output(i64 byte_length)
// Output closes the current recipe and starts the next at staging offset zero.
// The tensor's preparer runs once per slice with that slice as binding zero.
// The slices must cover the tensor exactly and consume every declared input.
// Key ranges are readable byte spans borrowed only during the call. Lookup
// retains the canonical index entry, so callers can immediately reuse key
// storage. Invalid source ordinals and key ranges fail before capture.
// parameter exposes the index format's opaque metadata; interpretation belongs
// to the model policy. input captures a nonempty, in-bounds range and returns
// its aligned offset within the recipe. Without a command, the recipe must
// cover the final tensor contiguously; otherwise offsets address command input
// staging. input_buffer snapshots a nonempty readable buffer into that recipe.
// Later writes and VM teardown do not affect captured bytes; snapshots live
// until the plan and its reads retire. Alignment is a positive power of two.
// count and source ordinals describe only declared
// checkpoints, never generated buffers. The plan outlives the module and all
// source programs borrowing returned metadata.
iree_status_t loom_runtime_weight_inputs_module_create(
    loom_runtime_weight_inputs_t* inputs, iree_vm_environment_t* environment,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module);

// Serializes one weight policy invocation. Take ends capture even on failure
// and transfers slices.values to the caller, using the module's allocator.
void loom_runtime_weight_inputs_module_begin(iree_vm_module_t* module);
loom_runtime_weight_capture_t loom_runtime_weight_inputs_module_take(
    iree_vm_module_t* module);

// Runs prepare_weight once and validates the resulting command and reads.
// The caller owns the returned preparation and all captured slices, including
// slices already captured when the invocation or validation fails.
iree_status_t loom_runtime_weight_inputs_invoke(
    iree_vm_invocation_t* invocation, iree_vm_function_t function,
    iree_vm_module_t* preparation_module, iree_vm_module_t* inputs_module,
    iree_string_view_t name, iree_device_size_t length,
    loom_runtime_preparation_t** out_preparation,
    loom_runtime_weight_capture_t* out_capture);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PARAMETER_INPUTS_H_
