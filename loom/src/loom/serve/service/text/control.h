// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_TEXT_CONTROL_H_
#define LOOM_SERVE_SERVICE_TEXT_CONTROL_H_

#include "loom/runtime/program/module.h"
#include "loom/serve/service/text/source.h"
#include "loom/serve/service/text/state.h"

#ifdef __cplusplus
extern "C" {
#endif

// Host-side protocol buffers shared by the single model invocation. Their
// storage outlives final queue payload access, independently of the VM program.
enum {
  TEXT_HOST_PLAN = 0,
  TEXT_HOST_INPUT = 1,
  TEXT_HOST_METADATA = 2,
  TEXT_HOST_TOKENS = 3,
  TEXT_HOST_OUTPUTS = 4,
  TEXT_HOST_RESULTS = 5,
  TEXT_HOST_NEXT_RESULTS = 6,
  TEXT_HOST_PROGRESS = 7,
  TEXT_HOST_STATE_BINDINGS = 8,
  TEXT_HOST_STATE_ORIGINS = 9,
  // LE u32 continuation flags indexed by first-plan ordinal, not resident ID.
  TEXT_HOST_CONTINUATIONS = 10,
  // LE u32 actual candidate counts, indexed by first-plan ordinal.
  TEXT_HOST_PROPOSAL_COUNTS = 11,
  // LE u32 count followed by four LE i32 stop IDs per first-plan ordinal.
  TEXT_HOST_VERIFICATION_STOPS = 12,
  // LE i32 active mask row indices (-1 = unmasked), indexed by first-plan
  // ordinal. Allocated 0 bytes when the source lacks masked encoding.
  TEXT_HOST_MASK_SLOTS = 13,
  // Packed LE u32 token bitmasks (span_capacity * mask_row_bytes bytes).
  // Allocated 0 bytes when the source lacks masked encoding.
  TEXT_HOST_MASKS = 14,
  TEXT_HOST_BUFFER_COUNT = 15,
};

// Linked model-wide VM control and its borrowed native capabilities. The
// serialized model owner excludes concurrent invocation and joins CPU users
// before unlinking; pending device payloads retain the host buffers separately.
typedef struct loom_serve_text_control_t {
  // Native stage module retained independently of its linked program.
  iree_vm_module_t* native_module;
  // Optional source-root capability, enabled only during device submission.
  iree_vm_module_t* storage_module;
  // Shared VM process; rows hold no private VM instances.
  loom_runtime_program_t* program;
  // Input capability retained by the process for isolated request policy.
  iree_vm_module_t* input_module;
  // Isolated input/decode invocation, bound only for direct generation rows.
  iree_vm_function_t step;
  // Source-owned packed execution sequence.
  iree_vm_function_t epoch_step;
  // Semantic spans to packets and a source-owned view of exact upload ranges.
  iree_vm_function_t encode_epoch;
  // Masked span encoding role when source_supports_masks is true.
  iree_vm_function_t encode_epoch_masked;
  // Source-declared logical vocabulary width (0 when masked encoding absent).
  // When masked encoding is enabled, source->tokenizer vocab_capacity must be
  // <= model_vocab_size. Host callers size token masks to
  // ceil(model_vocab_size / 32) LE uint32_t words and TEXT_HOST_MASKS row
  // stride is mask_row_bytes = align_up(ceil(model_vocab_size / 32) * 4, 256).
  // Masked selection kernels signal empty mask support by publishing a token
  // ID < 0 (such as -1) or >= model_vocab_size (such as INT32_MAX).
  int32_t model_vocab_size;
  // 256-byte-aligned stride per active mask row (0 when masked encoding
  // absent).
  iree_host_size_t mask_row_bytes;
  // True when the compiled source exports encode_epoch_masked and
  // model_vocab_size.
  bool source_supports_masks;
  // Retired feedback to semantic row progress.
  iree_vm_function_t publish_epoch;
  // Number of bound publisher arguments. Released publishers lack the final
  // actual-candidate-count destination.
  iree_host_size_t publish_argument_count;
  // Row-table encoding after recurrent slot ownership changes.
  iree_vm_function_t encode_state;
  // Cold retained-layout growth and migration of source-owned host policy.
  iree_vm_function_t resize_state;
  // Request options to retained row policy.
  iree_vm_function_t bind_request;
  // Source-owned ranges for independent known-input activation capture.
  iree_vm_function_t capture_epoch;
  // Source-owned input validation and per-request known-input options.
  iree_vm_function_t prepare_request;
  // Owned known-input defaults; generative defaults belong to chat_policy.
  iree_vm_buffer_t* defaults;
  // Chat policy borrowing this program and owning its source-returned defaults.
  loom_serve_text_chat_policy_t chat_policy;
  // Queue-visible host payloads retained until actual device retirement.
  struct {
    // Owned buffers in the protocol slot order above.
    iree_vm_buffer_t* buffers[TEXT_HOST_BUFFER_COUNT];
    // Writable mappings valid for the corresponding buffer lifetime.
    iree_byte_span_t bytes[TEXT_HOST_BUFFER_COUNT];
  } host;
} loom_serve_text_control_t;

// Links prepared source against the existing state and native stages. Source,
// execution, and stage storage outlive the control program. Partial ownership
// is returned on failure and follows the same unlink/retirement cleanup.
iree_status_t loom_serve_text_control_initialize(
    const loom_serve_text_source_t* source, loom_runtime_execution_t* execution,
    iree_hal_queue_t* transfer, const loom_serve_text_state_t* state,
    iree_host_size_t token_capacity, iree_host_size_t span_capacity,
    iree_host_size_t stage_count, const loom_runtime_stage_t* stages,
    loom_runtime_module_workspace_t workspace, iree_allocator_t host_allocator,
    loom_serve_text_control_t* out_control);

// Drops VM references before native retirement, without freeing queue-visible
// host payloads. The owner first joins CPU invocation and stops submissions.
void loom_serve_text_control_unlink(loom_serve_text_control_t* control);

// Releases host payloads after actual queue retirement. Unlink must precede
// this call. Both cleanup operations accept partial initialization.
void loom_serve_text_control_deinitialize(loom_serve_text_control_t* control);

// Validates known tokens and resolves request policy on an exclusive VM loan.
// Source may retain either immutable input. The caller owns returned options.
iree_status_t loom_serve_text_control_prepare_request(
    loom_serve_text_control_t* control, const loom_serve_text_source_t* source,
    iree_vm_buffer_t* body, uint64_t request_id, iree_vm_buffer_t* tokens,
    iree_vm_buffer_t** out_options, bool* out_explained);

// Evaluates the checked model source against a validated native cohort, then
// copies and validates its output ranges before any retained row is mutated.
iree_status_t loom_serve_text_control_capture(
    loom_serve_text_control_t* control, const loom_serve_text_source_t* source,
    int32_t v1_ordinal, iree_host_size_t span_count,
    iree_device_size_t residual_length, iree_allocator_t host_allocator,
    loom_serve_text_capture_t** out_capture);

#ifdef __cplusplus
}  // extern "C"
#endif
#endif  // LOOM_SERVE_SERVICE_TEXT_CONTROL_H_
