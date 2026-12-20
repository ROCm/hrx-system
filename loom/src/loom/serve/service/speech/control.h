// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_SERVE_SERVICE_SPEECH_CONTROL_H_
#define LOOM_SERVE_SERVICE_SPEECH_CONTROL_H_

#include "iree/hal/vm/types.h"
#include "iree/vm/buffer.h"
#include "loom/runtime/program/program.h"

#ifdef __cplusplus
extern "C" {
#endif

// The model owns the VM environment and the cold state through the last
// numerical request. All resolved warm roles borrow this control program.
typedef struct loom_serve_speech_control_t {
  // Environment outliving all escaped buffers and linked capabilities.
  iree_vm_environment_t* environment;
  // Canonical HAL reference types borrowed from the environment.
  iree_hal_vm_types_t hal_types;
  // Canonical VM reference types borrowed from the environment.
  iree_vm_ref_types_t vm_types;
  // Immutable source stage tags in little-endian i64 order.
  iree_vm_buffer_t* tags;
  // One source process used by serialized owner/CPU calls.
  loom_runtime_program_t* program;
  // Private input capability retained by the linked program.
  iree_vm_module_t* input_module;
  // Opaque model state; source publishes conditioning only after retirement.
  iree_vm_buffer_t* state;
  // Initial conditioning bytes, retained through model queue retirement.
  iree_vm_buffer_t* initial_conditioning;
  // Read-only view of retired feedback, borrowed only during complete.
  iree_vm_buffer_t* feedback;
  // CPU one-time voice preparation, present only for speech ABI2.
  iree_vm_function_t prepare_voice;
  // CPU request preparation entry.
  iree_vm_function_t prepare_request;
  // CPU next-work facts, evaluated before cohort selection.
  iree_vm_function_t prepare_work;
  // CPU numerical cohort packing and phase/shape selection.
  iree_vm_function_t prepare_batch;
  // Owner-side bounded submission entry.
  iree_vm_function_t generate;
  // CPU interpretation of successfully retired output.
  iree_vm_function_t complete;
} loom_serve_speech_control_t;

// Bind the warm roles once after linking, before a request can run.
iree_status_t loom_serve_speech_control_bind(
    loom_serve_speech_control_t* control,
    iree_vm_signature_type_t device_buffer, bool has_voice);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_SERVE_SERVICE_SPEECH_CONTROL_H_
