// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/control.h"

iree_status_t loom_serve_speech_control_bind(
    loom_serve_speech_control_t* control,
    iree_vm_signature_type_t device_buffer, bool has_voice) {
  const iree_vm_signature_type_t buffer = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value.ref = control->vm_types.buffer};
  const iree_vm_signature_type_t i32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I32};
  const iree_vm_signature_type_t i64 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_I64};
  const iree_vm_signature_type_t f32 = {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value.scalar = IREE_VM_SCALAR_TYPE_F32};
  const iree_vm_signature_type_t request_arguments[] = {buffer, buffer, buffer,
                                                        buffer, i64,    f32};
  const iree_vm_signature_type_t voice_arguments[] = {buffer, i64, buffer, i64,
                                                      i64};
  const iree_vm_signature_type_t voice_results[] = {buffer, buffer, buffer};
  const iree_vm_signature_type_t state_pair[] = {buffer, buffer};
  const iree_vm_signature_type_t work_results[] = {buffer, i64, i64};
  const iree_vm_signature_type_t batch_arguments[] = {buffer, buffer, buffer,
                                                      buffer};
  const iree_vm_signature_type_t generate_arguments[] = {
      buffer,        device_buffer, device_buffer,
      device_buffer, device_buffer, device_buffer};
  const iree_vm_signature_type_t complete_arguments[] = {buffer, buffer, buffer,
                                                         i64, buffer};
  const iree_vm_signature_type_t complete_results[] = {i64, i64, i64, i32};
  const loom_runtime_program_binding_t bindings[] = {
      {IREE_SVL("prepare_request"),
       {request_arguments, IREE_ARRAYSIZE(request_arguments)},
       {state_pair, IREE_ARRAYSIZE(state_pair)},
       &control->prepare_request},
      {IREE_SVL("prepare_work"),
       {state_pair, IREE_ARRAYSIZE(state_pair)},
       {work_results, IREE_ARRAYSIZE(work_results)},
       &control->prepare_work},
      {IREE_SVL("prepare_batch"),
       {batch_arguments, IREE_ARRAYSIZE(batch_arguments)},
       {state_pair, IREE_ARRAYSIZE(state_pair)},
       &control->prepare_batch},
      {IREE_SVL("generate"),
       {generate_arguments, IREE_ARRAYSIZE(generate_arguments)},
       {NULL, 0},
       &control->generate},
      {IREE_SVL("complete"),
       {complete_arguments, IREE_ARRAYSIZE(complete_arguments)},
       {complete_results, IREE_ARRAYSIZE(complete_results)},
       &control->complete},
      {IREE_SVL("prepare_voice"),
       {voice_arguments, IREE_ARRAYSIZE(voice_arguments)},
       {voice_results, IREE_ARRAYSIZE(voice_results)},
       &control->prepare_voice},
  };
  return loom_runtime_program_bind_service(control->program, has_voice ? 6 : 5,
                                           bindings);
}
