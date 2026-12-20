// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/control.h"

iree_status_t loom_serve_speech_control_bind(
    loom_serve_speech_control_t* control,
    iree_vm_signature_type_t device_buffer, bool has_voice) {
  const bool speech3 = control->version == 3;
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
  iree_vm_signature_type_t selection = buffer;
  selection.kind |= IREE_VM_SIGNATURE_TYPE_SPAN_READ_ONLY;
  const iree_vm_signature_type_t ordered_arguments[] = {
      buffer, buffer, i64, selection, buffer, i64, f32, buffer, buffer, i32};
  const iree_vm_signature_type_t single_arguments[] = {buffer, buffer, buffer,
                                                       buffer, i64,    f32};
  const iree_vm_signature_type_t voice_arguments[] = {buffer, buffer, i64, i64,
                                                      buffer};
  const iree_vm_signature_type_t legacy_voice_arguments[] = {buffer, i64,
                                                             buffer, i64, i64};
  const iree_vm_signature_type_t voice_results[] = {buffer, buffer, i64};
  const iree_vm_signature_type_t request_results[] = {buffer, buffer, i64, i64};
  const iree_vm_signature_type_t legacy_voice_results[] = {buffer, buffer,
                                                           buffer};
  const iree_vm_signature_type_t bind_voice_arguments[] = {buffer, buffer,
                                                           buffer, i64, i32};
  const iree_vm_signature_type_t state_pair[] = {buffer, buffer};
  const iree_vm_signature_type_t work_arguments[] = {buffer, buffer, buffer};
  const iree_vm_signature_type_t work_results[] = {buffer, i64, i64, buffer,
                                                   i64};
  const iree_vm_signature_type_t batch_arguments[] = {buffer, buffer, buffer,
                                                      buffer};
  const iree_vm_signature_type_t generate_arguments[] = {
      buffer,        device_buffer, device_buffer,
      device_buffer, device_buffer, device_buffer};
  const iree_vm_signature_type_t complete_arguments[] = {buffer, buffer, buffer,
                                                         i64, buffer};
  const iree_vm_signature_type_t complete_results[] = {i64, i64, i64,
                                                       i32, i64, i64};
  const loom_runtime_program_binding_t bindings[] = {
      {IREE_SVL("prepare_request"),
       speech3
           ? (iree_vm_signature_type_span_t){ordered_arguments,
                                             IREE_ARRAYSIZE(ordered_arguments)}
           : (iree_vm_signature_type_span_t){single_arguments,
                                             IREE_ARRAYSIZE(single_arguments)},
       {request_results, speech3 ? 4u : 2u},
       &control->prepare_request},
      {IREE_SVL("prepare_work"),
       {work_arguments, speech3 ? 3u : 2u},
       {work_results, speech3 ? 5u : 3u},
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
       {complete_results, speech3 ? 6u : 4u},
       &control->complete},
      {IREE_SVL("prepare_voice"),
       {speech3 ? voice_arguments : legacy_voice_arguments, 5},
       {speech3 ? voice_results : legacy_voice_results, 3},
       &control->prepare_voice},
      {IREE_SVL("bind_voice"),
       {bind_voice_arguments, IREE_ARRAYSIZE(bind_voice_arguments)},
       {state_pair, 1},
       &control->bind_voice},
      {IREE_SVL("publish_voice"),
       {state_pair, IREE_ARRAYSIZE(state_pair)},
       {state_pair, 1},
       &control->publish_voice},
  };
  IREE_RETURN_IF_ERROR(loom_runtime_program_bind_service(
      control->program, 5 + (has_voice ? (speech3 ? 3 : 1) : 0), bindings));
  if (control->features & LOOM_SERVE_SPEECH_PORTABLE_TAKES) {
    const loom_runtime_program_binding_t take = {
        IREE_SVL("take"),
        {state_pair, IREE_ARRAYSIZE(state_pair)},
        {state_pair, 1},
        &control->take};
    return loom_runtime_program_bind_service(control->program, 1, &take);
  }
  return iree_ok_status();
}
