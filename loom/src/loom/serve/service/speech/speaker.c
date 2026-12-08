// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/speaker.h"

#include "loom/serve/media/audio_recording.h"

static void loom_serve_speech_recording_release(void* self,
                                                iree_byte_span_t storage) {
  loom_serve_audio_recording_free(self);
}

iree_status_t loom_serve_speech_speaker_prepare(
    const loom_serve_speech_speaker_program_t* program, uint32_t version,
    iree_host_size_t ordinal, const loom_serve_audio_source_t* audio,
    iree_host_size_t audio_capacity, uint32_t native_rate,
    iree_string_view_t transcript, iree_allocator_t allocator,
    loom_serve_speech_speaker_t** out_speaker, iree_vm_buffer_t** out_state,
    iree_vm_buffer_t** out_payload) {
  *out_speaker = NULL;
  *out_state = *out_payload = NULL;
  loom_serve_audio_recording_t* recording = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_audio_recording_allocate(
      audio, (loom_serve_audio_recording_limit_t){audio_capacity, native_rate},
      allocator, &recording));
  const loom_serve_audio_source_t decoded =
      loom_serve_audio_recording_source(recording);
  iree_vm_buffer_t* samples = NULL;
  iree_status_t status = iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)decoded.data.data, decoded.data.data_length),
      (iree_vm_buffer_release_callback_t){loom_serve_speech_recording_release,
                                          recording},
      allocator, &samples);
  if (!iree_status_is_ok(status)) {
    loom_serve_audio_recording_free(recording);
    return status;
  }
  iree_vm_variant_t arguments[5] = {iree_vm_buffer_variant_from_ptr_borrowed(
      program->types, program->model_state)};
  iree_host_size_t index = 1;
  if (version < 3) {
    arguments[index++] = iree_vm_variant_from_i64(ordinal);
  }
  arguments[index++] =
      iree_vm_buffer_variant_from_ptr_move(program->types, &samples);
  arguments[index++] = iree_vm_variant_from_i64(decoded.sample_rate);
  arguments[index++] = iree_vm_variant_from_i64(decoded.channels);
  if (version >= 3) {
    iree_vm_buffer_t* text = NULL;
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(transcript.data, transcript.size), 1,
        allocator, &text);
    arguments[index++] =
        iree_vm_buffer_variant_from_ptr_move(program->types, &text);
  }
  iree_vm_variant_t results[3] = {0};
  if (iree_status_is_ok(status)) {
    status = iree_vm_invoke(program->invocation, program->prepare,
                            iree_vm_variant_span_from_array(arguments),
                            iree_vm_variant_span_from_array(results));
  }
  iree_vm_buffer_t* voice = NULL;
  iree_vm_buffer_t* state = NULL;
  iree_vm_buffer_t* payload = NULL;
  iree_host_size_t result_index = 0;
  if (iree_status_is_ok(status) && version < 3) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        program->types, results[result_index++], &voice);
    if (iree_status_is_ok(status) && !voice) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source voice state must not be null");
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        program->types, results[result_index++], &state);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        program->types, results[result_index++], &payload);
  }
  int64_t bytes = 0;
  if (iree_status_is_ok(status) && version >= 3) {
    status = iree_vm_i64_from_variant(results[result_index], &bytes);
    if (iree_status_is_ok(status) && bytes < 0) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "negative speaker checkpoint length");
    }
  }
  loom_serve_speech_speaker_t* prepared = NULL;
  if (iree_status_is_ok(status)) {
    status =
        iree_allocator_malloc(allocator, sizeof(*prepared), (void**)&prepared);
  }
  if (iree_status_is_ok(status)) {
    iree_vm_buffer_retain(voice);
    prepared->state = voice;
    prepared->bytes = (iree_device_size_t)bytes;
    iree_vm_buffer_retain(state);
    iree_vm_buffer_retain(payload);
    *out_speaker = prepared;
    *out_state = state;
    *out_payload = payload;
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  return status;
}

static iree_status_t loom_serve_speech_speaker_invoke(
    const loom_serve_speech_speaker_program_t* program,
    iree_vm_function_t function, iree_vm_variant_span_t arguments,
    iree_vm_buffer_t** out_buffer) {
  iree_vm_variant_t result = {0};
  IREE_RETURN_IF_ERROR(iree_vm_invoke(program->invocation, function, arguments,
                                      (iree_vm_variant_span_t){&result, 1}));
  iree_status_t status =
      iree_vm_buffer_ptr_from_variant_move(program->types, &result, out_buffer);
  iree_vm_variant_span_reset((iree_vm_variant_span_t){&result, 1});
  IREE_RETURN_IF_ERROR(status);
  return *out_buffer ? iree_ok_status()
                     : iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                        "source returned null speaker state");
}

iree_status_t loom_serve_speech_speaker_publish(
    const loom_serve_speech_speaker_program_t* program,
    iree_vm_buffer_t* upload_state, iree_allocator_t allocator,
    loom_serve_speech_speaker_t* speaker) {
  iree_vm_variant_t args[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(program->types,
                                               program->model_state),
      iree_vm_buffer_variant_from_ptr_borrowed(program->types, upload_state)};
  iree_vm_buffer_t* published = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_speech_speaker_invoke(
      program, program->publish, iree_vm_variant_span_from_array(args),
      &published));
  // The source can publish its mutable upload storage. Hand synthesis a
  // read-only view once, so every selection can reuse it without copying.
  iree_status_t status = iree_vm_buffer_subspan(
      published, 0, iree_vm_buffer_length(published),
      IREE_VM_BUFFER_ACCESS_FLAG_READ, allocator, &speaker->state);
  iree_vm_buffer_release(published);
  return status;
}

iree_status_t loom_serve_speech_speaker_bind(
    const loom_serve_speech_speaker_program_t* program,
    const loom_serve_speech_speaker_t* speaker,
    loom_serve_speech_checkpoint_t* checkpoint,
    loom_serve_speech_checkpoint_access_t access, iree_vm_buffer_t** state) {
  iree_vm_variant_t args[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(program->types,
                                               program->model_state),
      iree_vm_buffer_variant_from_ptr_borrowed(program->types, *state),
      iree_vm_buffer_variant_from_ptr_borrowed(program->types, speaker->state),
      iree_vm_variant_from_i64(loom_serve_speech_checkpoint_offset(checkpoint)),
      iree_vm_variant_from_i32(access)};
  iree_vm_buffer_t* bound = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_speech_speaker_invoke(
      program, program->bind, iree_vm_variant_span_from_array(args), &bound));
  iree_vm_buffer_release(*state);
  *state = bound;
  return iree_ok_status();
}
