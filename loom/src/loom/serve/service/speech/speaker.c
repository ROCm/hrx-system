// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/speaker.h"

#include "iree/codec/audio/pcm_buffer.h"
#include "loom/runtime/program/input.h"

static void loom_serve_speech_pcm_buffer_release(void* self,
                                                 iree_byte_span_t storage) {
  iree_codec_audio_pcm_buffer_free(self);
}

// Without an explicit decoded byte limit, duration on the model clock
// bounds the decoder's sample storage. Raw PCM determines
// its own decoded byte count. A container can carry uncompressed S16LE at
// any recording rate. Allow the same 2x expansion and accommodate compressed
// audio up to the larger of native and 48 kHz stereo over the model duration.
static iree_status_t loom_serve_speech_speaker_decode(
    const loom_serve_speech_control_t* control,
    const iree_codec_audio_source_t* audio, uint32_t native_rate,
    uint32_t native_channels, iree_allocator_t allocator,
    iree_codec_audio_pcm_buffer_t** out_buffer) {
  const iree_host_size_t capacity = control->recording_frames;
  if (!capacity) {
    return iree_codec_audio_pcm_buffer_decode(audio, control->recording_bytes,
                                              allocator, out_buffer);
  }
  if (control->recording_bytes) {
    return iree_codec_audio_pcm_buffer_decode_frames(
        audio, capacity, native_rate, control->recording_bytes, allocator,
        out_buffer);
  }
  iree_host_size_t max_bytes = audio->data.data_length;
  if (audio->encoding != IREE_CODEC_AUDIO_ENCODING_F32LE) {
    max_bytes = 2 * iree_min(max_bytes, IREE_HOST_SIZE_MAX / 2);
  }
  if (audio->encoding == IREE_CODEC_AUDIO_ENCODING_CONTAINER) {
    uint64_t stereo_frames = 0;
    IREE_RETURN_IF_ERROR(iree_codec_audio_frame_count(capacity, native_rate,
                                                      48000, &stereo_frames));
    if (capacity > IREE_HOST_SIZE_MAX / sizeof(float) / native_channels ||
        stereo_frames > IREE_HOST_SIZE_MAX / sizeof(float) / 2) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "speaker duration exceeds host storage");
    }
    const iree_host_size_t samples = iree_max(
        capacity * native_channels, (iree_host_size_t)stereo_frames * 2);
    max_bytes = iree_max(max_bytes, samples * sizeof(float));
  }
  return iree_codec_audio_pcm_buffer_decode_frames(
      audio, capacity, native_rate, max_bytes, allocator, out_buffer);
}

iree_status_t loom_serve_speech_speaker_prepare(
    const loom_serve_speech_control_t* control, iree_host_size_t ordinal,
    const iree_codec_audio_source_t* audio, uint32_t native_rate,
    uint32_t native_channels, iree_string_view_t transcript,
    iree_allocator_t allocator, loom_serve_speech_speaker_t** out_speaker,
    iree_vm_buffer_t** out_state, iree_vm_buffer_t** out_payload,
    loom_service_input_rejection_t* out_rejection) {
  const uint32_t version = control->version;
  *out_rejection = (loom_service_input_rejection_t){0};
  *out_speaker = NULL;
  *out_state = *out_payload = NULL;
  iree_codec_audio_pcm_buffer_t* pcm = NULL;
  iree_status_t status = loom_serve_speech_speaker_decode(
      control, audio, native_rate, native_channels, allocator, &pcm);
  if (iree_status_is_invalid_argument(status) ||
      iree_status_is_unimplemented(status)) {
    out_rejection->status = status;
    out_rejection->has_explanation = true;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(status);
  const iree_codec_audio_source_t decoded =
      iree_codec_audio_pcm_buffer_source(pcm);
  iree_vm_buffer_t* samples = NULL;
  status = iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)decoded.data.data, decoded.data.data_length),
      (iree_vm_buffer_release_callback_t){loom_serve_speech_pcm_buffer_release,
                                          pcm},
      allocator, &samples);
  if (!iree_status_is_ok(status)) {
    iree_codec_audio_pcm_buffer_free(pcm);
    return status;
  }
  iree_vm_variant_t arguments[5] = {iree_vm_buffer_variant_from_ptr_borrowed(
      &control->vm_types, control->state)};
  iree_host_size_t index = 1;
  if (version < 3) {
    arguments[index++] = iree_vm_variant_from_i64(ordinal);
  }
  arguments[index++] =
      iree_vm_buffer_variant_from_ptr_move(&control->vm_types, &samples);
  arguments[index++] = iree_vm_variant_from_i64(decoded.sample_rate);
  arguments[index++] = iree_vm_variant_from_i64(decoded.channels);
  if (version == 3) {
    iree_vm_buffer_t* text = NULL;
    status = iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(transcript.data, transcript.size), 1,
        allocator, &text);
    arguments[index++] =
        iree_vm_buffer_variant_from_ptr_move(&control->vm_types, &text);
  }
  iree_vm_variant_t results[3] = {0};
  bool rejected = false;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_input_invoke(
        control->input_module,
        loom_runtime_program_invocation(control->program),
        control->prepare_voice, iree_vm_variant_span_from_array(arguments),
        iree_vm_variant_span_from_array(results),
        &out_rejection->has_explanation);
    rejected = iree_status_is_invalid_argument(status) ||
               iree_status_is_unimplemented(status);
  }
  iree_vm_buffer_t* voice = NULL;
  iree_vm_buffer_t* state = NULL;
  iree_vm_buffer_t* payload = NULL;
  iree_host_size_t result_index = 0;
  if (iree_status_is_ok(status) && version < 3) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        &control->vm_types, results[result_index++], &voice);
    if (iree_status_is_ok(status) && !voice) {
      rejected = true;
      out_rejection->has_explanation = true;
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "source voice state must not be null");
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        &control->vm_types, results[result_index++], &state);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_borrowed(
        &control->vm_types, results[result_index++], &payload);
  }
  int64_t bytes = 0;
  if (iree_status_is_ok(status) && version == 3) {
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
  if (rejected) {
    out_rejection->status = status;
    return iree_ok_status();
  }
  return status;
}

static iree_status_t loom_serve_speech_speaker_invoke(
    const loom_serve_speech_control_t* control, iree_vm_function_t function,
    iree_vm_variant_span_t arguments, iree_vm_buffer_t** out_buffer) {
  iree_vm_variant_t result = {0};
  IREE_RETURN_IF_ERROR(
      loom_runtime_program_invoke(control->program, function, arguments,
                                  (iree_vm_variant_span_t){&result, 1}));
  iree_status_t status = iree_vm_buffer_ptr_from_variant_move(
      &control->vm_types, &result, out_buffer);
  iree_vm_variant_span_reset((iree_vm_variant_span_t){&result, 1});
  IREE_RETURN_IF_ERROR(status);
  return *out_buffer ? iree_ok_status()
                     : iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                        "source returned null speaker state");
}

iree_status_t loom_serve_speech_speaker_publish(
    const loom_serve_speech_control_t* control, iree_vm_buffer_t* upload_state,
    iree_allocator_t allocator, loom_serve_speech_speaker_t* speaker) {
  iree_vm_variant_t args[] = {iree_vm_buffer_variant_from_ptr_borrowed(
                                  &control->vm_types, control->state),
                              iree_vm_buffer_variant_from_ptr_borrowed(
                                  &control->vm_types, upload_state)};
  iree_vm_buffer_t* published = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_speech_speaker_invoke(
      control, control->publish_voice, iree_vm_variant_span_from_array(args),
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
    const loom_serve_speech_control_t* control,
    const loom_serve_speech_speaker_t* speaker,
    loom_serve_speech_checkpoint_t* checkpoint,
    loom_serve_speech_checkpoint_access_t access, iree_vm_buffer_t** state) {
  iree_vm_variant_t args[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&control->vm_types,
                                               control->state),
      iree_vm_buffer_variant_from_ptr_borrowed(&control->vm_types, *state),
      iree_vm_buffer_variant_from_ptr_borrowed(&control->vm_types,
                                               speaker->state),
      iree_vm_variant_from_i64(loom_serve_speech_checkpoint_offset(checkpoint)),
      iree_vm_variant_from_i32(access)};
  iree_vm_buffer_t* bound = NULL;
  IREE_RETURN_IF_ERROR(loom_serve_speech_speaker_invoke(
      control, control->bind_voice, iree_vm_variant_span_from_array(args),
      &bound));
  iree_vm_buffer_release(*state);
  *state = bound;
  return iree_ok_status();
}
