// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/voice.h"

#include "iree/base/internal/unicode.h"
#include "loom/service/outcome.h"

static iree_status_t loom_serve_speech_voice_request_finish(
    iree_string_view_t content_type,
    loom_serve_speech_voice_request_t* request) {
  const iree_string_view_t id = iree_string_builder_view(&request->id);
  if (!id.size || !iree_unicode_utf8_validate(id) ||
      iree_string_view_find_char(id, '\0', 0) != IREE_STRING_VIEW_NPOS) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "voice ID must be nonempty UTF-8 without NUL bytes");
  }
  const iree_string_view_t transcript =
      iree_string_builder_view(&request->transcript);
  if (!iree_unicode_utf8_validate(transcript) ||
      iree_string_view_find_char(transcript, '\0', 0) !=
          IREE_STRING_VIEW_NPOS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "voice transcript must be UTF-8 without NUL bytes");
  }
  const iree_string_view_t audio = iree_string_builder_view(&request->storage);
  return iree_codec_audio_source_parse(
      content_type, iree_make_const_byte_span(audio.data, audio.size),
      &request->audio);
}

static iree_status_t loom_serve_speech_voice_request_append_sequence(
    const iree_byte_sequence_t* sequence, iree_string_builder_t* storage) {
  const uint64_t length = iree_byte_sequence_length(sequence);
  if (length > IREE_HOST_SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "voice field exceeds host storage");
  }
  char* data = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      storage, (iree_host_size_t)length, &data, &capacity));
  IREE_RETURN_IF_ERROR(iree_byte_sequence_read(
      sequence, 0, iree_make_byte_span(data, (iree_host_size_t)length)));
  iree_string_builder_commit_append(storage, (iree_host_size_t)length);
  return iree_ok_status();
}

iree_status_t loom_serve_speech_voice_request_initialize(
    iree_string_view_t id, iree_string_view_t content_type,
    iree_const_byte_span_t audio, iree_allocator_t host_allocator,
    loom_serve_speech_voice_request_t* out_request) {
  return loom_serve_speech_voice_request_initialize_with_transcript(
      id, iree_string_view_empty(), content_type, audio, host_allocator,
      out_request);
}

iree_status_t loom_serve_speech_voice_request_initialize_with_transcript(
    iree_string_view_t id, iree_string_view_t transcript,
    iree_string_view_t content_type, iree_const_byte_span_t audio,
    iree_allocator_t host_allocator,
    loom_serve_speech_voice_request_t* out_request) {
  *out_request = (loom_serve_speech_voice_request_t){0};
  iree_string_builder_initialize(host_allocator, &out_request->id);
  iree_string_builder_initialize(host_allocator, &out_request->transcript);
  iree_string_builder_initialize(host_allocator, &out_request->storage);
  iree_status_t status =
      iree_string_builder_append_string(&out_request->id, id);
  if (iree_status_is_ok(status)) {
    status =
        iree_string_builder_append_string(&out_request->transcript, transcript);
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_string(
        &out_request->storage,
        iree_make_string_view((const char*)audio.data, audio.data_length));
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_voice_request_finish(content_type, out_request);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_voice_request_deinitialize(out_request);
  }
  return status;
}

iree_status_t loom_serve_speech_voice_request_initialize_from_sequences(
    const iree_byte_sequence_t* id, iree_string_view_t content_type,
    const iree_byte_sequence_t* audio, iree_allocator_t host_allocator,
    loom_serve_speech_voice_request_t* out_request) {
  return loom_serve_speech_voice_request_initialize_recording_from_sequences(
      id, NULL, content_type, audio, host_allocator, out_request);
}

iree_status_t
loom_serve_speech_voice_request_initialize_recording_from_sequences(
    const iree_byte_sequence_t* id, const iree_byte_sequence_t* transcript,
    iree_string_view_t content_type, const iree_byte_sequence_t* audio,
    iree_allocator_t host_allocator,
    loom_serve_speech_voice_request_t* out_request) {
  *out_request = (loom_serve_speech_voice_request_t){0};
  if (!id || !audio) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "voice ID and audio fields are required");
  }
  iree_string_builder_initialize(host_allocator, &out_request->id);
  iree_string_builder_initialize(host_allocator, &out_request->transcript);
  iree_string_builder_initialize(host_allocator, &out_request->storage);
  iree_status_t status =
      loom_serve_speech_voice_request_append_sequence(id, &out_request->id);
  if (iree_status_is_ok(status) && transcript) {
    status = loom_serve_speech_voice_request_append_sequence(
        transcript, &out_request->transcript);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_voice_request_append_sequence(
        audio, &out_request->storage);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_voice_request_finish(content_type, out_request);
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_speech_voice_request_deinitialize(out_request);
  }
  return status;
}

void loom_serve_speech_voice_request_deinitialize(
    loom_serve_speech_voice_request_t* request) {
  iree_string_builder_deinitialize(&request->id);
  iree_string_builder_deinitialize(&request->transcript);
  iree_string_builder_deinitialize(&request->storage);
  *request = (loom_serve_speech_voice_request_t){0};
}

struct loom_serve_speech_voice_upload_t {
  // Service-owned receipt through the last source and encoding release.
  loom_serve_speech_consumer_t base;
  // Allocator owning the independent completion receipt.
  iree_allocator_t host_allocator;
  // Caller ownership, consumed by close on the serialized owner.
  bool caller_open;
  // Service ownership, consumed after all accepted borrowers retire.
  bool service_open;
  // Irreversible withdrawal of publication interest.
  bool cancelled;
  // Copy of the final take, owned independently of the generator invocation.
  iree_byte_span_t take;
  // Terminal result independent of service/model lifetime.
  iree_status_t status;
};

static void loom_serve_speech_voice_upload_release(
    loom_serve_speech_voice_upload_t* upload) {
  if (!upload->caller_open && !upload->service_open) {
    iree_allocator_free(upload->host_allocator, upload->take.data);
    iree_status_free(upload->status);
    iree_allocator_free(upload->host_allocator, upload);
  }
}

static bool loom_serve_speech_voice_upload_open(
    const loom_serve_speech_consumer_t* base) {
  const loom_serve_speech_voice_upload_t* upload =
      (const loom_serve_speech_voice_upload_t*)base;
  return upload->caller_open && !upload->cancelled;
}

static bool loom_serve_speech_voice_upload_credit(
    const loom_serve_speech_consumer_t* base) {
  return true;
}

static bool loom_serve_speech_voice_upload_end_credit(
    const loom_serve_speech_consumer_t* base) {
  return true;
}

static iree_status_t loom_serve_speech_voice_upload_encode(
    loom_serve_speech_consumer_t* base,
    const loom_serve_speech_block_t* block) {
  loom_serve_speech_voice_upload_t* upload =
      (loom_serve_speech_voice_upload_t*)base;
  if (block->take.data_length) {
    IREE_RETURN_IF_ERROR(iree_allocator_clone(
        upload->host_allocator, block->take, (void**)&upload->take.data));
    upload->take.data_length = block->take.data_length;
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_speech_voice_upload_publish(
    loom_serve_speech_consumer_t* base,
    loom_service_publication_t* out_result) {
  *out_result = LOOM_SERVICE_PUBLICATION_EMPTY;
  return iree_ok_status();
}

static void loom_serve_speech_voice_upload_cancel(
    loom_serve_speech_consumer_t* base) {
  loom_serve_speech_voice_upload_t* upload =
      (loom_serve_speech_voice_upload_t*)base;
  upload->cancelled = true;
}

static iree_status_t loom_serve_speech_voice_upload_end(
    loom_serve_speech_consumer_t* base, loom_service_work_result_t work,
    const loom_serve_speech_request_statistics_t* statistics,
    const iree_status_t status, iree_string_view_t explanation,
    bool* out_delivered) {
  (void)statistics;
  loom_serve_speech_voice_upload_t* upload =
      (loom_serve_speech_voice_upload_t*)base;
  *out_delivered = upload->caller_open;
  upload->service_open = false;
  if (upload->caller_open && work != LOOM_SERVICE_WORK_COMPLETED) {
    upload->status = iree_status_is_ok(status)
                         ? iree_status_from_code(IREE_STATUS_CANCELLED)
                         : iree_status_clone(status);
  }
  loom_serve_speech_voice_upload_release(upload);
  return iree_ok_status();
}

static const loom_serve_speech_consumer_vtable_t
    loom_serve_speech_voice_upload_vtable = {
        .is_open = loom_serve_speech_voice_upload_open,
        .can_write = loom_serve_speech_voice_upload_credit,
        .can_end = loom_serve_speech_voice_upload_end_credit,
        .encode = loom_serve_speech_voice_upload_encode,
        .publish = loom_serve_speech_voice_upload_publish,
        .cancel = loom_serve_speech_voice_upload_cancel,
        .end = loom_serve_speech_voice_upload_end,
};

iree_status_t loom_serve_speech_voice_upload_allocate(
    iree_allocator_t host_allocator,
    loom_serve_speech_voice_upload_t** out_upload,
    loom_serve_speech_consumer_t** out_consumer) {
  *out_upload = NULL;
  *out_consumer = NULL;
  loom_serve_speech_voice_upload_t* upload = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*upload), (void**)&upload));
  upload->host_allocator = host_allocator;
  upload->caller_open = true;
  upload->service_open = true;
  *out_upload = upload;
  upload->base.vtable = &loom_serve_speech_voice_upload_vtable;
  *out_consumer = &upload->base;
  return iree_ok_status();
}

bool loom_serve_speech_voice_upload_is_complete(
    const loom_serve_speech_voice_upload_t* upload) {
  return !upload->service_open;
}

iree_status_t loom_serve_speech_voice_upload_status(
    const loom_serve_speech_voice_upload_t* upload) {
  return iree_status_clone(upload->status);
}

iree_const_byte_span_t loom_serve_speech_voice_upload_take(
    const loom_serve_speech_voice_upload_t* upload) {
  return !upload->service_open && iree_status_is_ok(upload->status)
             ? iree_make_const_byte_span(upload->take.data,
                                         upload->take.data_length)
             : iree_const_byte_span_empty();
}

void loom_serve_speech_voice_upload_close(
    loom_serve_speech_voice_upload_t* upload) {
  upload->caller_open = false;
  loom_serve_speech_voice_upload_release(upload);
}
