// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/request_program.h"

static iree_status_t loom_serve_speech_request_bytes(
    const iree_vm_ref_types_t* types, iree_string_view_t bytes,
    iree_allocator_t allocator, iree_vm_variant_t* out_value) {
  iree_vm_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_vm_buffer_clone(IREE_VM_BUFFER_ACCESS_FLAG_READ,
                           iree_make_const_byte_span(bytes.data, bytes.size), 1,
                           allocator, &buffer));
  *out_value = iree_vm_buffer_variant_from_ptr_move(types, &buffer);
  return iree_ok_status();
}

// Source may retain a selection beyond preparation. Uploaded states already
// own their bytes. Built-in names acquire independently owned VM storage.
static iree_status_t loom_serve_speech_request_voice(
    const iree_vm_ref_types_t* types, const loom_serve_speech_voice_ids_t* ids,
    const loom_serve_speech_voice_captures_t* captures,
    iree_host_size_t ordinal, iree_allocator_t allocator,
    iree_vm_ref_t* out_value) {
  const loom_serve_speech_speaker_t* speaker =
      loom_serve_speech_voice_captures_at(captures, ordinal);
  if (speaker) {
    *out_value = iree_vm_buffer_ref_from_ptr_retained(types, speaker->state);
  } else {
    const iree_string_view_t id = ids->count
                                      ? loom_serve_speech_voice_id(ids, ordinal)
                                      : iree_string_view_empty();
    iree_vm_buffer_t* buffer = NULL;
    IREE_RETURN_IF_ERROR(iree_vm_buffer_clone(
        IREE_VM_BUFFER_ACCESS_FLAG_READ,
        iree_make_const_byte_span(id.data, id.size), 1, allocator, &buffer));
    *out_value = iree_vm_buffer_ref_from_ptr_move(types, &buffer);
  }
  return iree_ok_status();
}

iree_status_t loom_serve_speech_request_program_prepare(
    const loom_serve_speech_request_program_t* program,
    const loom_serve_speech_request_t* request,
    const loom_serve_speech_voice_captures_t* captures,
    iree_allocator_t allocator, iree_vm_buffer_t** out_state,
    iree_vm_buffer_t** out_payload, loom_serve_speech_speaker_t** out_speaker,
    iree_device_size_t* out_variable_length) {
  *out_state = *out_payload = NULL;
  *out_speaker = NULL;
  *out_variable_length = 0;
  const bool ordered = program->abi >= LOOM_SERVE_SPEECH_REQUEST_ABI_ORDERED;
  const iree_host_size_t count = request->voices.count;
  iree_vm_ref_t single = iree_vm_ref_null();
  iree_vm_ref_t* cells = &single;
  if (ordered && count > 1) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        allocator, count, sizeof(*cells), (void**)&cells));
  }
  const iree_vm_typed_span_t span = {.data = cells,
                                     .count = count,
                                     .access = IREE_VM_SPAN_ACCESS_READ,
                                     .ref_type = program->types->buffer};
  iree_vm_variant_t arguments[10] = {iree_vm_buffer_variant_from_ptr_borrowed(
      program->types, program->model_state)};
  iree_status_t status = loom_serve_speech_request_bytes(
      program->types, iree_string_builder_view(&request->input), allocator,
      &arguments[1]);
  iree_host_size_t argument_count = 2;
  if (ordered) {
    for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
      status = loom_serve_speech_request_voice(
          program->types, &request->voices, captures, i, allocator, &cells[i]);
    }
    arguments[argument_count++] = iree_vm_variant_from_i64((int64_t)count);
    arguments[argument_count++] = iree_vm_variant_from_span_borrowed(&span);
  } else if (iree_status_is_ok(status)) {
    status = loom_serve_speech_request_voice(program->types, &request->voices,
                                             captures, 0, allocator, &single);
    arguments[argument_count++] = iree_vm_variant_from_ref_move(&single);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_request_bytes(
        program->types, iree_string_builder_view(&request->instructions),
        allocator, &arguments[argument_count++]);
  }
  arguments[argument_count++] =
      iree_vm_variant_from_i64((int64_t)request->seed);
  arguments[argument_count++] = iree_vm_variant_from_f32(request->speed);
  if (program->abi != LOOM_SERVE_SPEECH_REQUEST_ABI_SINGLE) {
    const iree_string_view_t collections[] = {
        iree_string_builder_view(&request->references),
        iree_string_builder_view(&request->history)};
    for (iree_host_size_t i = 0;
         i < IREE_ARRAYSIZE(collections) && iree_status_is_ok(status); ++i) {
      status = loom_serve_speech_request_bytes(program->types, collections[i],
                                               allocator,
                                               &arguments[argument_count++]);
    }
    arguments[argument_count++] =
        iree_vm_variant_from_i32(request->return_take);
  }
  const bool variable = program->abi == LOOM_SERVE_SPEECH_REQUEST_ABI_CONTEXT;
  iree_vm_variant_t results[4] = {0};
  if (iree_status_is_ok(status)) {
    status = iree_vm_invoke(program->invocation, program->prepare,
                            (iree_vm_variant_span_t){arguments, argument_count},
                            (iree_vm_variant_span_t){results, variable  ? 4u
                                                              : ordered ? 3u
                                                                        : 2u});
  }
  if (variable && iree_status_is_ok(status)) {
    int64_t length = 0;
    status = iree_vm_i64_from_variant(results[3], &length);
    if (iree_status_is_ok(status)) {
      if ((uint64_t)length > program->variable_capacity) {
        status =
            iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                             "request needs %" PRId64
                             " variable state bytes; package limit is %" PRIu64,
                             length, (uint64_t)program->variable_capacity);
      } else {
        *out_variable_length = (iree_device_size_t)length;
      }
    }
  }
  int64_t checkpoint =
      program->abi == LOOM_SERVE_SPEECH_REQUEST_ABI_TAKES && captures->count
          ? 0
          : -1;
  if (ordered && iree_status_is_ok(status)) {
    status = iree_vm_i64_from_variant(results[2], &checkpoint);
    if (iree_status_is_ok(status) && checkpoint != -1 &&
        (uint64_t)checkpoint >= captures->count) {
      status =
          iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                           "speech prepare_request selected checkpoint %" PRId64
                           " from %zu registered voices",
                           checkpoint, captures->count);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(program->types, &results[0],
                                                  out_state);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(program->types, &results[1],
                                                  out_payload);
    if (!iree_status_is_ok(status)) {
      iree_vm_buffer_release(*out_state);
      *out_state = NULL;
    }
  }
  if (iree_status_is_ok(status) && checkpoint >= 0) {
    *out_speaker = loom_serve_speech_voice_captures_at(
        captures, (iree_host_size_t)checkpoint);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  if (ordered) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      iree_vm_ref_reset(&cells[i]);
    }
    if (count > 1) {
      iree_allocator_free(allocator, cells);
    }
  }
  return status;
}
