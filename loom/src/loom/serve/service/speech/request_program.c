// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/request_program.h"

#include "loom/runtime/program/input.h"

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
    const iree_vm_ref_types_t* types,
    const loom_serve_speech_request_t* request,
    const loom_serve_speech_voice_captures_t* captures,
    iree_host_size_t ordinal, iree_allocator_t allocator,
    iree_vm_ref_t* out_value) {
  const loom_serve_speech_speaker_t* speaker =
      loom_serve_speech_voice_captures_at(captures, ordinal);
  if (speaker) {
    *out_value = iree_vm_buffer_ref_from_ptr_retained(types, speaker->state);
  } else {
    const iree_string_view_t id =
        loom_serve_speech_voice_count(request)
            ? loom_serve_speech_voice_id(request, ordinal)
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
    const loom_serve_speech_control_t* control,
    const loom_serve_speech_request_t* request,
    const loom_serve_speech_voice_captures_t* captures,
    iree_allocator_t allocator, iree_vm_buffer_t** out_state,
    iree_vm_buffer_t** out_payload, loom_serve_speech_speaker_t** out_speaker,
    iree_device_size_t* out_variable_length,
    loom_service_input_rejection_t* out_rejection) {
  *out_rejection = (loom_service_input_rejection_t){0};
  *out_state = *out_payload = NULL;
  *out_speaker = NULL;
  *out_variable_length = 0;
  const bool speech3 = control->version == 3;
  const iree_host_size_t count = loom_serve_speech_voice_count(request);
  iree_vm_ref_t single = iree_vm_ref_null();
  iree_vm_ref_t* cells = &single;
  if (speech3 && count > 1) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        allocator, count, sizeof(*cells), (void**)&cells));
  }
  const iree_vm_typed_span_t span = {.data = cells,
                                     .count = count,
                                     .access = IREE_VM_SPAN_ACCESS_READ,
                                     .ref_type = control->vm_types.buffer};
  iree_vm_variant_t arguments[10] = {iree_vm_buffer_variant_from_ptr_borrowed(
      &control->vm_types, control->state)};
  iree_status_t status = loom_serve_speech_request_bytes(
      &control->vm_types, iree_string_builder_view(&request->input), allocator,
      &arguments[1]);
  iree_host_size_t argument_count = 2;
  if (speech3) {
    for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
      status = loom_serve_speech_request_voice(
          &control->vm_types, request, captures, i, allocator, &cells[i]);
    }
    arguments[argument_count++] = iree_vm_variant_from_i64((int64_t)count);
    arguments[argument_count++] = iree_vm_variant_from_span_borrowed(&span);
  } else if (iree_status_is_ok(status)) {
    status = loom_serve_speech_request_voice(&control->vm_types, request,
                                             captures, 0, allocator, &single);
    arguments[argument_count++] = iree_vm_variant_from_ref_move(&single);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_speech_request_bytes(
        &control->vm_types, iree_string_builder_view(&request->instructions),
        allocator, &arguments[argument_count++]);
  }
  arguments[argument_count++] =
      iree_vm_variant_from_i64((int64_t)request->seed);
  arguments[argument_count++] = iree_vm_variant_from_f32(request->speed);
  if (speech3) {
    const iree_string_view_t collections[] = {
        iree_string_builder_view(&request->references),
        iree_string_builder_view(&request->history)};
    for (iree_host_size_t i = 0;
         i < IREE_ARRAYSIZE(collections) && iree_status_is_ok(status); ++i) {
      status = loom_serve_speech_request_bytes(&control->vm_types,
                                               collections[i], allocator,
                                               &arguments[argument_count++]);
    }
    arguments[argument_count++] =
        iree_vm_variant_from_i32(request->return_take);
  }
  iree_vm_variant_t results[4] = {0};
  bool rejected = false;
  if (iree_status_is_ok(status)) {
    status = loom_runtime_input_invoke(
        control->input_module,
        loom_runtime_program_invocation(control->program),
        control->prepare_request,
        (iree_vm_variant_span_t){arguments, argument_count},
        (iree_vm_variant_span_t){results, speech3 ? 4u : 2u},
        &out_rejection->has_explanation);
    rejected = iree_status_is_invalid_argument(status);
  }
  if (speech3 && iree_status_is_ok(status)) {
    int64_t length = 0;
    status = iree_vm_i64_from_variant(results[3], &length);
    if (iree_status_is_ok(status)) {
      if ((uint64_t)length > control->variable_capacity) {
        status =
            iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                             "request needs %" PRId64
                             " variable state bytes; package limit is %" PRIu64,
                             length, (uint64_t)control->variable_capacity);
      } else {
        *out_variable_length = (iree_device_size_t)length;
      }
    }
  }
  int64_t checkpoint = -1;
  if (speech3 && iree_status_is_ok(status)) {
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
    status = iree_vm_buffer_ptr_from_variant_move(&control->vm_types,
                                                  &results[0], out_state);
  }
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&control->vm_types,
                                                  &results[1], out_payload);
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
  if (speech3) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      iree_vm_ref_reset(&cells[i]);
    }
    if (count > 1) {
      iree_allocator_free(allocator, cells);
    }
  }
  if (rejected) {
    out_rejection->status = status;
    return iree_ok_status();
  }
  return status;
}

iree_status_t loom_serve_speech_request_program_take(
    const loom_serve_speech_control_t* control, iree_vm_buffer_t* state,
    iree_vm_buffer_t** out_storage, iree_const_byte_span_t* out_take) {
  *out_storage = NULL;
  *out_take = iree_const_byte_span_empty();
  iree_vm_variant_t arguments[] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&control->vm_types,
                                               control->state),
      iree_vm_buffer_variant_from_ptr_borrowed(&control->vm_types, state)};
  iree_vm_variant_t result = {0};
  iree_status_t status =
      loom_runtime_program_invoke(control->program, control->take,
                                  iree_vm_variant_span_from_array(arguments),
                                  (iree_vm_variant_span_t){&result, 1});
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_ptr_from_variant_move(&control->vm_types, &result,
                                                  out_storage);
  }
  iree_vm_variant_span_reset((iree_vm_variant_span_t){&result, 1});
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
  IREE_RETURN_IF_ERROR(status);
  const iree_host_size_t size =
      *out_storage ? iree_vm_buffer_length(*out_storage) : 0;
  if (!size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "source returned an empty take");
  }
  return iree_vm_buffer_map_read(*out_storage, 0, size, out_take);
}
