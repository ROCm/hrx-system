// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <string.h>

#include "loom/runtime/program/input.h"
#include "loom/serve/service/text/chat.h"

bool loom_serve_text_chat_completion_is_prefix(
    const loom_serve_text_chat_completion_t* completion,
    const loom_serve_text_chat_t* chat) {
  if ((completion->input_controls == NULL) != (chat->input_controls == NULL)) {
    return false;
  }
  if (completion->input_controls) {
    const iree_host_size_t prefix =
        iree_vm_buffer_length(completion->input_controls);
    const iree_host_size_t length = iree_vm_buffer_length(chat->input_controls);
    const uint8_t* data = iree_vm_buffer_const_data(chat->input_controls);
    if (prefix > length ||
        (prefix && memcmp(iree_vm_buffer_const_data(completion->input_controls),
                          data, prefix))) {
      return false;
    }
    // Identical tables through the last saved control are insufficient if
    // another control now starts within the transcript's literal tail.
    if (prefix < length && iree_unaligned_load_le_u32(data + prefix + 4) <
                               completion->transcript.size) {
      return false;
    }
  }
  return iree_string_view_starts_with(iree_string_builder_view(&chat->prompt),
                                      completion->transcript) &&
         loom_serve_text_chat_media_identity_matches_transcript(
             &completion->media, chat, completion->transcript.size);
}

// A source encoder may translate its copy into token positions in place.
// A count retry and a future checkpoint still need the original byte ranges.
static iree_status_t loom_serve_text_chat_copy_input_controls(
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_chat_completion_t* checkpoint,
    iree_allocator_t host_allocator, iree_vm_buffer_t** out_controls) {
  const uint8_t* bytes = iree_vm_buffer_const_data(chat->input_controls);
  iree_host_size_t length = iree_vm_buffer_length(chat->input_controls);
  if (checkpoint && length) {
    const iree_host_size_t prefix =
        iree_vm_buffer_length(checkpoint->input_controls);
    bytes += prefix;
    length -= prefix;
  }
  IREE_RETURN_IF_ERROR(iree_vm_buffer_clone(
      IREE_VM_BUFFER_ACCESS_FLAG_READ | IREE_VM_BUFFER_ACCESS_FLAG_WRITE,
      iree_make_const_byte_span(bytes, length), 4, host_allocator,
      out_controls));
  if (checkpoint) {
    // The prefix check proved each remaining u32 start is >= this offset.
    const uint32_t offset = (uint32_t)checkpoint->transcript.size;
    uint8_t* data = iree_vm_buffer_data(*out_controls);
    for (iree_host_size_t i = 0; i < length;
         i += LOOM_RUNTIME_INPUT_MARKER_SIZE) {
      const uint32_t start = iree_unaligned_load_le_u32(data + i + 4);
      iree_unaligned_store_le_u32(data + i + 4, start - offset);
    }
  }
  return iree_ok_status();
}

// The returned buffers borrow references in |results|. Resetting the results
// releases them before another call on the same source invocation.
static iree_status_t loom_serve_text_chat_invoke_input(
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_chat_completion_t* checkpoint,
    iree_allocator_t host_allocator, iree_vm_buffer_t* input,
    iree_vm_buffer_t* media_plan, iree_host_size_t marker_count,
    loom_serve_text_chat_input_format_t format,
    loom_serve_text_chat_boundary_t boundary, int64_t capacity,
    iree_vm_variant_span_t results, iree_vm_buffer_t** out_tokens,
    int64_t* out_count, iree_vm_buffer_t** out_spans, bool* out_explained) {
  const loom_serve_text_chat_policy_t* policy = chat->policy;
  iree_vm_variant_t arguments[7] = {
      iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, input),
      iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, media_plan),
      iree_vm_variant_from_i64((int64_t)marker_count),
      iree_vm_variant_from_i32(format),
      iree_vm_variant_from_i32(boundary),
      iree_vm_variant_from_i64(capacity)};
  iree_host_size_t argument_count = 6;
  iree_vm_buffer_t* controls = NULL;
  if (policy->has_input_controls) {
    if (chat->input_controls) {
      IREE_RETURN_IF_ERROR(loom_serve_text_chat_copy_input_controls(
          chat, checkpoint, host_allocator, &controls));
    }
    arguments[argument_count++] =
        iree_vm_buffer_variant_from_ptr_borrowed(&policy->types, controls);
  }
  iree_status_t status = loom_runtime_input_invoke(
      policy->input_module, policy->invocation, policy->prepare_input,
      iree_vm_variant_span_from_ptr(arguments, argument_count), results,
      out_explained);
  iree_vm_buffer_release(controls);
  IREE_RETURN_IF_ERROR(status);
  IREE_RETURN_IF_ERROR(iree_vm_buffer_ptr_from_variant_borrowed(
      &policy->types, results.data[0], out_tokens));
  IREE_RETURN_IF_ERROR(iree_vm_i64_from_variant(results.data[1], out_count));
  return iree_vm_buffer_ptr_from_variant_borrowed(&policy->types,
                                                  results.data[2], out_spans);
}

iree_status_t loom_serve_text_chat_prepare_input(
    const loom_serve_text_chat_t* chat,
    const loom_serve_text_chat_completion_t* checkpoint,
    loom_serve_text_chat_input_format_t format,
    loom_serve_text_chat_boundary_t boundary, iree_host_size_t capacity,
    iree_allocator_t host_allocator, iree_vm_buffer_t** out_tokens,
    iree_host_size_t* out_count, loom_serve_text_media_span_t** out_media_spans,
    iree_host_size_t* out_media_span_count, bool* out_explained) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_explained = false;
  if (out_tokens) {
    *out_tokens = NULL;
  }
  *out_count = 0;
  *out_media_spans = NULL;
  *out_media_span_count = 0;
  if (checkpoint &&
      (!checkpoint->reusable ||
       !loom_serve_text_chat_completion_is_prefix(checkpoint, chat))) {
    *out_explained = true;
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "request history does not extend the named checkpoint"));
  }
  const iree_host_size_t input_shift = checkpoint ? 1 : 0;
  const iree_host_size_t prompt_offset =
      checkpoint ? checkpoint->transcript.size : 0;
  const iree_string_view_t prompt = iree_string_builder_view(&chat->prompt);
  const iree_string_view_t text =
      iree_string_view_substr(prompt, prompt_offset, IREE_HOST_SIZE_MAX);
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, text.size);
  iree_vm_buffer_t* media_plan = NULL;
  iree_host_size_t marker_count = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, loom_serve_text_media_build_input_plan(
              chat, prompt_offset, host_allocator, &media_plan, &marker_count));
  iree_vm_buffer_t* input = NULL;
  iree_status_t status = iree_vm_buffer_wrap(
      IREE_VM_BUFFER_ACCESS_FLAG_READ,
      iree_make_byte_span((void*)text.data, text.size),
      iree_vm_buffer_release_callback_null(), host_allocator, &input);
  iree_vm_variant_t results[3] = {0};
  iree_vm_buffer_t* output = NULL;
  iree_vm_buffer_t* media_spans = NULL;
  int64_t count = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_chat_invoke_input(
        chat, checkpoint, host_allocator, input, media_plan, marker_count,
        format, boundary, capacity, iree_vm_variant_span_from_array(results),
        &output, &count, &media_spans, out_explained);
  }
  int64_t minimum_count = 0;
  if (iree_status_is_ok(status) && count > 0 && (uint64_t)count > capacity &&
      output && !iree_vm_buffer_length(output) && media_spans &&
      !iree_vm_buffer_length(media_spans)) {
    if (out_tokens) {
      *out_explained = true;
      status =
          iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                           "input exceeds the available context size of "
                           "%zu tokens; compact history or shorten the prompt",
                           capacity);
    } else {
      minimum_count = count;
      iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
      status = loom_serve_text_chat_invoke_input(
          chat, checkpoint, host_allocator, input, media_plan, marker_count,
          format, boundary, -1, iree_vm_variant_span_from_array(results),
          &output, &count, &media_spans, out_explained);
    }
  }
  if (iree_status_is_ok(status) &&
      (!output || !media_spans || count < minimum_count ||
       (minimum_count ? iree_vm_buffer_length(output) != 0
                      : (uint64_t)count > capacity) ||
       (uint64_t)count > SIZE_MAX / sizeof(int32_t) - input_shift)) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "source input returned invalid token storage");
  }
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status) && !minimum_count) {
    status =
        iree_vm_buffer_map_read(output, 0, count * sizeof(int32_t), &bytes);
  }
  iree_const_byte_span_t span_bytes = iree_const_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_read(
        media_spans, 0, iree_vm_buffer_length(media_spans), &span_bytes);
  }
  loom_serve_text_media_span_t* parsed_spans = NULL;
  iree_host_size_t parsed_span_count = 0;
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_media_parse_spans(
        chat, chat->projections.count - marker_count, span_bytes,
        (iree_host_size_t)count, input_shift, host_allocator, &parsed_spans,
        &parsed_span_count);
  }
  iree_vm_buffer_t* tokens = NULL;
  if (iree_status_is_ok(status) && out_tokens) {
    status = iree_vm_buffer_create(
        ((iree_host_size_t)count + input_shift) * sizeof(int32_t),
        iree_alignof(int32_t), host_allocator, &tokens);
  }
  if (iree_status_is_ok(status)) {
    if (tokens) {
      int32_t* token_values = iree_vm_buffer_data(tokens);
      for (iree_host_size_t i = 0; i < (iree_host_size_t)count; ++i) {
        token_values[input_shift + i] =
            (int32_t)iree_unaligned_load_le_u32(bytes.data + i * 4);
      }
      *out_tokens = tokens;
    }
    *out_count = (iree_host_size_t)count;
    *out_media_spans = parsed_spans;
    *out_media_span_count = parsed_span_count;
  } else {
    iree_vm_buffer_release(tokens);
    iree_allocator_free(host_allocator, parsed_spans);
  }
  iree_vm_variant_span_reset(iree_vm_variant_span_from_array(results));
  iree_vm_buffer_release(input);
  iree_vm_buffer_release(media_plan);
  IREE_RETURN_AND_END_ZONE(z0, status);
}
