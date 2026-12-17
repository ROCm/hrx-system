// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Decoder Base Implementation
//===----------------------------------------------------------------------===//

void iree_tokenizer_decoder_initialize(
    iree_tokenizer_decoder_t* decoder,
    const iree_tokenizer_decoder_vtable_t* vtable, iree_host_size_t state_size,
    iree_tokenizer_decoder_capability_t capabilities) {
  decoder->vtable = vtable;
  decoder->state_size = state_size;
  decoder->capabilities = capabilities;
  // One cache line covers literal lookahead and a complete UTF-8 scalar.
  decoder->input_capacity = 64;
}

void iree_tokenizer_decoder_free(iree_tokenizer_decoder_t* decoder) {
  if (!decoder) {
    return;
  }
  decoder->vtable->destroy(decoder);
}

iree_status_t iree_tokenizer_decoder_process_strings(
    iree_tokenizer_decoder_state_t* state,
    iree_tokenizer_string_list_t token_strings,
    iree_mutable_string_view_t output, iree_host_size_t* out_strings_consumed,
    iree_host_size_t* out_bytes_written) {
  *out_strings_consumed = 0;
  *out_bytes_written = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    bool has_token = *out_strings_consumed < token_strings.count;
    iree_string_view_t input = iree_string_view_empty();
    if (has_token) {
      input = token_strings.values[*out_strings_consumed];
      if (state->token_offset) {
        input.data += state->token_offset;
        input.size -= state->token_offset;
      }
    }
    iree_tokenizer_decoder_step_t step = {0};
    status = state->decoder->vtable->state_step(
        state, input,
        has_token ? IREE_TOKENIZER_DECODER_END_STRING
                  : IREE_TOKENIZER_DECODER_CONTINUE,
        output, &step);
    if (step.consumed_end) {
      ++*out_strings_consumed;
      state->token_offset = 0;
    } else {
      state->token_offset += step.consumed;
    }
    if (step.written) {
      output.data += step.written;
      output.size -= step.written;
      *out_bytes_written += step.written;
    }
    if (!step.consumed && !step.written && !step.consumed_end &&
        !step.emitted_end) {
      break;
    }
  }
  return status;
}

iree_status_t iree_tokenizer_decoder_finalize_strings(
    iree_tokenizer_decoder_state_t* state, iree_mutable_string_view_t output,
    iree_host_size_t* out_written) {
  *out_written = 0;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    iree_tokenizer_decoder_step_t step = {0};
    status = state->decoder->vtable->state_step(
        state, iree_string_view_empty(), IREE_TOKENIZER_DECODER_END_STREAM,
        output, &step);
    if (step.written) {
      output.data += step.written;
      output.size -= step.written;
      *out_written += step.written;
    }
    if (step.consumed_end || !step.emitted_end) {
      break;
    }
  }
  return status;
}

iree_status_t iree_tokenizer_decoder_copy_fragment(
    iree_tokenizer_decoder_state_t* state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_host_size_t count =
      iree_min(input.size - step->consumed, output.size - step->written);
  if (count) {
    memmove(output.data + step->written, input.data + step->consumed, count);
    step->consumed += count;
    step->written += count;
  }
  step->consumed_end = step->consumed == input.size &&
                       boundary != IREE_TOKENIZER_DECODER_CONTINUE;
  step->emitted_end =
      step->consumed_end && boundary == IREE_TOKENIZER_DECODER_END_STRING;
  return iree_ok_status();
}
