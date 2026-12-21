// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/input.h"

#include <string.h>

#include "iree/base/internal/unicode.h"
#include "iree/tokenizer/vocab/vocab.h"
#include "iree/vm/buffer.h"
#include "iree/vm/reflection.h"

typedef struct loom_runtime_input_module_t {
  // Native module prefix.
  iree_vm_module_t base;
  // Descriptor borrowing the module-owned reference type.
  iree_vm_module_descriptor_t descriptor;
  // Allocator owning the module and per-call tokenizer scratch.
  iree_allocator_t host_allocator;
  // Canonical buffer type, borrowed from the VM environment.
  iree_vm_ref_types_t types;
  // Optional immutable tokenizer, borrowed from the model owner.
  const iree_tokenizer_t* tokenizer;
  // Explanation permission borrowed during one synchronous policy invocation.
  bool* explained;
} loom_runtime_input_module_t;

enum loom_runtime_input_function_ordinal_e {
  INPUT_FUNCTION_ENCODE = 0,
  INPUT_FUNCTION_LOOKUP = 1,
  INPUT_FUNCTION_REQUIRE = 2,
  INPUT_FUNCTION_DECODE = 3,
  INPUT_FUNCTION_ENCODE_MARKED = 4,
  INPUT_FUNCTION_BUFFER_AT = 5,
  INPUT_FUNCTION_ENCODE_PROMPT = 6,
};

typedef struct loom_runtime_input_markers_t {
  // Unresolved records, borrowed from the caller's mutable VM buffer.
  iree_byte_span_t remaining;
  // Consecutive raw emissions joined across output capacity boundaries.
  iree_tokenizer_raw_token_run_t run;
} loom_runtime_input_markers_t;

// The VM table is updated in place and must be disjoint from its input.
static iree_status_t loom_runtime_input_map_markers(
    const iree_vm_call_packet_t* call, iree_string_view_t text,
    iree_byte_span_t* out_bytes) {
  iree_vm_ref_t argument = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(call, 1, &argument);
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)argument.object;
  if (!buffer) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "input marker buffer must not be null");
  }
  iree_byte_span_t bytes;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_write(
      buffer, 0, iree_vm_buffer_length(buffer), &bytes));
  if (!iree_any_bit_set(iree_vm_buffer_access(buffer),
                        IREE_VM_BUFFER_ACCESS_FLAG_READ)) {
    return iree_make_status(IREE_STATUS_PERMISSION_DENIED,
                            "input markers require read and write access");
  }
  if (bytes.data_length && text.size &&
      (uintptr_t)bytes.data < (uintptr_t)(text.data + text.size) &&
      (uintptr_t)text.data < (uintptr_t)(bytes.data + bytes.data_length)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "input markers overlap the text being encoded");
  }
  *out_bytes = bytes;
  return iree_ok_status();
}

// Validate the entire table before writing to it. The total marked bytes
// and largest gap size the initial ID and transform buffers, respectively.
static iree_status_t loom_runtime_input_scan_markers(
    iree_string_view_t text, iree_const_byte_span_t bytes, bool controls,
    iree_host_size_t* out_marked_bytes, iree_host_size_t* out_largest_gap) {
  if (bytes.data_length % LOOM_RUNTIME_INPUT_MARKER_SIZE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "input markers must be whole u32 triples");
  }
  iree_host_size_t end = 0;
  iree_host_size_t marked_bytes = 0;
  iree_host_size_t largest_gap = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < bytes.data_length;
       i += LOOM_RUNTIME_INPUT_MARKER_SIZE) {
    iree_host_size_t start = iree_unaligned_load_le_u32(bytes.data + i + 4);
    iree_host_size_t length = iree_unaligned_load_le_u32(bytes.data + i + 8);
    if (start < end || start > text.size || !length ||
        length > text.size - start) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "input marker %" PRIhsz
                                " must be a nonempty, ordered range within "
                                "the text starting at or after byte %" PRIhsz,
                                i / LOOM_RUNTIME_INPUT_MARKER_SIZE, end);
      break;
    }
    largest_gap = iree_max(largest_gap, start - end);
    marked_bytes += length;
    end = start + length;
    if (controls && ((text.data[start] & 0xC0) == 0x80 ||
                     (end < text.size && (text.data[end] & 0xC0) == 0x80))) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "prompt control at byte %" PRIhsz " splits a UTF-8 character", start);
      break;
    }
  }
  *out_marked_bytes = marked_bytes;
  *out_largest_gap = iree_max(largest_gap, text.size - end);
  return status;
}

iree_status_t loom_runtime_input_validate_controls(
    iree_string_view_t text, iree_const_byte_span_t controls) {
  iree_host_size_t marked_bytes, largest_gap;
  return loom_runtime_input_scan_markers(text, controls, true, &marked_bytes,
                                         &largest_gap);
}

static void loom_runtime_input_resolve_marker(
    loom_runtime_input_markers_t* markers, uint32_t start, uint32_t length) {
  iree_unaligned_store_le_u32(markers->remaining.data + 4, start);
  iree_unaligned_store_le_u32(markers->remaining.data + 8, length);
  markers->remaining.data += LOOM_RUNTIME_INPUT_MARKER_SIZE;
  markers->remaining.data_length -= LOOM_RUNTIME_INPUT_MARKER_SIZE;
}

// Each source range must fit inside a contiguous run of one raw token.
// Multiple ranges can select different portions of the same run.
static void loom_runtime_input_observe_tokens(
    void* user_data, const iree_tokenizer_raw_token_run_t* emitted) {
  loom_runtime_input_markers_t* markers = user_data;
  if (!markers->remaining.data_length) {
    return;
  }
  iree_tokenizer_raw_token_run_t* run = &markers->run;
  if (run->id == emitted->id && run->byte_length == emitted->byte_length &&
      run->byte_offset + run->count * run->byte_length ==
          emitted->byte_offset &&
      run->token_offset + run->count == emitted->token_offset) {
    run->count += emitted->count;
  } else {
    *run = *emitted;
  }
  const uint64_t end = run->byte_offset + run->count * run->byte_length;
  while (markers->remaining.data_length) {
    uint64_t start = iree_unaligned_load_le_u32(markers->remaining.data + 4);
    uint32_t length = iree_unaligned_load_le_u32(markers->remaining.data + 8);
    if (start + length > end) {
      break;
    }
    if (start < run->byte_offset ||
        (start - run->byte_offset) % run->byte_length ||
        length % run->byte_length) {
      loom_runtime_input_resolve_marker(markers, 0, 0);
    } else {
      uint64_t first =
          run->token_offset + (start - run->byte_offset) / run->byte_length;
      loom_runtime_input_resolve_marker(markers, (uint32_t)first,
                                        length / run->byte_length);
    }
  }
}

// Pulls up to capacity IDs, retaining the unconsumed UTF-8 suffix for the
// next pull. Finalization may span more than one destination.
static iree_status_t loom_runtime_input_pull(
    iree_tokenizer_encode_state_t* state, iree_string_view_t* text,
    iree_host_size_t capacity, int32_t* out_tokens,
    iree_host_size_t* out_count) {
  iree_status_t status = iree_ok_status();
  iree_host_size_t count = 0;
  while (iree_status_is_ok(status) && text->size && count < capacity) {
    iree_host_size_t consumed = 0;
    iree_host_size_t produced = 0;
    status = iree_tokenizer_encode_state_feed(
        state, *text,
        iree_tokenizer_make_token_output(out_tokens + count, NULL, NULL,
                                         capacity - count),
        &consumed, &produced);
    *text = iree_string_view_substr(*text, consumed, IREE_STRING_VIEW_NPOS);
    count += produced;
  }
  if (iree_status_is_ok(status) && count < capacity) {
    iree_host_size_t produced = 0;
    status = iree_tokenizer_encode_state_finalize(
        state,
        iree_tokenizer_make_token_output(out_tokens + count, NULL, NULL,
                                         capacity - count),
        &produced);
    count += produced;
  }
  *out_count = count;
  return status;
}

// Pull the complete encoding into reusable ID storage, including any prefix
// and suffix tokens selected by the source's postprocessor flags.
static iree_status_t loom_runtime_input_measure(
    iree_tokenizer_encode_state_t* state, iree_string_view_t text,
    iree_host_size_t* inout_count) {
  int32_t tokens[256];
  iree_host_size_t count = *inout_count;
  iree_host_size_t produced = 0;
  iree_status_t status = iree_ok_status();
  do {
    status = loom_runtime_input_pull(state, &text, IREE_ARRAYSIZE(tokens),
                                     tokens, &produced);
    if (iree_status_is_ok(status) &&
        !iree_host_size_checked_add(count, produced, &count)) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "prompt token count overflow");
    }
  } while (iree_status_is_ok(status) &&
           (produced == IREE_ARRAYSIZE(tokens) ||
            iree_tokenizer_encode_state_has_pending(state)));
  *inout_count = count;
  return status;
}

// Only called when another ID fits within the limit but the short buffer is
// full. The limit fits in bytes, so doubling the current slot count fits too.
static iree_status_t loom_runtime_input_grow(iree_vm_buffer_t** output,
                                             iree_host_size_t limit,
                                             iree_allocator_t allocator) {
  iree_host_size_t bytes = iree_vm_buffer_length(*output);
  iree_host_size_t slots = iree_min(2 * (bytes / sizeof(int32_t)), limit);
  iree_vm_buffer_t* larger = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
      slots * sizeof(int32_t), iree_alignof(int32_t), allocator, &larger));
  memcpy(iree_vm_buffer_data(larger), iree_vm_buffer_data(*output), bytes);
  iree_vm_buffer_release(*output);
  *output = larger;
  return iree_ok_status();
}

// Write directly into the result. Normalization can expand even a single
// codepoint beyond the byte-based estimate. If the buffer fills, pull one
// more ID before growing so an exact fit never requires another allocation.
static iree_status_t loom_runtime_input_collect(
    iree_tokenizer_encode_state_t* state, iree_string_view_t text,
    uint64_t capacity, iree_allocator_t allocator, iree_vm_buffer_t** output,
    iree_host_size_t* inout_count) {
  if (capacity == UINT64_MAX) {
    return loom_runtime_input_measure(state, text, inout_count);
  }
  const iree_host_size_t limit = (iree_host_size_t)capacity;
  iree_host_size_t slots = iree_vm_buffer_length(*output) / sizeof(int32_t);
  int32_t* ids = iree_vm_buffer_data(*output);
  iree_host_size_t count = *inout_count;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && count < limit) {
    iree_host_size_t produced = 0;
    status = loom_runtime_input_pull(state, &text, slots - count, ids + count,
                                     &produced);
    count += produced;
    if (!iree_status_is_ok(status) || count < slots || count == limit) {
      break;
    }
    int32_t next = 0;
    status = loom_runtime_input_pull(state, &text, 1, &next, &produced);
    if (!iree_status_is_ok(status) || !produced) {
      break;
    }

    status = loom_runtime_input_grow(output, limit, allocator);
    if (!iree_status_is_ok(status)) {
      break;
    }
    slots = iree_vm_buffer_length(*output) / sizeof(int32_t);
    ids = iree_vm_buffer_data(*output);
    ids[count++] = next;
  }
  *inout_count = count;
  return status;
}

// Each gap is an independent literal input. A range contributes one exact
// vocabulary ID even if the tokenizer would otherwise normalize its spelling
// or strip neighboring whitespace.
static iree_status_t loom_runtime_input_encode_prompt(
    loom_runtime_input_module_t* module, iree_tokenizer_encode_state_t* state,
    iree_string_view_t text, uint64_t capacity,
    loom_runtime_input_markers_t* markers, iree_vm_buffer_t** output,
    iree_host_size_t* out_count) {
  const bool measuring = capacity == UINT64_MAX;
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(module->tokenizer);
  iree_host_size_t count = 0;
  iree_host_size_t position = 0;
  bool started = false;
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status)) {
    const bool control = markers->remaining.data_length != 0;
    iree_host_size_t start =
        control ? iree_unaligned_load_le_u32(markers->remaining.data + 4)
                : text.size;
    if (position < start && count < capacity) {
      if (started) {
        status = iree_tokenizer_encode_state_reset(
            state, IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START |
                       IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      started = true;
      iree_string_view_t gap =
          iree_string_view_substr(text, position, start - position);
      status = loom_runtime_input_collect(
          state, gap, capacity, module->host_allocator, output, &count);
    }
    if (!iree_status_is_ok(status) || !control) {
      break;
    }
    iree_host_size_t length =
        iree_unaligned_load_le_u32(markers->remaining.data + 8);
    position = start + length;
    const int32_t id = iree_tokenizer_vocab_lookup(
        vocab, iree_string_view_substr(text, start, length));
    if (id < 0) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "prompt control at byte %" PRIhsz " has no vocabulary ID", start);
      break;
    }
    if (count == capacity) {
      loom_runtime_input_resolve_marker(markers, 0, 0);
      continue;
    }
    if (count >= UINT32_MAX) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "marked token positions exceed u32");
      break;
    }
    if (!measuring) {
      if (count == iree_vm_buffer_length(*output) / sizeof(int32_t)) {
        status = loom_runtime_input_grow(output, (iree_host_size_t)capacity,
                                         module->host_allocator);
        if (!iree_status_is_ok(status)) {
          break;
        }
      }
      ((int32_t*)iree_vm_buffer_data(*output))[count] = id;
    }
    loom_runtime_input_resolve_marker(markers, (uint32_t)count, 1);
    ++count;
  }
  *out_count = count;
  return status;
}

// With a complete byte alphabet, collecting IDs can start with the same
// window as counting them. Either call may grow it for indivisible segments.
static iree_host_size_t loom_runtime_input_transform_size(
    const iree_tokenizer_t* tokenizer, iree_host_size_t largest_gap,
    iree_host_size_t result_bytes,
    iree_tokenizer_special_token_flags_t match_flags) {
  if (result_bytes &&
      iree_any_bit_set(match_flags, IREE_TOKENIZER_SPECIAL_TOKEN_FLAG_LSTRIP)) {
    // Even one left-stripping token may need to retain every preceding space.
    return iree_tokenizer_transform_buffer_oneshot_size(largest_gap);
  }
  const iree_host_size_t streaming =
      iree_tokenizer_transform_buffer_recommended_size(largest_gap);
  if (!result_bytes ||
      iree_tokenizer_vocab_has_byte_alphabet(iree_tokenizer_vocab(tokenizer))) {
    return streaming;
  }
  // A sparse model can merge across arbitrarily many omitted bytes. Reserve
  // the ordinary span, estimated at four bytes per requested ID for prefixes.
  const iree_host_size_t prefix = iree_tokenizer_transform_buffer_oneshot_size(
      iree_min(largest_gap, result_bytes));
  return prefix ? iree_max(prefix, streaming) : 0;
}

// Both a bounded prefix and a complete measurement use the same stream,
// including the source positions of raw tokens deferred across pulls.
static iree_status_t loom_runtime_input_encode(
    loom_runtime_input_module_t* module, iree_string_view_t text,
    iree_tokenizer_encode_flags_t flags, uint64_t capacity,
    iree_host_size_t transform_size, bool prompt,
    loom_runtime_input_markers_t* markers, iree_vm_buffer_t** output,
    iree_host_size_t* out_count) {
  iree_host_size_t state_size = 0;
  IREE_RETURN_IF_ERROR(iree_tokenizer_encode_state_calculate_size(
      module->tokenizer, &state_size));
  if (!transform_size || state_size > SIZE_MAX - transform_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "prompt tokenizer storage size overflow");
  }
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
      module->host_allocator, state_size + transform_size, (void**)&storage));
  iree_tokenizer_encode_state_t* state = NULL;
  iree_status_t status = iree_tokenizer_encode_state_initialize(
      module->tokenizer, iree_make_byte_span(storage, state_size),
      iree_make_byte_span(storage + state_size, transform_size),
      iree_tokenizer_offset_run_list_empty(),
      IREE_TOKENIZER_ENCODE_FLAG_AT_INPUT_START | flags, module->host_allocator,
      &state);
  if (iree_status_is_ok(status)) {
    if (prompt) {
      status = loom_runtime_input_encode_prompt(module, state, text, capacity,
                                                markers, output, out_count);
    } else {
      if (markers->remaining.data_length) {
        iree_tokenizer_encode_state_observe_raw_tokens(
            state, loom_runtime_input_observe_tokens, markers);
      }
      status = loom_runtime_input_collect(
          state, text, capacity, module->host_allocator, output, out_count);
    }
    iree_tokenizer_encode_state_deinitialize(state);
  }
  iree_allocator_free(module->host_allocator, storage);
  return status;
}

static iree_status_t loom_runtime_input_decode(
    loom_runtime_input_module_t* module, const iree_vm_call_packet_t* call,
    iree_const_byte_span_t bytes) {
  const iree_tokenizer_decode_flags_t flags =
      (iree_tokenizer_decode_flags_t)iree_vm_call_value_argument_load(call, 0);
  if (flags & ~IREE_TOKENIZER_DECODE_FLAG_SKIP_SPECIAL_TOKENS) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported input decoding flags 0x%08x", flags);
  }
  if (bytes.data_length % sizeof(int32_t)) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "token input must contain whole little-endian I32 IDs");
  }
  const uint64_t capacity = iree_vm_call_value_argument_load(call, 1);
  if (capacity > INT64_MAX || capacity > SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "decoded text byte capacity overflow");
  }
  const iree_host_size_t count = bytes.data_length / sizeof(int32_t);
  int32_t* tokens = NULL;
  if (count) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        module->host_allocator, bytes.data_length, (void**)&tokens));
  }
  const iree_tokenizer_vocab_t* vocab = iree_tokenizer_vocab(module->tokenizer);
  const iree_host_size_t vocab_capacity = iree_tokenizer_vocab_capacity(vocab);
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const uint32_t id = iree_unaligned_load_le_u32(bytes.data + i * 4);
    if (id >= vocab_capacity ||
        (iree_tokenizer_vocab_token_attrs(vocab, (int32_t)id) &
         IREE_TOKENIZER_TOKEN_ATTR_UNUSED)) {
      status =
          iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                           "token ID %" PRIu32 " is not in the vocabulary", id);
    } else {
      tokens[i] = (int32_t)id;
    }
  }
  iree_vm_buffer_t* output = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_create((iree_host_size_t)capacity, 1,
                                   module->host_allocator, &output);
  }
  iree_byte_span_t storage = iree_byte_span_empty();
  if (iree_status_is_ok(status)) {
    status = iree_vm_buffer_map_write(output, 0, (iree_host_size_t)capacity,
                                      &storage);
  }
  iree_host_size_t length = 0;
  // Empty VM mappings have no pointer; the tokenizer accepts a non-null
  // zero-capacity span and still verifies that decoding produces no bytes.
  char empty_output = 0;
  if (iree_status_is_ok(status)) {
    status = iree_tokenizer_decode(
        module->tokenizer, (iree_tokenizer_token_id_list_t){count, tokens},
        flags,
        iree_make_mutable_string_view(
            storage.data ? (char*)storage.data : &empty_output,
            storage.data_length),
        module->host_allocator, &length);
  }
  iree_allocator_free(module->host_allocator, tokens);
  if (iree_status_is_ok(status)) {
    iree_vm_ref_t result =
        iree_vm_buffer_ref_from_ptr_move(&module->types, &output);
    iree_vm_call_ref_result_store_move(call, 0, &result);
    iree_vm_call_value_result_store(call, 0, length);
  }
  iree_vm_buffer_release(output);
  return status;
}

static iree_status_t loom_runtime_input_module_start(
    iree_vm_module_t* base,
    const iree_vm_module_function_start_params_t* params,
    iree_vm_execution_outcome_t* out_outcome) {
  loom_runtime_input_module_t* module = (loom_runtime_input_module_t*)base;
  const iree_vm_call_packet_t* call = &params->call;
  if (params->function_ordinal == INPUT_FUNCTION_BUFFER_AT) {
    const uint64_t ordinal = iree_vm_call_value_argument_load(call, 0);
    const iree_vm_call_span_t buffers =
        iree_vm_call_span_argument_load(call, 2);
    if (ordinal >= buffers.count) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "buffer index %" PRIu64
                              " is outside a selection of %" PRIu64,
                              ordinal, buffers.count);
    }
    iree_vm_ref_t buffer =
        iree_vm_ref_retain(((const iree_vm_ref_t*)buffers.data)[ordinal]);
    iree_vm_call_ref_result_store_move(call, 0, &buffer);
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
    return iree_ok_status();
  }
  if (params->function_ordinal == INPUT_FUNCTION_REQUIRE &&
      iree_vm_call_value_argument_load(call, 0)) {
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
    return iree_ok_status();
  }
  iree_vm_ref_t argument = iree_vm_ref_null();
  iree_vm_call_ref_argument_load_borrow(call, 0, &argument);
  if (!argument.object) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "input buffer must not be null");
  }
  iree_vm_buffer_t* buffer = (iree_vm_buffer_t*)argument.object;
  iree_const_byte_span_t bytes = iree_const_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_vm_buffer_map_read(
      buffer, 0, iree_vm_buffer_length(buffer), &bytes));
  const iree_string_view_t text =
      iree_make_string_view((const char*)bytes.data, bytes.data_length);
  if (params->function_ordinal == INPUT_FUNCTION_REQUIRE) {
    iree_status_t status = iree_status_allocate_copy(
        IREE_STATUS_INVALID_ARGUMENT, iree_make_cstring_view(__FILE__),
        __LINE__, text);
    if (module->explained) {
      *module->explained = iree_status_message(status).size != 0;
    }
    return status;
  }
  if (!module->tokenizer) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "model has no tokenizer input capability");
  }
  if (params->function_ordinal == INPUT_FUNCTION_LOOKUP) {
    const int32_t id = iree_tokenizer_vocab_lookup(
        iree_tokenizer_vocab(module->tokenizer), text);
    iree_vm_call_value_result_store(call, 0, (uint32_t)id);
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
    return iree_ok_status();
  }
  if (params->function_ordinal == INPUT_FUNCTION_DECODE) {
    IREE_RETURN_IF_ERROR(loom_runtime_input_decode(module, call, bytes));
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
    return iree_ok_status();
  }
  const uint32_t options = (uint32_t)iree_vm_call_value_argument_load(call, 0);
  const bool prompt = params->function_ordinal == INPUT_FUNCTION_ENCODE_PROMPT;
  iree_tokenizer_encode_flags_t flags =
      options & ~LOOM_RUNTIME_INPUT_ENCODE_FLAG_ALLOW_SHORT_BUFFER;
  if (prompt) {
    if (flags & IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "prompt controls supply their own framing");
    }
    flags |= IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING;
  }
  if (flags & ~(IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS |
                IREE_TOKENIZER_ENCODE_FLAG_NO_SPECIAL_TOKEN_MATCHING)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported input encoding flags 0x%08x", options);
  }
  if (!iree_unicode_utf8_validate(text)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "tokenizer input must be complete UTF-8");
  }
  const uint64_t capacity = iree_vm_call_value_argument_load(call, 1);
  const bool measuring = capacity == UINT64_MAX;
  if (!measuring && capacity > SIZE_MAX / sizeof(int32_t)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "token output byte capacity overflow");
  }
  const bool marked =
      prompt || params->function_ordinal == INPUT_FUNCTION_ENCODE_MARKED;
  loom_runtime_input_markers_t markers = {0};
  iree_host_size_t largest_gap = text.size;
  const iree_tokenizer_match_hints_t hints =
      iree_tokenizer_match_hints(module->tokenizer, flags);
  // One ID per ordinary byte. For text expected to match raw tokens, use
  // the shortest spelling. Only the stream determines the actual count.
  iree_host_size_t estimated_count = text.size;
  if (marked) {
    iree_host_size_t marked_bytes = 0;
    IREE_RETURN_IF_ERROR(
        loom_runtime_input_map_markers(call, text, &markers.remaining));
    IREE_RETURN_IF_ERROR(loom_runtime_input_scan_markers(
        text,
        iree_make_const_byte_span(markers.remaining.data,
                                  markers.remaining.data_length),
        prompt, &marked_bytes, &largest_gap));
    if (prompt) {
      estimated_count =
          text.size - marked_bytes +
          markers.remaining.data_length / LOOM_RUNTIME_INPUT_MARKER_SIZE;
    } else if (hints.raw_width) {
      estimated_count =
          text.size - marked_bytes + marked_bytes / hints.raw_width;
    } else {
      largest_gap = text.size;
    }
  }
  iree_host_size_t slots = measuring ? 0 : (iree_host_size_t)capacity;
  if ((options & LOOM_RUNTIME_INPUT_ENCODE_FLAG_ALLOW_SHORT_BUFFER) &&
      estimated_count < slots) {
    const iree_host_size_t framing =
        (flags & IREE_TOKENIZER_ENCODE_FLAG_ADD_SPECIAL_TOKENS)
            ? iree_tokenizer_max_special_token_count(module->tokenizer)
            : 0;
    // Even empty input may produce IDs during finalization.
    slots = iree_max(
        1, estimated_count + iree_min(framing, slots - estimated_count));
  }
  const iree_host_size_t result_bytes = slots * sizeof(int32_t);
  iree_vm_buffer_t* output = NULL;
  IREE_RETURN_IF_ERROR(iree_vm_buffer_create(
      result_bytes, iree_alignof(int32_t), module->host_allocator, &output));
  iree_host_size_t count = 0;
  iree_status_t status = iree_ok_status();
  if (prompt && (!capacity || !largest_gap)) {
    status = loom_runtime_input_encode_prompt(module, NULL, text, capacity,
                                              &markers, &output, &count);
  } else if (capacity) {
    IREE_TRACE_ZONE_BEGIN_NAMED(z_encode, "loom_serve_input_encode");
    IREE_TRACE_ZONE_APPEND_VALUE_I64(z_encode, text.size);
    const iree_host_size_t transform_size = loom_runtime_input_transform_size(
        module->tokenizer, largest_gap, result_bytes, hints.flags);
    status =
        loom_runtime_input_encode(module, text, flags, capacity, transform_size,
                                  prompt, &markers, &output, &count);
    IREE_TRACE_ZONE_END(z_encode);
  }
  if (iree_status_is_ok(status) && marked) {
    if (count > UINT32_MAX) {
      status = iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                                "marked token positions exceed u32");
    } else {
      // Includes markers truncated by a prefix or entirely in ordinary text.
      while (markers.remaining.data_length) {
        loom_runtime_input_resolve_marker(&markers, 0, 0);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    if (!measuring) {
      int32_t* ids = iree_vm_buffer_data(output);
      for (iree_host_size_t i = 0; i < count; ++i) {
        iree_unaligned_store_le_u32(&ids[i], (uint32_t)ids[i]);
      }
    }
    iree_vm_ref_t result =
        iree_vm_buffer_ref_from_ptr_move(&module->types, &output);
    iree_vm_call_ref_result_store_move(call, 0, &result);
    iree_vm_call_value_result_store(call, 0, count);
    *out_outcome = IREE_VM_EXECUTION_OUTCOME_COMPLETED;
  }
  iree_vm_buffer_release(output);
  return status;
}

static const iree_vm_module_signature_type_t input_encode_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t input_encode_marked_arguments[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
    {IREE_VM_SCALAR_TYPE_I32, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t input_encode_results[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}, {IREE_VM_SCALAR_TYPE_I64, 0}};
static const iree_vm_module_signature_type_t input_buffer_field[] = {
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};
static const iree_vm_module_signature_type_t input_lookup_results[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}};
static const iree_vm_module_signature_type_t input_require_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I32, 0}, {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0}};

static const iree_vm_module_signature_type_t input_buffer_at_arguments[] = {
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_SCALAR_TYPE_I64, 0},
    {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_SPAN_READ_ONLY |
         IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF,
     0}};

static const iree_vm_module_callable_type_declaration_t input_callables[] = {
    {.signature = {.arguments = {input_buffer_field, 1, 0, 1, 0},
                   .results = {input_lookup_results, 1, 1, 0, 0}}},
    {.signature = {.arguments = {input_require_arguments, 2, 1, 1, 0}}},
    {.signature = {.arguments = {input_buffer_at_arguments, 3, 4, 0, 0},
                   .results = {input_buffer_field, 1, 0, 1, 0}}},
    {.signature = {.arguments = {input_encode_arguments, 3, 2, 1, 0},
                   .results = {input_encode_results, 2, 1, 1, 0}}},
    {.signature = {.arguments = {input_encode_marked_arguments, 4, 2, 2, 0},
                   .results = {input_encode_results, 2, 1, 1, 0}}},
};
static const iree_vm_module_export_declaration_t input_exports[] = {
    {.export_name = IREE_SVL("buffer_at"),
     .callable_type_ordinal = 2,
     .function_ordinal = INPUT_FUNCTION_BUFFER_AT},
    {.export_name = IREE_SVL("decode"),
     .callable_type_ordinal = 3,
     .function_ordinal = INPUT_FUNCTION_DECODE},
    {.export_name = IREE_SVL("encode"),
     .callable_type_ordinal = 3,
     .function_ordinal = INPUT_FUNCTION_ENCODE},
    {.export_name = IREE_SVL("encode_marked"),
     .callable_type_ordinal = 4,
     .function_ordinal = INPUT_FUNCTION_ENCODE_MARKED},
    {.export_name = IREE_SVL("encode_prompt"),
     .callable_type_ordinal = 4,
     .function_ordinal = INPUT_FUNCTION_ENCODE_PROMPT},
    {.export_name = IREE_SVL("lookup"),
     .callable_type_ordinal = 0,
     .function_ordinal = INPUT_FUNCTION_LOOKUP},
    {.export_name = IREE_SVL("require"),
     .callable_type_ordinal = 1,
     .function_ordinal = INPUT_FUNCTION_REQUIRE},
};

static void loom_runtime_input_module_destroy(iree_vm_module_t* base) {
  loom_runtime_input_module_t* module = (loom_runtime_input_module_t*)base;
  iree_allocator_free(module->host_allocator, module);
}
static void loom_runtime_input_module_query_export(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_export_declaration_t* out_value) {
  *out_value = input_exports[ordinal];
}
static void loom_runtime_input_module_query_callable(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_callable_type_declaration_t* out_value) {
  *out_value = input_callables[ordinal];
}
static void loom_runtime_input_module_query_import_group(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_group_t* out_value) {
  IREE_CHECK_UNREACHABLE("input module has no imports");
}
static void loom_runtime_input_module_query_import(
    const iree_vm_module_t* base, iree_host_size_t ordinal,
    iree_vm_module_import_declaration_t* out_value) {
  IREE_CHECK_UNREACHABLE("input module has no imports");
}
static const iree_vm_module_vtable_t input_module_vtable = {
    .structure_size = sizeof(iree_vm_module_vtable_t),
    .abi_version = IREE_VM_MODULE_ABI_VERSION_0,
    .destroy = loom_runtime_input_module_destroy,
    .function_start = loom_runtime_input_module_start,
    .function_resume = iree_vm_module_function_resume_unreachable,
    .query_import_group = loom_runtime_input_module_query_import_group,
    .query_import = loom_runtime_input_module_query_import,
    .query_export = loom_runtime_input_module_query_export,
    .query_callable_type = loom_runtime_input_module_query_callable,
    .query_presentation = iree_vm_module_query_presentation_none,
    .metadata_by_ordinal = iree_vm_module_metadata_by_ordinal_none,
};

iree_status_t loom_runtime_input_module_create(
    iree_vm_environment_t* environment, const iree_tokenizer_t* tokenizer,
    iree_allocator_t host_allocator, iree_vm_module_t** out_module) {
  *out_module = NULL;
  iree_vm_ref_types_t types = {0};
  IREE_RETURN_IF_ERROR(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  loom_runtime_input_module_t* module = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*module), (void**)&module));
  module->host_allocator = host_allocator;
  module->types = types;
  module->tokenizer = tokenizer;
  module->descriptor = (iree_vm_module_descriptor_t){
      .name = IREE_SVL("input"),
      .flags = IREE_VM_MODULE_FLAG_LINKABLE,
      .ref_types = {&module->types.buffer, 1},
      .counts = {.function_count = IREE_ARRAYSIZE(input_exports),
                 .callable_type_count = IREE_ARRAYSIZE(input_callables),
                 .export_count = IREE_ARRAYSIZE(input_exports),
                 .callable_fields = {.value_count = 12, .ref_count = 8}},
  };
  iree_status_t status = iree_vm_module_initialize(
      &input_module_vtable, &module->descriptor, &module->base);
  if (iree_status_is_ok(status)) {
    *out_module = &module->base;
  } else {
    iree_allocator_free(host_allocator, module);
  }
  return status;
}

iree_status_t loom_runtime_input_invoke(iree_vm_module_t* base,
                                        iree_vm_invocation_t* invocation,
                                        iree_vm_function_t function,
                                        iree_vm_variant_span_t arguments,
                                        iree_vm_variant_span_t results,
                                        bool* out_explained) {
  loom_runtime_input_module_t* module = (loom_runtime_input_module_t*)base;
  *out_explained = false;
  module->explained = out_explained;
  iree_vm_error_t* raised = NULL;
  iree_status_t status =
      iree_vm_invoke(invocation, function, arguments, results, &raised);
  if (iree_status_is_ok(status) && raised) {
    status = iree_vm_error_consume_status(raised);
  }
  module->explained = NULL;
  return status;
}
