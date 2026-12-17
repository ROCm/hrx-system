// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/decoder/sequence.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Sequence Decoder Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_decoder_sequence_t {
  // Immutable sequence interface.
  iree_tokenizer_decoder_t base;
  // Allocator owning the sequence.
  iree_allocator_t allocator;
  // Number of decoders applied in order.
  iree_host_size_t child_count;
  // Decoders owned by the sequence.
  iree_tokenizer_decoder_t* children[IREE_TOKENIZER_DECODER_SEQUENCE_MAX_DEPTH];
  // Cached state offsets for fast child state lookup.
  iree_host_size_t
      child_state_offsets[IREE_TOKENIZER_DECODER_SEQUENCE_MAX_DEPTH];
} iree_tokenizer_decoder_sequence_t;

typedef struct iree_tokenizer_decoder_edge_t {
  // Region of caller-owned state storing a suffix of one logical string.
  char* data;
  // Start of the suffix retained by the consumer.
  uint16_t read;
  // End of the bytes appended by the producer.
  uint16_t write;
  // The last byte ends the string. Can also mark an empty string.
  bool ends_string;
} iree_tokenizer_decoder_edge_t;

typedef struct iree_tokenizer_decoder_sequence_state_t {
  // Streaming decoder prefix.
  iree_tokenizer_decoder_state_t base;
  // Number of successfully initialized children, including during rollback.
  iree_host_size_t child_count;
  // First child that has yet to accept end-of-stream.
  iree_host_size_t finalize_child;
  // One retained edge between each pair of children.
  iree_tokenizer_decoder_edge_t edges[];
} iree_tokenizer_decoder_sequence_state_t;

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_sequence_vtable;

iree_status_t iree_tokenizer_decoder_sequence_allocate(
    iree_tokenizer_decoder_t* const* children, iree_host_size_t child_count,
    iree_allocator_t allocator, iree_tokenizer_decoder_t** out_decoder) {
  IREE_ASSERT_ARGUMENT(out_decoder);
  *out_decoder = NULL;

  // Validate child count: require at least 2 children.
  // Sequences with 0 or 1 children should not be created - the JSON parser
  // handles these cases with a join decoder or the single child directly.
  if (child_count < 2) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "sequence decoder requires at least 2 children, got %" PRIhsz
        "; use a join decoder for empty or pass single child directly",
        child_count);
  }
  if (child_count > IREE_TOKENIZER_DECODER_SEQUENCE_MAX_DEPTH) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "sequence child count %" PRIhsz " exceeds maximum %d", child_count,
        IREE_TOKENIZER_DECODER_SEQUENCE_MAX_DEPTH);
  }

  // A batched text sink cannot report logical string boundaries.
  for (iree_host_size_t i = 0; i < child_count; ++i) {
    if (!children[i]) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "sequence child %" PRIhsz " is NULL", i);
    }
    if (!children[i]->vtable->state_step) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "sequence child %" PRIhsz
          " does not support composition of logical strings",
          i);
    }
  }

  IREE_TRACE_ZONE_BEGIN(z0);

  // Allocate decoder.
  iree_tokenizer_decoder_sequence_t* decoder = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(allocator, sizeof(*decoder), (void**)&decoder));

  // All prefix stages must preserve one independent spelling per ID.
  // A terminal byte decoder can carry UTF-8 across IDs. Any subsequent
  // transform needs the grouped output and must stay live.
  iree_tokenizer_decoder_capability_t capabilities =
      IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS;
  for (iree_host_size_t i = 0; i < child_count; ++i) {
    const iree_tokenizer_decoder_t* child = children[i];
    if (!child->vtable->predecode) {
      capabilities = IREE_TOKENIZER_DECODER_CAPABILITY_NONE;
      break;
    }
    if (child->vtable->state_step == iree_tokenizer_decoder_copy_fragment) {
      continue;  // Identity.
    }
    if (!iree_any_bit_set(capabilities,
                          IREE_TOKENIZER_DECODER_CAPABILITY_STATELESS) ||
        child->capabilities == IREE_TOKENIZER_DECODER_CAPABILITY_NONE) {
      capabilities = IREE_TOKENIZER_DECODER_CAPABILITY_NONE;
      break;
    }
    capabilities =
        child->capabilities |
        (capabilities & IREE_TOKENIZER_DECODER_CAPABILITY_POSITION_SENSITIVE);
  }

  // Each child's byte extent may include a variable-sized tail. Derive
  // its aligned offset and the total allocation size in the same pass.
  iree_host_size_t edge_bytes = 0;
  iree_struct_field_t fields[IREE_TOKENIZER_DECODER_SEQUENCE_MAX_DEPTH];
  for (iree_host_size_t i = 0; i < child_count; ++i) {
    decoder->children[i] = children[i];
    if (i) {
      edge_bytes += children[i]->input_capacity;
    }
    fields[i] = (iree_struct_field_t)IREE_STRUCT_FIELD_ALIGNED(
        iree_tokenizer_decoder_state_size(children[i]), uint8_t,
        iree_max_align_t, &decoder->child_state_offsets[i]);
  }
  iree_host_size_t state_size = 0;
  iree_status_t status = iree_struct_layout_calculate(
      sizeof(iree_tokenizer_decoder_sequence_state_t) +
          (child_count - 1) * sizeof(iree_tokenizer_decoder_edge_t) +
          edge_bytes,
      fields, child_count, &state_size);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(allocator, decoder);
    IREE_RETURN_AND_END_ZONE(z0, status);
  }

  iree_tokenizer_decoder_initialize(&decoder->base,
                                    &iree_tokenizer_decoder_sequence_vtable,
                                    state_size, capabilities);
  decoder->base.input_capacity = children[0]->input_capacity;
  decoder->allocator = allocator;
  decoder->child_count = child_count;
  *out_decoder = &decoder->base;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static void iree_tokenizer_decoder_sequence_destroy(
    iree_tokenizer_decoder_t* base_decoder) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_decoder_sequence_t* decoder =
      (iree_tokenizer_decoder_sequence_t*)base_decoder;
  iree_allocator_t allocator = decoder->allocator;

  // Free all child decoders (sequence takes ownership).
  for (iree_host_size_t i = 0; i < decoder->child_count; ++i) {
    if (decoder->children[i]) {
      iree_tokenizer_decoder_free(decoder->children[i]);
    }
  }

  iree_allocator_free(allocator, decoder);
  IREE_TRACE_ZONE_END(z0);
}

static iree_status_t iree_tokenizer_decoder_sequence_state_initialize(
    const iree_tokenizer_decoder_t* base_decoder, void* storage,
    iree_tokenizer_decoder_state_t** out_state) {
  const iree_tokenizer_decoder_sequence_t* decoder =
      (const iree_tokenizer_decoder_sequence_t*)base_decoder;
  iree_tokenizer_decoder_sequence_state_t* state =
      (iree_tokenizer_decoder_sequence_state_t*)storage;

  iree_host_size_t prefix_size =
      sizeof(*state) + (decoder->child_count - 1) * sizeof(state->edges[0]);
  memset(state, 0, prefix_size);
  char* edge_data = (char*)storage + prefix_size;
  state->base.decoder = base_decoder;
  *out_state = NULL;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < decoder->child_count && iree_status_is_ok(status); ++i) {
    if (i) {
      state->edges[i - 1].data = edge_data;
      edge_data += decoder->children[i]->input_capacity;
    }
    void* child_storage = (uint8_t*)storage + decoder->child_state_offsets[i];
    iree_tokenizer_decoder_state_t* child_state = NULL;
    status = iree_tokenizer_decoder_state_initialize(
        decoder->children[i], child_storage, &child_state);
    if (iree_status_is_ok(status)) {
      ++state->child_count;
    }
  }
  if (iree_status_is_ok(status)) {
    *out_state = &state->base;
  } else {
    iree_tokenizer_decoder_state_deinitialize(&state->base);
  }
  return status;
}

static void iree_tokenizer_decoder_sequence_state_deinitialize(
    iree_tokenizer_decoder_state_t* base_state) {
  iree_tokenizer_decoder_sequence_state_t* state =
      (iree_tokenizer_decoder_sequence_state_t*)base_state;
  const iree_tokenizer_decoder_sequence_t* decoder =
      (const iree_tokenizer_decoder_sequence_t*)base_state->decoder;
  // Deinitialize child states in reverse order.
  for (iree_host_size_t i = state->child_count; i > 0; --i) {
    iree_tokenizer_decoder_state_t* child_state =
        (iree_tokenizer_decoder_state_t*)((uint8_t*)state +
                                          decoder->child_state_offsets[i - 1]);
    iree_tokenizer_decoder_state_deinitialize(child_state);
  }
}

// Gets the child state at index |i|.
static inline iree_tokenizer_decoder_state_t*
iree_tokenizer_decoder_sequence_get_child_state(
    iree_tokenizer_decoder_sequence_state_t* state,
    const iree_tokenizer_decoder_sequence_t* decoder, iree_host_size_t i) {
  return (iree_tokenizer_decoder_state_t*)((uint8_t*)state +
                                           decoder->child_state_offsets[i]);
}

// Pump each consumer before its producer. An unresolved suffix can grow
// on the edge until the consumer has enough lookahead. An end marker holds
// back the next string and EOF until the consumer accepts it.
static iree_status_t iree_tokenizer_decoder_sequence_step(
    iree_tokenizer_decoder_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_decoder_boundary_t boundary,
    iree_mutable_string_view_t output, iree_tokenizer_decoder_step_t* step) {
  iree_tokenizer_decoder_sequence_state_t* state =
      (iree_tokenizer_decoder_sequence_state_t*)base_state;
  const iree_tokenizer_decoder_sequence_t* decoder =
      (const iree_tokenizer_decoder_sequence_t*)base_state->decoder;
  iree_status_t status = iree_ok_status();
  bool progress = true;
  while (iree_status_is_ok(status) && progress && !step->emitted_end) {
    progress = false;
    for (iree_host_size_t n = state->child_count;
         n > state->finalize_child && iree_status_is_ok(status); --n) {
      iree_host_size_t i = n - 1;
      iree_tokenizer_decoder_edge_t* source = i ? &state->edges[i - 1] : NULL;
      iree_tokenizer_decoder_edge_t* target =
          n < state->child_count ? &state->edges[i] : NULL;
      if (target && target->ends_string) {
        continue;
      }

      iree_string_view_t bytes = input;
      iree_tokenizer_decoder_boundary_t end = boundary;
      if (source) {
        bytes = iree_make_string_view(source->data + source->read,
                                      source->write - source->read);
        end = source->ends_string          ? IREE_TOKENIZER_DECODER_END_STRING
              : i == state->finalize_child ? IREE_TOKENIZER_DECODER_END_STREAM
                                           : IREE_TOKENIZER_DECODER_CONTINUE;
      }
      iree_mutable_string_view_t destination = output;
      if (target) {
        // Compact only to make room for the producer. Draining a long
        // completed string a byte at a time never moves the remaining bytes.
        const uint16_t capacity = decoder->children[n]->input_capacity;
        if (target->read &&
            capacity - target->write < IREE_TOKENIZER_DECODER_MIN_BUFFER_SIZE) {
          target->write -= target->read;
          memmove(target->data, target->data + target->read, target->write);
          target->read = 0;
        }
        destination = iree_make_mutable_string_view(
            target->data + target->write, capacity - target->write);
      }
      iree_tokenizer_decoder_state_t* child =
          iree_tokenizer_decoder_sequence_get_child_state(state, decoder, i);
      iree_tokenizer_decoder_step_t result = {0};
      status = child->decoder->vtable->state_step(child, bytes, end,
                                                  destination, &result);
      if (source) {
        source->read += (uint16_t)result.consumed;
        if (source->read == source->write) {
          source->read = source->write = 0;
        }
        if (result.consumed_end) {
          source->ends_string = false;
        }
      } else {
        if (result.consumed) {
          input.data += result.consumed;
          input.size -= result.consumed;
          step->consumed += result.consumed;
        }
        if (result.consumed_end && end == IREE_TOKENIZER_DECODER_END_STRING) {
          step->consumed_end = true;
          boundary = IREE_TOKENIZER_DECODER_CONTINUE;
        }
      }
      if (result.consumed_end && end == IREE_TOKENIZER_DECODER_END_STREAM) {
        ++state->finalize_child;
      }
      if (target) {
        target->write += (uint16_t)result.written;
        target->ends_string = result.emitted_end;
      } else {
        if (result.written) {
          output.data += result.written;
          output.size -= result.written;
          step->written += result.written;
        }
        step->emitted_end = result.emitted_end;
        if (step->emitted_end) {
          break;
        }
      }
      progress |= result.consumed || result.written || result.consumed_end ||
                  result.emitted_end;
    }
  }
  if (boundary == IREE_TOKENIZER_DECODER_END_STREAM) {
    step->consumed_end = state->finalize_child == state->child_count;
  }
  return status;
}

static bool iree_tokenizer_decoder_sequence_state_has_pending(
    const iree_tokenizer_decoder_state_t* base_state) {
  const iree_tokenizer_decoder_sequence_state_t* state =
      (const iree_tokenizer_decoder_sequence_state_t*)base_state;
  const iree_tokenizer_decoder_sequence_t* decoder =
      (const iree_tokenizer_decoder_sequence_t*)base_state->decoder;

  // Accepted fragments can outlive the child that produced them.
  for (iree_host_size_t i = 0; i < decoder->child_count; ++i) {
    if (i && (state->edges[i - 1].write || state->edges[i - 1].ends_string)) {
      return true;
    }
    const iree_tokenizer_decoder_state_t* child_state =
        (const iree_tokenizer_decoder_state_t*)((const uint8_t*)state +
                                                decoder
                                                    ->child_state_offsets[i]);
    if (iree_tokenizer_decoder_state_has_pending(child_state)) {
      return true;
    }
  }
  return false;
}

static void iree_tokenizer_decoder_sequence_predecode(
    const iree_tokenizer_decoder_t* base_decoder, bool first,
    iree_mutable_string_view_t scratch, iree_tokenizer_decoder_form_t* form) {
  const iree_tokenizer_decoder_sequence_t* decoder =
      (const iree_tokenizer_decoder_sequence_t*)base_decoder;
  for (iree_host_size_t i = 0; i < decoder->child_count; ++i) {
    const iree_tokenizer_decoder_t* child = decoder->children[i];
    child->vtable->predecode(child, first, scratch, form);
  }
}

static const iree_tokenizer_decoder_vtable_t
    iree_tokenizer_decoder_sequence_vtable = {
        .destroy = iree_tokenizer_decoder_sequence_destroy,
        .state_initialize = iree_tokenizer_decoder_sequence_state_initialize,
        .state_deinitialize =
            iree_tokenizer_decoder_sequence_state_deinitialize,
        .state_process = iree_tokenizer_decoder_process_strings,
        .state_finalize = iree_tokenizer_decoder_finalize_strings,
        .state_has_pending = iree_tokenizer_decoder_sequence_state_has_pending,
        .predecode = iree_tokenizer_decoder_sequence_predecode,
        .state_step = iree_tokenizer_decoder_sequence_step,
};
