// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/tokenizer/segmenter/sequence.h"

#include <string.h>

//===----------------------------------------------------------------------===//
// Sequence Segmenter Implementation
//===----------------------------------------------------------------------===//

typedef struct iree_tokenizer_sequence_child_t {
  // Owned matcher for this stage.
  iree_tokenizer_segmenter_t* segmenter;
  // Byte offset of its aligned state in the caller's storage.
  iree_host_size_t state_offset;
} iree_tokenizer_sequence_child_t;

typedef struct iree_tokenizer_segmenter_sequence_t {
  // Segmenter vtable and caller storage requirement.
  iree_tokenizer_segmenter_t base;
  // Owns this configuration.
  iree_allocator_t allocator;
  // Number of stages in the ordered sequence.
  iree_host_size_t child_count;
  // Shared across all encoders using this sequence.
  iree_tokenizer_sequence_child_t children[];
} iree_tokenizer_segmenter_sequence_t;

// A child drains one complete input segment or follows an open segment as
// its parent confirms more bytes. Only a complete segment permits EOF.
typedef enum iree_tokenizer_segmenter_span_kind_e {
  IREE_TOKENIZER_SEGMENTER_SPAN_EMPTY = 0,
  IREE_TOKENIZER_SEGMENTER_SPAN_OPEN,
  IREE_TOKENIZER_SEGMENTER_SPAN_CLOSED,
} iree_tokenizer_segmenter_span_kind_t;

typedef struct iree_tokenizer_segmenter_sequence_span_t {
  // First byte still borrowed from the caller. Fixed while draining EOF.
  iree_host_size_t start;
  // End of the available bytes in that same input view.
  iree_host_size_t end;
  // Whether the parent has finished this segment.
  iree_tokenizer_segmenter_span_kind_t kind;
} iree_tokenizer_segmenter_sequence_span_t;

typedef struct iree_tokenizer_segmenter_sequence_state_t {
  // Back-reference to the shared children and their layout.
  iree_tokenizer_segmenter_state_t base;
  // The next child to run when the caller supplies more output slots.
  iree_host_size_t depth;
  // One borrowed span per child. Child states follow at their cached offsets.
  iree_tokenizer_segmenter_sequence_span_t spans[];
} iree_tokenizer_segmenter_sequence_state_t;

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_sequence_vtable;

//===----------------------------------------------------------------------===//
// Lifecycle
//===----------------------------------------------------------------------===//

// Cache the child layout once. Each encoder reserves exactly one span and
// one aligned state per configured child.
static iree_status_t iree_tokenizer_segmenter_sequence_calculate_state_layout(
    iree_tokenizer_segmenter_sequence_t* segmenter,
    iree_host_size_t* out_total_size) {
  iree_struct_field_t fields[IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH];
  for (iree_host_size_t i = 0; i < segmenter->child_count; ++i) {
    iree_tokenizer_sequence_child_t* child = &segmenter->children[i];
    fields[i] = (iree_struct_field_t){
        .count = {iree_tokenizer_segmenter_state_size(child->segmenter), 1},
        .element_size = 1,  // Raw bytes.
        .alignment = iree_max_align_t,
        .out_offset = &child->state_offset,
    };
  }
  return iree_struct_layout_calculate(
      sizeof(iree_tokenizer_segmenter_sequence_state_t) +
          segmenter->child_count *
              sizeof(iree_tokenizer_segmenter_sequence_span_t),
      fields, segmenter->child_count, out_total_size);
}

iree_status_t iree_tokenizer_segmenter_sequence_allocate(
    iree_tokenizer_segmenter_t* const* children, iree_host_size_t child_count,
    iree_allocator_t allocator, iree_tokenizer_segmenter_t** out_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_segmenter);
  *out_segmenter = NULL;

  // Validate child count (must be at least 2, tokenizer uses singles directly).
  if (child_count < 2) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                             "sequence child count %" PRIhsz
                             " is less than minimum 2; use single segmenters "
                             "directly",
                             child_count));
  }
  if (child_count > IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH) {
    IREE_RETURN_AND_END_ZONE(
        z0, iree_make_status(
                IREE_STATUS_INVALID_ARGUMENT,
                "sequence child count %" PRIhsz " exceeds maximum %d",
                child_count, IREE_TOKENIZER_SEGMENTER_SEQUENCE_MAX_DEPTH));
  }

  // Validate all children are non-NULL.
  for (iree_host_size_t i = 0; i < child_count; ++i) {
    if (!children[i]) {
      IREE_RETURN_AND_END_ZONE(
          z0, iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                               "sequence child %" PRIhsz " is NULL", i));
    }
  }

  // The bounded child count also bounds the inline metadata.
  iree_tokenizer_segmenter_sequence_t* segmenter = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(
              allocator,
              sizeof(*segmenter) + child_count * sizeof(segmenter->children[0]),
              (void**)&segmenter));

  segmenter->allocator = allocator;
  segmenter->child_count = child_count;

  // Ownership transfers only after the state layout succeeds.
  for (iree_host_size_t i = 0; i < child_count; ++i) {
    segmenter->children[i].segmenter = children[i];
  }

  // Calculate state size and populate child state offsets.
  iree_host_size_t total_state_size = 0;
  iree_status_t status =
      iree_tokenizer_segmenter_sequence_calculate_state_layout(
          segmenter, &total_state_size);

  // Initialize base with vtable and computed state size.
  if (iree_status_is_ok(status)) {
    iree_tokenizer_segmenter_initialize(
        &segmenter->base, &iree_tokenizer_segmenter_sequence_vtable,
        total_state_size);
    *out_segmenter = &segmenter->base;
  } else {
    iree_allocator_free(allocator, segmenter);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_tokenizer_segmenter_sequence_destroy(
    iree_tokenizer_segmenter_t* base_segmenter) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_sequence_t* segmenter =
      (iree_tokenizer_segmenter_sequence_t*)base_segmenter;
  iree_allocator_t allocator = segmenter->allocator;

  // Free all child segmenters (sequence takes ownership).
  for (iree_host_size_t i = 0; i < segmenter->child_count; ++i) {
    iree_tokenizer_segmenter_free(segmenter->children[i].segmenter);
  }

  iree_allocator_free(allocator, segmenter);
  IREE_TRACE_ZONE_END(z0);
}

// Gets the child state at index |i|.
static inline iree_tokenizer_segmenter_state_t*
iree_tokenizer_segmenter_sequence_get_child_state(
    iree_tokenizer_segmenter_sequence_state_t* state,
    const iree_tokenizer_segmenter_sequence_t* segmenter, iree_host_size_t i) {
  return (
      iree_tokenizer_segmenter_state_t*)((uint8_t*)state +
                                         segmenter->children[i].state_offset);
}

static void iree_tokenizer_sequence_deinitialize_children(
    iree_tokenizer_segmenter_sequence_state_t* state,
    const iree_tokenizer_segmenter_sequence_t* segmenter,
    iree_host_size_t count) {
  while (count) {
    iree_tokenizer_segmenter_state_deinitialize(
        iree_tokenizer_segmenter_sequence_get_child_state(state, segmenter,
                                                          --count));
  }
}

static iree_status_t iree_tokenizer_segmenter_sequence_state_initialize(
    const iree_tokenizer_segmenter_t* base_segmenter, void* storage,
    iree_tokenizer_segmenter_state_t** out_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_tokenizer_segmenter_sequence_t* segmenter =
      (const iree_tokenizer_segmenter_sequence_t*)base_segmenter;
  iree_tokenizer_segmenter_sequence_state_t* state =
      (iree_tokenizer_segmenter_sequence_state_t*)storage;

  memset(state, 0,
         sizeof(*state) + segmenter->child_count * sizeof(state->spans[0]));
  state->base.segmenter = base_segmenter;
  state->spans[0].kind = IREE_TOKENIZER_SEGMENTER_SPAN_OPEN;

  iree_status_t status = iree_ok_status();
  iree_host_size_t initialized_count = 0;
  while (initialized_count < segmenter->child_count) {
    const iree_tokenizer_sequence_child_t* child =
        &segmenter->children[initialized_count];
    iree_tokenizer_segmenter_state_t* child_state = NULL;
    status = iree_tokenizer_segmenter_state_initialize(
        child->segmenter, (uint8_t*)storage + child->state_offset,
        &child_state);
    if (!iree_status_is_ok(status)) {
      break;
    }
    ++initialized_count;
  }
  if (iree_status_is_ok(status)) {
    *out_state = &state->base;
  } else {
    iree_tokenizer_sequence_deinitialize_children(state, segmenter,
                                                  initialized_count);
    *out_state = NULL;
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static void iree_tokenizer_segmenter_sequence_state_deinitialize(
    iree_tokenizer_segmenter_state_t* base_state) {
  IREE_TRACE_ZONE_BEGIN(z0);
  iree_tokenizer_segmenter_sequence_state_t* state =
      (iree_tokenizer_segmenter_sequence_state_t*)base_state;
  const iree_tokenizer_segmenter_sequence_t* segmenter =
      (const iree_tokenizer_segmenter_sequence_t*)base_state->segmenter;
  iree_tokenizer_sequence_deinitialize_children(state, segmenter,
                                                segmenter->child_count);
  IREE_TRACE_ZONE_END(z0);
}

//===----------------------------------------------------------------------===//
// Ordered span delivery
//===----------------------------------------------------------------------===//

static inline iree_host_size_t iree_tokenizer_sequence_take_prefix(
    iree_tokenizer_segmenter_state_t* child) {
  return child->segmenter->vtable->state_take_prefix
             ? child->segmenter->vtable->state_take_prefix(child)
             : 0;
}

// Run the deepest available child first. Intermediate children produce one
// parent segment at a time. The last writes directly into the caller's
// remaining slots. Output exhaustion suspends the walk without replaying
// matches or retaining pointers to the caller's text.
static iree_status_t iree_tokenizer_segmenter_sequence_run(
    iree_tokenizer_segmenter_sequence_state_t* state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  const iree_tokenizer_segmenter_sequence_t* segmenter =
      (const iree_tokenizer_segmenter_sequence_t*)state->base.segmenter;
  iree_tokenizer_segmenter_sequence_span_t* spans = state->spans;
  if (IREE_UNLIKELY(input.size < spans[0].end)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "sequence input omitted %" PRIhsz " retained bytes",
                            spans[0].end - input.size);
  }
  spans[0].end = input.size;

  iree_host_size_t count = 0;
  iree_host_size_t depth = state->depth;
  iree_status_t status = iree_ok_status();
  while (true) {
    iree_tokenizer_segmenter_sequence_span_t* span = &spans[depth];
    if (span->kind == IREE_TOKENIZER_SEGMENTER_SPAN_EMPTY) {
      if (!depth) {
        break;
      }
      --depth;
      continue;
    }
    // Empty input still closes the root matcher, even with no output slots.
    if (count == output.capacity && input.size) {
      break;
    }

    iree_tokenizer_segmenter_state_t* child =
        iree_tokenizer_segmenter_sequence_get_child_state(state, segmenter,
                                                          depth);
    const bool last = depth + 1 == segmenter->child_count;
    const iree_host_size_t origin = span->start;
    iree_string_view_t text =
        iree_string_view_substr(input, origin, span->end - origin);
    iree_tokenizer_segment_t parent;
    iree_tokenizer_segment_output_t batch =
        last ? iree_tokenizer_make_segment_output(output.values + count,
                                                  output.capacity - count)
             : iree_tokenizer_make_segment_output(&parent, 1);

    iree_host_size_t produced = 0;
    iree_tokenizer_segmenter_span_kind_t next_kind =
        IREE_TOKENIZER_SEGMENTER_SPAN_CLOSED;
    if (span->kind == IREE_TOKENIZER_SEGMENTER_SPAN_CLOSED) {
      // Finalize is both a complete-span entry point and the finish operation
      // for an open prefix. Every batch borrows the same remaining view.
      status = iree_tokenizer_segmenter_state_finalize(child, text, batch,
                                                       &produced);
      if (!iree_status_is_ok(status)) {
        break;
      }
      if (!iree_tokenizer_segmenter_state_has_pending(child)) {
        span->kind = IREE_TOKENIZER_SEGMENTER_SPAN_EMPTY;
      }
    } else {
      iree_host_size_t consumed = 0;
      status = iree_tokenizer_segmenter_state_process(child, text, batch,
                                                      &consumed, &produced);
      if (!iree_status_is_ok(status)) {
        break;
      }
      span->start += consumed;
      if (!produced && consumed) {
        continue;
      }
      // An unmatched prefix may already be irrevocably part of the next
      // segment. Keep the next matcher open across that prefix so its own
      // partial matches and anchors survive.
      if (!produced && !last) {
        const iree_host_size_t prefix =
            iree_tokenizer_sequence_take_prefix(child);
        if (prefix) {
          span->start += prefix;
          parent = (iree_tokenizer_segment_t){0, prefix};
          produced = 1;
          next_kind = IREE_TOKENIZER_SEGMENTER_SPAN_OPEN;
        }
      }
    }

    if (!produced) {
      if (!depth) {
        break;
      }
      --depth;
    } else if (last) {
      for (iree_host_size_t i = 0; i < produced; ++i) {
        batch.values[i].start += origin;
        batch.values[i].end += origin;
      }
      count += produced;
    } else {
      iree_tokenizer_segmenter_sequence_span_t* next = &spans[++depth];
      // An open child still owns its unconsumed suffix. Otherwise this
      // segment starts a fresh child span, possibly following removed bytes.
      if (next->kind != IREE_TOKENIZER_SEGMENTER_SPAN_OPEN) {
        next->start = origin + parent.start;
      }
      next->end = origin + parent.end;
      next->kind = next_kind;
    }
  }
  state->depth = depth;
  *out_segment_count = count;
  return status;
}

// Release only bytes that every active child has finished reading. Closed
// spans keep their input origin across finalize batches, even if a parent
// far above them has already committed more input.
static iree_host_size_t iree_tokenizer_segmenter_sequence_consume(
    iree_tokenizer_segmenter_sequence_state_t* state) {
  const iree_tokenizer_segmenter_sequence_t* segmenter =
      (const iree_tokenizer_segmenter_sequence_t*)state->base.segmenter;
  iree_tokenizer_segmenter_sequence_span_t* spans = state->spans;
  iree_host_size_t consumed = spans[0].start;
  for (iree_host_size_t i = 1; i < segmenter->child_count; ++i) {
    if (spans[i].kind != IREE_TOKENIZER_SEGMENTER_SPAN_EMPTY) {
      consumed = iree_min(consumed, spans[i].start);
    }
  }
  for (iree_host_size_t i = 0; i < segmenter->child_count; ++i) {
    if (spans[i].kind != IREE_TOKENIZER_SEGMENTER_SPAN_EMPTY) {
      spans[i].start -= consumed;
      spans[i].end -= consumed;
    }
  }
  return consumed;
}

static iree_status_t iree_tokenizer_segmenter_sequence_state_process(
    iree_tokenizer_segmenter_state_t* base_state, iree_string_view_t input,
    iree_tokenizer_segment_output_t output, iree_host_size_t* out_consumed,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_sequence_state_t* state =
      (iree_tokenizer_segmenter_sequence_state_t*)base_state;
  *out_consumed = 0;
  *out_segment_count = 0;
  if (output.capacity == 0) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_sequence_run(
      state, input, output, out_segment_count));
  *out_consumed = iree_tokenizer_segmenter_sequence_consume(state);
  return iree_ok_status();
}

static iree_status_t iree_tokenizer_segmenter_sequence_state_finalize(
    iree_tokenizer_segmenter_state_t* base_state,
    iree_string_view_t remaining_input, iree_tokenizer_segment_output_t output,
    iree_host_size_t* out_segment_count) {
  iree_tokenizer_segmenter_sequence_state_t* state =
      (iree_tokenizer_segmenter_sequence_state_t*)base_state;
  if (state->spans[0].kind == IREE_TOKENIZER_SEGMENTER_SPAN_OPEN) {
    state->spans[0].kind = IREE_TOKENIZER_SEGMENTER_SPAN_CLOSED;
  }
  IREE_RETURN_IF_ERROR(iree_tokenizer_segmenter_sequence_run(
      state, remaining_input, output, out_segment_count));
  if (!state->depth &&
      state->spans[0].kind == IREE_TOKENIZER_SEGMENTER_SPAN_EMPTY) {
    state->spans[0] = (iree_tokenizer_segmenter_sequence_span_t){
        .kind = IREE_TOKENIZER_SEGMENTER_SPAN_OPEN};
  }
  return iree_ok_status();
}

static bool iree_tokenizer_segmenter_sequence_state_has_pending(
    const iree_tokenizer_segmenter_state_t* base_state) {
  const iree_tokenizer_segmenter_sequence_state_t* state =
      (const iree_tokenizer_segmenter_sequence_state_t*)base_state;
  return state->spans[0].end != 0;
}

// At a stall, an open last child is holding a prefix lent through every
// upstream child. If it can lend part of that same prefix to an enclosing
// sequence, update the borrowed spans just as process would.
static iree_host_size_t iree_tokenizer_segmenter_sequence_state_take_prefix(
    iree_tokenizer_segmenter_state_t* base_state) {
  iree_tokenizer_segmenter_sequence_state_t* state =
      (iree_tokenizer_segmenter_sequence_state_t*)base_state;
  const iree_tokenizer_segmenter_sequence_t* segmenter =
      (const iree_tokenizer_segmenter_sequence_t*)base_state->segmenter;
  const iree_host_size_t last = segmenter->child_count - 1;
  if (state->spans[last].kind != IREE_TOKENIZER_SEGMENTER_SPAN_OPEN) {
    return 0;
  }
  state->spans[last].start += iree_tokenizer_sequence_take_prefix(
      iree_tokenizer_segmenter_sequence_get_child_state(state, segmenter,
                                                        last));
  return iree_tokenizer_segmenter_sequence_consume(state);
}

//===----------------------------------------------------------------------===//
// VTable
//===----------------------------------------------------------------------===//

static const iree_tokenizer_segmenter_vtable_t
    iree_tokenizer_segmenter_sequence_vtable = {
        .destroy = iree_tokenizer_segmenter_sequence_destroy,
        .state_initialize = iree_tokenizer_segmenter_sequence_state_initialize,
        .state_deinitialize =
            iree_tokenizer_segmenter_sequence_state_deinitialize,
        .state_process = iree_tokenizer_segmenter_sequence_state_process,
        .state_finalize = iree_tokenizer_segmenter_sequence_state_finalize,
        .state_has_pending =
            iree_tokenizer_segmenter_sequence_state_has_pending,
        .state_take_prefix =
            iree_tokenizer_segmenter_sequence_state_take_prefix,
};
