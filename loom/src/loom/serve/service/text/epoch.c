// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/epoch.h"

#include <string.h>

iree_status_t loom_serve_text_epoch_initialize(
    iree_host_size_t span_capacity, iree_allocator_t host_allocator,
    loom_serve_text_epoch_t* out_epoch) {
  *out_epoch = (loom_serve_text_epoch_t){.host_allocator = host_allocator};
  iree_host_size_t spans = 0, results = 0, tokens = 0, positions = 0;
  iree_host_size_t limits = 0, prefill = 0, rows = 0, ready = 0;
  iree_host_size_t first = 0, continuation = 0, next_spans = 0;
  iree_host_size_t next_limits = 0;
  iree_host_size_t total = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &total,
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_span_t, &spans),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_result_t, &results),
      IREE_STRUCT_FIELD_ALIGNED(span_capacity, iree_host_size_t,
                                iree_alignof(iree_host_size_t), &positions),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_epoch_row_t, &rows),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_ready_span_t, &ready),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_packed_span_t, &first),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_packed_span_t, &continuation),
      IREE_STRUCT_FIELD(span_capacity, loom_serve_text_span_t, &next_spans),
      IREE_STRUCT_FIELD(span_capacity, int32_t, &tokens),
      IREE_STRUCT_FIELD(span_capacity, uint32_t, &limits),
      IREE_STRUCT_FIELD(span_capacity, uint32_t, &next_limits),
      IREE_STRUCT_FIELD(span_capacity, bool, &prefill)));
  uint8_t* storage = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, total, (void**)&storage));
  out_epoch->storage = storage;
  out_epoch->spans = (loom_serve_text_span_t*)(storage + spans);
  out_epoch->results = (loom_serve_text_result_t*)(storage + results);
  out_epoch->decode_tokens = (int32_t*)(storage + tokens);
  out_epoch->positions = (iree_host_size_t*)(storage + positions);
  out_epoch->output_limits = (uint32_t*)(storage + limits);
  out_epoch->prefill = (bool*)(storage + prefill);
  out_epoch->planning.rows = (loom_serve_text_epoch_row_t*)(storage + rows);
  out_epoch->planning.ready = (loom_serve_ready_span_t*)(storage + ready);
  out_epoch->planning.first = (loom_serve_packed_span_t*)(storage + first);
  out_epoch->planning.continuation =
      (loom_serve_packed_span_t*)(storage + continuation);
  out_epoch->planning.spans = (loom_serve_text_span_t*)(storage + next_spans);
  out_epoch->planning.output_limits = (uint32_t*)(storage + next_limits);
  return iree_ok_status();
}

void loom_serve_text_epoch_deinitialize(loom_serve_text_epoch_t* epoch) {
  iree_allocator_free(epoch->host_allocator, epoch->storage);
  memset(epoch, 0, sizeof(*epoch));
}

static void loom_serve_text_epoch_filter_separate(
    iree_host_size_t count, iree_host_size_t cursor,
    loom_serve_ready_span_t* ready) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t first = (cursor + i) % count;
    if (!ready[first].token_count) {
      continue;
    }
    const iree_host_size_t minimum = ready[first].minimum_count;
    for (iree_host_size_t j = 0; j < count; ++j) {
      if (ready[j].minimum_count != minimum) {
        ready[j] = (loom_serve_ready_span_t){0};
      }
    }
    return;
  }
}

// Builds first-packet readiness in compact cohort order. Reduced planning
// leaves one known token for the continuation whenever minimum admission did
// not already complete the prompt (or chunk_size + 1 tokens for constrained
// prefills so continuation never selects for a constrained row). This fixes
// continuation phase and minimum class without turning the entire prompt tail
// into an indivisible floor.
static void loom_serve_text_epoch_prepare_first_ready(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t count,
    const loom_serve_packed_span_t* first, bool retain_continuation,
    loom_serve_ready_span_t* ready) {
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t minimum = first[i].token_count;
    iree_host_size_t available = rows[i].input_count;
    if (!available) {
      available = minimum;
    } else if (retain_continuation) {
      const iree_host_size_t reserved =
          rows[i].constrained ? options->chunk_size + 1 : 1;
      if (available > minimum && available - minimum >= reserved) {
        available -= reserved;
      }
    }
    ready[i] = (loom_serve_ready_span_t){available, minimum};
  }
}

// Expands compact first-packet minima and restores producer priority in the
// complete resident domain. epoch->spans retains the compact-to-resident map.
static loom_serve_packing_plan_t loom_serve_text_epoch_expand_first(
    iree_host_size_t row_count, const loom_serve_ready_span_t* ready,
    const loom_serve_packing_admission_t* admission,
    iree_host_size_t expansion_capacity, iree_host_size_t chunk_size,
    loom_serve_packed_span_t* spans, const loom_serve_text_epoch_t* epoch) {
  const iree_host_size_t count = admission->span_count;
  loom_serve_packing_admission_t compact = *admission;
  compact.first_deferred_row = count;
  loom_serve_packing_plan_t plan = loom_serve_expand_spans(
      count, ready, &compact, expansion_capacity, chunk_size, 0, spans);
  plan.deferred = admission->first_deferred_row < row_count;
  if (plan.deferred) {
    plan.next_row = admission->first_deferred_row;
  } else {
    const iree_host_size_t previous =
        plan.next_span ? plan.next_span - 1 : count - 1;
    const iree_host_size_t following = epoch->spans[previous].row_index + 1;
    plan.next_row = following == row_count ? 0 : following;
  }
  return plan;
}

// Derives the exact following readiness from an immutable first packet. Only
// the leased first cohort can contribute to its device-fed continuation. The
// device still resolves speculative acceptance and EOS.
static bool loom_serve_text_epoch_prepare_continuation_ready(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows,
    const loom_serve_packing_plan_t* first_plan,
    const loom_serve_packed_span_t* first_spans,
    iree_host_size_t continuation_cursor, loom_serve_ready_span_t* ready) {
  const iree_host_size_t count = first_plan->span_count;
  memset(ready, 0, count * sizeof(*ready));
  if (options->continuation_epochs != 2) {
    return false;
  }
  // A solitary request finishing its prompt can publish the first token
  // immediately. Later decodes still queue a device-fed continuation.
  if (count == 1 && !first_plan->deferred && rows[0].input_count &&
      first_spans[0].token_count == rows[0].input_count &&
      options->model_mode == LOOM_SERVE_TEXT_MODE_GENERATE) {
    return false;
  }
  const iree_host_size_t width = options->draft_depth + 1;
  for (iree_host_size_t i = 0; i < count; ++i) {
    const loom_serve_packed_span_t* span = &first_spans[i];
    const loom_serve_text_epoch_row_t* row = &rows[i];
    const iree_host_size_t remaining_input =
        row->input_count ? row->input_count - span->token_count : 0;
    if (remaining_input) {
      if (!row->constrained || remaining_input > options->chunk_size) {
        ready[i] = (loom_serve_ready_span_t){remaining_input, 1};
      }
    } else if (!row->constrained) {
      const bool proposes = !row->input_count && row->output_count &&
                            options->draft_depth && span->token_count == width;
      const iree_host_size_t minimum_consumed =
          proposes ? 1 : span->token_count;
      // The first selected result consumes at least one output. Another
      // verifier needs at least two left, as in ordinary request scheduling.
      if (options->draft_depth && row->output_count > 2 &&
          options->context_capacity - row->position >=
              minimum_consumed + width) {
        ready[i] = (loom_serve_ready_span_t){width, width};
      }
    }
  }
  if (options->packing_mode == LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
    loom_serve_text_epoch_filter_separate(count, continuation_cursor, ready);
  }
  return true;
}

static void loom_serve_text_epoch_prepare_first(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows,
    const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled, bool compact_rows,
    loom_serve_text_epoch_t* epoch) {
  const iree_host_size_t count = plan->span_count;
  epoch->count = count;
  epoch->cursor = 0;
  epoch->invalid_unmasked_constraint = false;
  epoch->start.serial = 0;
  epoch->start.time = 0;
  memset(epoch->results, 0, count * sizeof(*epoch->results));
  memset(epoch->output_limits, 0, count * sizeof(*epoch->output_limits));
  loom_serve_text_span_t* spans = epoch->spans;
  int32_t* decode_tokens = epoch->decode_tokens;
  iree_host_size_t* positions = epoch->positions;
  uint32_t* output_limits = epoch->output_limits;
  iree_host_size_t proposal_count = 0;
  iree_host_size_t prefill_token_count = 0;
  const iree_host_size_t width = options->draft_depth + 1;
  const iree_host_size_t output_capacity =
      iree_min(width * options->continuation_epochs,
               LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
  for (iree_host_size_t i = 0; i < count; ++i) {
    const iree_host_size_t row =
        compact_rows ? spans[i].row_index : scheduled[i].row_index;
    const loom_serve_text_epoch_row_t* input = &rows[i];
    const bool prefill = input->input_count != 0;
    epoch->prefill[i] = prefill;
    prefill_token_count += prefill ? scheduled[i].token_count : 0;
    const bool select =
        options->model_mode == LOOM_SERVE_TEXT_MODE_GENERATE &&
        (!prefill || scheduled[i].token_count == input->input_count);
    positions[i] = input->position;
    if (!prefill) {
      decode_tokens[i] = input->token;
      if (options->draft_depth && scheduled[i].token_count == width) {
        ++proposal_count;
        output_limits[i] =
            (uint32_t)iree_min(output_capacity, input->output_count);
      }
    }
    if (input->constrained && select && !input->token_mask) {
      epoch->invalid_unmasked_constraint = true;
    }
    spans[i] = (loom_serve_text_span_t){
        .row_index = row,
        .token_count = scheduled[i].token_count,
        .token_ids = prefill ? input->input_tokens : &decode_tokens[i],
        .flags = (select ? LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT : 0) |
                 (output_limits[i] ? LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE : 0),
        .input_offset = prefill ? input->input_offset : 0,
        .media = prefill ? input->media : NULL,
        .token_mask = select ? input->token_mask : NULL,
    };
  }
  epoch->input_count = plan->token_count;
  epoch->proposal_count = proposal_count;
  epoch->prefill_token_count = prefill_token_count;
}

static iree_host_size_t loom_serve_text_epoch_prepare_continuation(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_plan_t* first_plan,
    const loom_serve_packing_plan_t* next,
    const loom_serve_packed_span_t* scheduled, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* out_continuation) {
  const iree_host_size_t next_count = next->span_count;
  const loom_serve_text_span_t* spans = epoch->spans;
  const uint32_t* output_limits = epoch->output_limits;
  const loom_serve_ready_span_t* ready = epoch->planning.ready;
  loom_serve_text_span_t* next_spans = epoch->planning.spans;
  uint32_t* next_limits = epoch->planning.output_limits;
  const iree_host_size_t width = options->draft_depth + 1;
  const iree_host_size_t prefill_credit =
      iree_min(width + 1, LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
  epoch->continuation_token_count = next->token_count;
  for (iree_host_size_t i = 0; i < next_count; ++i) {
    const iree_host_size_t first = scheduled[i].row_index;
    const iree_host_size_t row = spans[first].row_index;
    const bool speculative = ready[first].minimum_count > 1;
    const bool select =
        speculative || scheduled[i].token_count == ready[first].token_count;
    if (rows[first].constrained && (speculative || select)) {
      epoch->invalid_unmasked_constraint = true;
    }
    next_spans[i] = (loom_serve_text_span_t){
        .row_index = row,
        .token_count = scheduled[i].token_count,
        .token_ids = speculative
                         ? NULL
                         : rows[first].input_tokens + spans[first].token_count,
        .flags = (select ? LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT : 0) |
                 (speculative ? LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE : 0),
        .input_offset =
            speculative ? 0
                        : rows[first].input_offset + spans[first].token_count,
        .media = speculative ? NULL : rows[first].media,
        .token_mask = NULL,
    };
    const iree_host_size_t credit =
        output_limits[first] ? output_limits[first] : prefill_credit;
    next_limits[i] =
        speculative ? (uint32_t)iree_min(credit, rows[first].output_count) : 0;
  }
  *out_continuation = (loom_serve_text_continuation_t){
      .span_count = next_count,
      .spans = next_spans,
      .output_limits = next_limits,
  };
  if (!next_count || first_plan->deferred) {
    return first_plan->next_row;
  }
  if (next->deferred) {
    return spans[next->next_row].row_index;
  }
  // The continuation's row domain is the first cohort. Advance after its
  // rotation owner in the full resident domain, preserving newly ready gaps.
  const iree_host_size_t previous =
      next->next_row ? next->next_row - 1 : first_plan->span_count - 1;
  const iree_host_size_t following = spans[previous].row_index + 1;
  return following == row_count ? 0 : following;
}

static void loom_serve_text_epoch_finish(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_epoch_t* epoch) {
  uint32_t* output_limits = epoch->output_limits;
  const iree_host_size_t width = options->draft_depth + 1;
  if (!continuation->span_count) {
    for (iree_host_size_t i = 0; i < epoch->count; ++i) {
      output_limits[i] = (uint32_t)iree_min(output_limits[i], width);
    }
  }
  iree_host_size_t continued_prefill_count = 0;
  for (iree_host_size_t i = 0; i < continuation->span_count; ++i) {
    continued_prefill_count +=
        continuation->output_limits[i] ? 0 : continuation->spans[i].token_count;
  }
  epoch->device_epochs = continuation->span_count ? 2 : 1;
  epoch->continued_prefill_count = continued_prefill_count;
  epoch->prefill_token_count += continued_prefill_count;
}

loom_serve_text_publication_admission_t loom_serve_text_epoch_admit(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_admission_t* first,
    const loom_serve_packed_span_t* first_spans,
    loom_serve_text_epoch_t* epoch) {
  const iree_host_size_t count = first->span_count;
  loom_serve_packed_span_t* first_minima = epoch->planning.first;
  for (iree_host_size_t i = 0; i < count; ++i) {
    epoch->spans[i].row_index = first_spans[i].row_index;
    first_minima[i] = (loom_serve_packed_span_t){i, first_spans[i].token_count};
  }

  loom_serve_ready_span_t* ready = epoch->planning.ready;
  loom_serve_packed_span_t* next = epoch->planning.continuation;
  loom_serve_text_epoch_prepare_first_ready(options, rows, count, first_minima,
                                            /*retain_continuation=*/false,
                                            ready);
  memcpy(next, first_minima, count * sizeof(*next));
  const loom_serve_packing_plan_t wide_first =
      loom_serve_text_epoch_expand_first(
          row_count, ready, first,
          options->token_capacity - first->minimum_token_count,
          options->chunk_size, next, epoch);
  const bool has_wide_continuation =
      loom_serve_text_epoch_prepare_continuation_ready(
          options, rows, &wide_first, next, wide_first.next_span, ready);
  loom_serve_text_epoch_prepare_first(options, rows, &wide_first, next,
                                      /*compact_rows=*/true, epoch);
  loom_serve_packing_plan_t wide_next = {0};
  if (has_wide_continuation) {
    wide_next = loom_serve_pack_spans(
        count, ready, options->token_capacity, options->span_capacity,
        options->chunk_size, wide_first.next_span, next);
  }
  loom_serve_text_continuation_t wide_continuation;
  const iree_host_size_t wide_next_row =
      loom_serve_text_epoch_prepare_continuation(options, rows, row_count,
                                                 &wide_first, &wide_next, next,
                                                 epoch, &wide_continuation);
  loom_serve_text_epoch_finish(options, &wide_continuation, epoch);

  loom_serve_text_publication_admission_t admission = {
      .first = *first,
      .device_epoch_count = wide_continuation.span_count ? 2 : 1,
      .minimum_token_count = first->minimum_token_count,
      .maximum_token_count = wide_first.token_count + wide_next.token_count,
      .wide_continuation_span_count = wide_continuation.span_count,
      .wide_next_row = wide_next_row,
  };

  loom_serve_text_epoch_prepare_first_ready(options, rows, count, first_minima,
                                            options->continuation_epochs == 2,
                                            ready);
  memcpy(next, first_minima, count * sizeof(*next));
  const loom_serve_packing_plan_t reduced_endpoint =
      loom_serve_text_epoch_expand_first(
          row_count, ready, first,
          options->token_capacity - first->minimum_token_count,
          options->chunk_size, next, epoch);
  admission.continuation_cursor = reduced_endpoint.next_span;
  loom_serve_packing_plan_t reduced_floor = reduced_endpoint;
  reduced_floor.token_count = first->minimum_token_count;
  const bool has_reduced_continuation =
      loom_serve_text_epoch_prepare_continuation_ready(
          options, rows, &reduced_floor, first_minima,
          admission.continuation_cursor, ready);
  if (has_reduced_continuation) {
    admission.continuation = loom_serve_admit_spans(
        count, ready, options->token_capacity, options->span_capacity,
        admission.continuation_cursor, next);
    admission.minimum_token_count += admission.continuation.minimum_token_count;
  }
  if (admission.minimum_token_count > admission.maximum_token_count) {
    admission.minimum_token_count = admission.maximum_token_count;
  }
  return admission;
}

iree_host_size_t loom_serve_text_epoch_prepare_publication(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_text_publication_admission_t* admission,
    iree_host_size_t token_limit, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* continuation) {
  if (token_limit == admission->maximum_token_count) {
    *continuation = (loom_serve_text_continuation_t){
        .span_count = admission->wide_continuation_span_count,
        .spans = epoch->planning.spans,
        .output_limits = epoch->planning.output_limits,
    };
    return admission->wide_next_row;
  }

  const iree_host_size_t count = admission->first.span_count;
  loom_serve_packed_span_t* first = epoch->planning.first;
  loom_serve_packed_span_t* next = epoch->planning.continuation;
  loom_serve_ready_span_t* ready = epoch->planning.ready;
  loom_serve_text_epoch_prepare_first_ready(
      options, rows, count, first, options->continuation_epochs == 2, ready);
  iree_host_size_t remaining = token_limit - admission->minimum_token_count;
  const iree_host_size_t first_capacity =
      options->token_capacity - admission->first.minimum_token_count;
  const iree_host_size_t first_expansion = iree_min(remaining, first_capacity);
  const loom_serve_packing_plan_t first_plan =
      loom_serve_text_epoch_expand_first(row_count, ready, &admission->first,
                                         first_expansion, options->chunk_size,
                                         first, epoch);
  remaining -= first_plan.token_count - admission->first.minimum_token_count;
  const bool has_continuation =
      loom_serve_text_epoch_prepare_continuation_ready(
          options, rows, &first_plan, first, admission->continuation_cursor,
          ready);
  loom_serve_text_epoch_prepare_first(options, rows, &first_plan, first,
                                      /*compact_rows=*/true, epoch);
  loom_serve_packing_plan_t next_plan = {0};
  if (has_continuation) {
    const iree_host_size_t continuation_capacity =
        options->token_capacity - admission->continuation.minimum_token_count;
    next_plan = loom_serve_expand_spans(
        count, ready, &admission->continuation,
        iree_min(remaining, continuation_capacity), options->chunk_size,
        admission->continuation_cursor, next);
  }
  const iree_host_size_t next_row = loom_serve_text_epoch_prepare_continuation(
      options, rows, row_count, &first_plan, &next_plan, next, epoch,
      continuation);
  loom_serve_text_epoch_finish(options, continuation, epoch);
  return next_row;
}

iree_host_size_t loom_serve_text_epoch_prepare(
    const loom_serve_text_epoch_options_t* options,
    const loom_serve_text_epoch_row_t* rows, iree_host_size_t row_count,
    const loom_serve_packing_plan_t* plan,
    const loom_serve_packed_span_t* scheduled, loom_serve_text_epoch_t* epoch,
    loom_serve_text_continuation_t* continuation) {
  loom_serve_text_epoch_prepare_first(options, rows, plan, scheduled,
                                      /*compact_rows=*/false, epoch);
  loom_serve_ready_span_t* ready = epoch->planning.ready;
  const bool has_continuation =
      loom_serve_text_epoch_prepare_continuation_ready(
          options, rows, plan, scheduled, plan->next_span, ready);
  loom_serve_packing_plan_t next = {0};
  loom_serve_packed_span_t* next_spans = epoch->planning.continuation;
  if (has_continuation) {
    next =
        loom_serve_pack_spans(plan->span_count, ready, options->token_capacity,
                              options->span_capacity, options->chunk_size,
                              plan->next_span, next_spans);
  }
  const iree_host_size_t next_row = loom_serve_text_epoch_prepare_continuation(
      options, rows, row_count, plan, &next, next_spans, epoch, continuation);
  loom_serve_text_epoch_finish(options, continuation, epoch);
  return next_row;
}

iree_status_t loom_serve_text_epoch_try_submit(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation,
    loom_runtime_residency_admission_t* out_admission,
    loom_serve_text_capture_snapshot_t** out_snapshot,
    loom_runtime_execution_frontier_t* out_frontier) {
  if (epoch->invalid_unmasked_constraint) {
    return iree_make_status(
        IREE_STATUS_INTERNAL,
        "constrained selecting epoch span is missing its token mask");
  }
  if (mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    if (out_snapshot) {
      return loom_serve_text_model_try_submit_snapshot(
          model, epoch->count, epoch->spans, out_admission, out_snapshot,
          out_frontier);
    }
    const bool verifies = epoch->proposal_count || epoch->device_epochs == 2;
    return loom_serve_text_model_try_submit_epoch(
        model, epoch->count, epoch->spans,
        verifies ? epoch->output_limits : NULL,
        continuation->span_count ? continuation : NULL, out_admission, NULL,
        out_frontier);
  }
  const loom_serve_text_span_t* span = &epoch->spans[epoch->cursor];
  if (span->media || span->token_mask) {
    return loom_serve_text_model_try_submit_epoch(
        model, 1, span, NULL, NULL, out_admission, NULL, out_frontier);
  }
  loom_serve_text_row_t* row =
      loom_serve_text_model_row(model, span->row_index);
  if (epoch->prefill[epoch->cursor] ||
      mode == LOOM_SERVICE_TEXT_SCHEDULE_MATCHED) {
    return loom_serve_text_row_try_submit_prefill(
        row, span->token_count, span->token_ids, out_admission, out_frontier);
  }
  return loom_serve_text_row_try_submit_decode(row, out_admission,
                                               out_frontier);
}

iree_status_t loom_serve_text_epoch_submit(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    const loom_serve_text_epoch_t* epoch,
    const loom_serve_text_continuation_t* continuation,
    loom_serve_text_capture_snapshot_t** out_snapshot,
    loom_runtime_execution_frontier_t* out_frontier) {
  loom_runtime_residency_admission_t admission;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_epoch_try_submit(model, mode, epoch, continuation,
                                       &admission, out_snapshot, out_frontier));
  if (admission != LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "model residency is waiting for capacity");
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_epoch_complete(
    loom_serve_text_model_t* model, loom_service_text_schedule_mode_t mode,
    loom_serve_text_epoch_t* epoch) {
  if (mode == LOOM_SERVICE_TEXT_SCHEDULE_PACKED) {
    return loom_serve_text_model_complete_epoch(model, epoch->results);
  }
  const loom_serve_text_span_t* span = &epoch->spans[epoch->cursor];
  if (span->media || span->token_mask) {
    IREE_RETURN_IF_ERROR(loom_serve_text_model_complete_epoch(
        model, &epoch->results[epoch->cursor]));
    ++epoch->cursor;
    return iree_ok_status();
  }
  loom_serve_text_row_t* row =
      loom_serve_text_model_row(model, span->row_index);
  IREE_RETURN_IF_ERROR(loom_serve_text_row_complete_step(row));
  loom_serve_text_result_t* result = &epoch->results[epoch->cursor];
  result->consumed_count = (uint32_t)span->token_count;
  result->known_count = (uint32_t)span->token_count;
  if (iree_any_bit_set(span->flags, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT)) {
    result->output_count = 1;
    result->tokens[0] = loom_serve_text_row_token(row);
  }
  ++epoch->cursor;
  return iree_ok_status();
}
