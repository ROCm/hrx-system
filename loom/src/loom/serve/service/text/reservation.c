// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/reservation.h"

#include <string.h>

#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/reservation_plan.h"
#include "loom/serve/service/text/retention.h"

typedef struct loom_serve_text_reserve_context_t {
  // Exact attempt whose logical requirements are already retained.
  const loom_serve_text_reservation_t* reservation;
  // This synchronous attempt is discarded after denial; IDs may be reselected.
  bool replan;
  // Caller-owned result, distinct from a local logical-ID shortage.
  loom_serve_text_reserve_result_t* result;
} loom_serve_text_reserve_context_t;

static iree_status_t loom_serve_text_forecast_state(
    void* user_data, loom_runtime_residency_projection_t* out_projection) {
  const loom_serve_text_reserve_context_t* context = user_data;
  return loom_serve_text_retention_forecast(context->reservation->row->model,
                                            context->reservation->state,
                                            context->replan, out_projection);
}

// ABI 1 reserves a whole bucket even for a partially filled epoch. Ask the
// same selector used at submission how large each epoch could become.
static iree_status_t loom_serve_text_packet_records(
    const loom_serve_text_model_t* model, uint32_t capacity, uint64_t tokens,
    uint64_t* out_records) {
  *out_records = iree_min(capacity, tokens);
  if (model->source.v1 && tokens && tokens < capacity) {
    const int32_t count = (int32_t)iree_min(tokens, model->token_capacity);
    const bool continues = capacity > model->token_capacity;
    loom_serve_text_packet_operands_t first, next;
    IREE_RETURN_IF_ERROR(loom_serve_text_v1_select_packets(
        model->source.v1, count, 1, continues ? count : 0, continues ? 1 : 0,
        &first, &next));
    *out_records = (uint64_t)first.capacity + next.capacity;
  }
  return iree_ok_status();
}

// One publication may interleave features from several admitted rows. Charge
// the records once and cap the gathered payload by what fits in those slots.
static iree_status_t loom_serve_text_admission_packet(
    const loom_serve_text_reservation_t* reservation,
    iree_hal_pool_reservation_request_t* out_input) {
  const loom_serve_text_model_t* model = reservation->row->model;
  if (!reservation->media.total_bytes && !model->media_row_count) {
    return iree_ok_status();
  }
  uint64_t remaining =
      reservation->state->extent - reservation->state->position;
  if (reservation->record_count) {
    remaining = iree_min(remaining, reservation->record_count);
  }
  uint64_t total = reservation->media.total_bytes;
  uint64_t largest = reservation->media.maximum_row_bytes;
  for (iree_host_size_t i = 0; i < model->row_count; ++i) {
    const loom_serve_text_row_t* row = model->rows[i];
    if (row->state->reserved_extent) {
      remaining += row->state->reserved_extent - row->state->position;
      total += row->media.total_bytes;
      largest = iree_max(largest, row->media.maximum_row_bytes);
    }
  }
  // Every additional row passes through this admission, including text-only
  // peers sharing the packet.
  const uint32_t capacity =
      iree_max(reservation->record_capacity, model->media_record_capacity);
  uint64_t records = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_packet_records(model, capacity, remaining, &records));
  const uint64_t payload =
      iree_min(total, iree_min(remaining, capacity) * largest);
  const uint64_t length = records * LOOM_SERVE_TEXT_MEDIA_PACKET_RECORD_BYTES +
                          iree_min(payload, UINT32_MAX);
  *out_input = loom_serve_text_media_packet(iree_min(length, UINT32_MAX));
  return iree_ok_status();
}

static iree_status_t loom_serve_text_admit_state(
    void* user_data, iree_host_size_t range_count,
    const loom_runtime_memory_range_t* ranges, iree_hal_semaphore_t* readiness,
    uint64_t value, loom_runtime_memory_admission_t* out_admission,
    loom_runtime_memory_operation_t** out_operation) {
  loom_serve_text_reserve_context_t* context = user_data;
  loom_runtime_residency_forecast_t forecast = {
      .self = context,
      .query = loom_serve_text_forecast_state,
  };
  IREE_RETURN_IF_ERROR(
      loom_serve_text_admission_packet(context->reservation, &forecast.input));
  loom_serve_text_row_t* row = context->reservation->row;
  loom_runtime_residency_admission_t admission;
  const iree_status_t status = loom_runtime_residency_try_admit_state(
      row->model->residency, range_count, ranges, &forecast, readiness, value,
      &admission, out_operation);
  switch (admission) {
    case LOOM_RUNTIME_RESIDENCY_ADMISSION_CAPACITY:
      *context->result = LOOM_SERVE_TEXT_RESERVE_CAPACITY;
      *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_CAPACITY;
      break;
    case LOOM_RUNTIME_RESIDENCY_ADMISSION_DEFERRED:
      *context->result = LOOM_SERVE_TEXT_RESERVE_DEFERRED;
      *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_DEFERRED;
      break;
    case LOOM_RUNTIME_RESIDENCY_ADMISSION_ACQUIRED:
      if (context->reservation->media.total_bytes) {
        row->media = context->reservation->media;
        ++row->model->media_row_count;
        row->model->media_record_capacity =
            context->reservation->record_capacity;
      }
      *context->result = LOOM_SERVE_TEXT_RESERVE_ACQUIRED;
      *out_admission = LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE;
      break;
  }
  return status;
}

iree_status_t loom_serve_text_reservation_prepare(
    loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    loom_serve_text_checkpoint_t* checkpoint, iree_host_size_t extent,
    loom_serve_text_reservation_t* out_reservation) {
  *out_reservation = (loom_serve_text_reservation_t){0};
  const iree_host_size_t block_size = row->model->state.storage.block_size;
  const iree_host_size_t maximum =
      iree_host_size_ceil_div(row->model->context_capacity, block_size) *
      block_size;
  if ((mode != LOOM_SERVE_TEXT_RESERVE_FRESH &&
       mode != LOOM_SERVE_TEXT_RESERVE_CONTINUE &&
       mode != LOOM_SERVE_TEXT_RESERVE_CHECKPOINT) ||
      ((checkpoint != NULL) != (mode == LOOM_SERVE_TEXT_RESERVE_CHECKPOINT)) ||
      (checkpoint && checkpoint->model != row->model) || !extent ||
      extent > maximum ||
      (checkpoint && extent < checkpoint->state->position) ||
      (mode == LOOM_SERVE_TEXT_RESERVE_CONTINUE &&
       extent < row->state->position)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid text completion reservation");
  }
  if (row->state->reserved_extent ||
      (mode == LOOM_SERVE_TEXT_RESERVE_CONTINUE && row->state->snapshot)) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "reservation requires an idle resident frontier");
  }
  loom_serve_text_state_reservation_t* state = NULL;
  // One cold restore installs the endpoint's newly selected physical IDs.
  // Another plan can share it after that restore has completed, not before.
  if (checkpoint && checkpoint->reservations && checkpoint->state->snapshot) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_state_row_prepare_reserve(
      row->state, mode, checkpoint ? checkpoint->state : NULL, extent, &state));
  if (state) {
    loom_serve_text_checkpoint_retain(checkpoint);
    if (checkpoint) {
      ++checkpoint->reservations;
    }
    *out_reservation = (loom_serve_text_reservation_t){
        .row = row, .state = state, .checkpoint = checkpoint, .mode = mode};
  }
  return iree_ok_status();
}

iree_status_t loom_serve_text_reservation_memory_footprint(
    const loom_serve_text_reservation_t* reservation, uint64_t* out_bytes) {
  *out_bytes = 0;
  uint64_t state_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_serve_text_state_reservation_footprint(
      reservation->state, &state_bytes));
  const loom_serve_text_model_t* model = reservation->row->model;
  uint64_t records = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_text_packet_records(model, reservation->record_capacity,
                                     reservation->record_count, &records));
  const uint64_t extents[] = {
      loom_runtime_residency_activation_footprint(model->residency),
      state_bytes,
      loom_runtime_module_workspace_requirement(model->control.native_module)
          .allocation_size,
      records * LOOM_SERVE_TEXT_MEDIA_PACKET_RECORD_BYTES,
  };
  uint64_t bytes = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(extents); ++i) {
    bytes += iree_min(extents[i], UINT64_MAX - bytes);
  }
  *out_bytes = bytes;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_reservation_submit_plan(
    loom_serve_text_reservation_t* reservation, bool replan,
    loom_serve_text_reserve_result_t* out_result,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_result = LOOM_SERVE_TEXT_RESERVE_STATE_CAPACITY;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_serve_text_row_t* row = reservation->row;
  const loom_serve_text_checkpoint_t* checkpoint = reservation->checkpoint;
  loom_serve_text_reserve_context_t context = {
      .reservation = reservation,
      .replan = replan,
      .result = out_result,
  };
  loom_runtime_memory_admission_t admission;
  IREE_RETURN_IF_ERROR(loom_serve_text_state_reservation_submit(
      reservation->state, loom_serve_text_admit_state, &context, &admission));
  if (admission == LOOM_RUNTIME_MEMORY_ADMISSION_AVAILABLE) {
    if (reservation->mode == LOOM_SERVE_TEXT_RESERVE_FRESH) {
      row->has_prediction = false;
      memset(&row->transfer, 0, sizeof(row->transfer));
      memset(&row->metrics, 0, sizeof(row->metrics));
    } else if (checkpoint) {
      row->has_prediction = checkpoint->has_prediction;
      memset(&row->transfer, 0, sizeof(row->transfer));
      row->transfer.token = checkpoint->token;
      row->transfer.progress[0] = checkpoint->has_prediction;
      row->transfer.progress[7] =
          checkpoint->has_prediction &&
          checkpoint->token == row->model->source.eos_token;
    }
  }
  *out_frontier = loom_runtime_execution_frontier(row->model->execution);
  return iree_ok_status();
}

iree_status_t loom_serve_text_reservation_submit(
    loom_serve_text_reservation_t* reservation,
    loom_serve_text_reserve_result_t* out_result,
    loom_runtime_execution_frontier_t* out_frontier) {
  return loom_serve_text_reservation_submit_plan(reservation, false, out_result,
                                                 out_frontier);
}

iree_status_t loom_serve_text_row_submit_reserve(
    loom_serve_text_row_t* row, loom_serve_text_reserve_mode_t mode,
    const loom_serve_text_checkpoint_t* checkpoint, iree_host_size_t extent,
    loom_serve_text_reserve_result_t* out_result,
    loom_runtime_execution_frontier_t* out_frontier) {
  *out_result = LOOM_SERVE_TEXT_RESERVE_STATE_CAPACITY;
  *out_frontier = (loom_runtime_execution_frontier_t){0};
  loom_serve_text_reservation_t reservation;
  IREE_RETURN_IF_ERROR(loom_serve_text_reservation_prepare(
      row, mode, (loom_serve_text_checkpoint_t*)checkpoint, extent,
      &reservation));
  iree_status_t status = iree_ok_status();
  if (reservation.state) {
    status = loom_serve_text_reservation_submit_plan(&reservation, true,
                                                     out_result, out_frontier);
  }
  loom_serve_text_reservation_deinitialize(&reservation);
  return status;
}

void loom_serve_text_reservation_deinitialize(
    loom_serve_text_reservation_t* reservation) {
  loom_serve_text_state_reservation_free(reservation->state);
  if (reservation->checkpoint) {
    --reservation->checkpoint->reservations;
  }
  loom_serve_text_checkpoint_release(reservation->checkpoint);
  *reservation = (loom_serve_text_reservation_t){0};
}

void loom_serve_text_row_release_media(loom_serve_text_row_t* row) {
  if (row->media.total_bytes) {
    row->media = (loom_serve_text_media_payload_t){0};
    if (!--row->model->media_row_count) {
      row->model->media_record_capacity = 0;
      loom_runtime_residency_release_input(row->model->residency);
    }
  }
}
