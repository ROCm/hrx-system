// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_control.h"

#include <inttypes.h>

struct loom_serve_text_ring_control_t {
  // Allocator owning this record and its control table.
  iree_allocator_t host_allocator;
  // Ring membership the controls were opened through.
  loom_serve_text_shard_t shard;
  // Owned client delivery, ended once every shard has settled.
  loom_serve_text_checkpoint_consumer_t consumer;
  // Validated operation, borrowed from the client's request.
  loom_serve_text_checkpoint_request_t request;
  // Delivery receipt of the client call.
  loom_serve_text_receipt_t receipt;
  // The shards' outcomes were read and the controls that produced them closed.
  bool settled;
  // First refusal or disagreement, owned until the control is freed.
  iree_status_t failure;
  // Agreed result, meaningful when failure is OK.
  loom_serve_text_checkpoint_result_t result;
  // Shards that took a pin the ring is withdrawing, as a membership set.
  uint64_t owed;
  // The pin is reopened once its withdrawal completes.
  bool retry;
  // One open control per shard, or NULL where none is outstanding.
  loom_serve_text_checkpoint_control_t* controls[];
};

static void loom_serve_text_ring_control_close(
    loom_serve_text_ring_control_t* control) {
  for (iree_host_size_t i = 0; i < control->shard.count; ++i) {
    loom_serve_text_checkpoint_control_close(control->controls[i]);
    control->controls[i] = NULL;
  }
}

static void loom_serve_text_ring_control_free(
    loom_serve_text_ring_control_t** control) {
  iree_status_free((*control)->failure);
  iree_allocator_free((*control)->host_allocator, *control);
  *control = NULL;
}

static iree_status_t loom_serve_text_ring_control_open_all(
    loom_serve_text_ring_control_t* control, bool* out_opened) {
  iree_status_t status = iree_ok_status();
  iree_host_size_t opened = 0;
  while (opened < control->shard.count && iree_status_is_ok(status)) {
    status = control->shard.vtable->open_checkpoint(
        control->shard.self, opened, &control->request,
        &control->controls[opened]);
    if (!control->controls[opened]) {
      break;
    }
    ++opened;
  }
  *out_opened = opened == control->shard.count;
  if (!*out_opened) {
    loom_serve_text_ring_control_close(control);
  }
  return status;
}

iree_status_t loom_serve_text_ring_control_open(
    const loom_serve_text_shard_t* shard,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_consumer_t consumer,
    loom_serve_text_receipt_t receipt, iree_allocator_t host_allocator,
    loom_serve_text_ring_control_t** out_control) {
  *out_control = NULL;
  loom_serve_text_ring_control_t* control = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator,
      sizeof(*control) + shard->count * sizeof(control->controls[0]),
      (void**)&control));
  control->host_allocator = host_allocator;
  control->shard = *shard;
  control->consumer = consumer;
  control->request = *request;
  control->receipt = receipt;
  bool opened = false;
  iree_status_t status =
      loom_serve_text_ring_control_open_all(control, &opened);
  if (!opened) {
    iree_allocator_free(host_allocator, control);
    return status;
  }
  *out_control = control;
  return iree_ok_status();
}

static iree_status_t loom_serve_text_ring_control_agree(
    const loom_serve_text_ring_control_t* control, uint64_t* out_succeeded,
    loom_serve_text_checkpoint_result_t* out_result) {
  *out_succeeded = 0;
  *out_result = (loom_serve_text_checkpoint_result_t){0};
  iree_status_t failure = iree_ok_status();
  for (iree_host_size_t i = 0; i < control->shard.count; ++i) {
    iree_status_t status =
        loom_serve_text_checkpoint_control_status(control->controls[i]);
    const loom_serve_text_checkpoint_result_t* result =
        loom_serve_text_checkpoint_control_result(control->controls[i]);
    if (iree_status_is_ok(status) && result) {
      if (!*out_succeeded) {
        out_result->position = result->position;
      } else if (result->position != out_result->position) {
        status = iree_make_status(
            IREE_STATUS_INTERNAL,
            "shard %" PRIhsz " holds checkpoint '%.*s' at position %" PRIhsz
            " but an earlier shard of its ring holds it at %" PRIhsz,
            i, (int)control->request.name.size, control->request.name.data,
            result->position, out_result->position);
      }
      out_result->host_bytes += result->host_bytes;
      *out_succeeded |= UINT64_C(1) << i;
    }
    if (!iree_status_is_ok(status) && iree_status_is_ok(failure)) {
      failure = iree_status_annotate_f(
          status, "on shard %" PRIhsz " of its ring", i);
    } else {
      iree_status_free(status);
    }
  }
  return failure;
}

static void loom_serve_text_ring_control_settle(
    loom_serve_text_ring_control_t* control) {
  uint64_t succeeded = 0;
  control->failure =
      loom_serve_text_ring_control_agree(control, &succeeded, &control->result);
  const bool withdraws =
      control->request.action == LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN &&
      !iree_status_is_ok(control->failure);
  control->owed = withdraws ? succeeded : 0;
  control->retry =
      withdraws && succeeded &&
      iree_status_is_failed_precondition(control->failure) &&
      control->consumer.is_open(control->consumer.self);
  loom_serve_text_ring_control_close(control);
  control->settled = true;
}

static void loom_serve_text_ring_control_withdraw(
    loom_serve_text_ring_control_t* control) {
  const loom_serve_text_checkpoint_request_t release = {
      .action = LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE,
      .name = control->request.name};
  for (iree_host_size_t i = 0; i < control->shard.count; ++i) {
    const uint64_t bit = UINT64_C(1) << i;
    if (!(control->owed & bit)) {
      continue;
    }
    if (control->controls[i]) {
      if (loom_serve_text_checkpoint_control_is_complete(
              control->controls[i])) {
        loom_serve_text_checkpoint_control_close(control->controls[i]);
        control->controls[i] = NULL;
        control->owed &= ~bit;
      }
      continue;
    }
    iree_status_t status = control->shard.vtable->open_checkpoint(
        control->shard.self, i, &release, &control->controls[i]);
    if (!iree_status_is_ok(status)) {
      iree_status_free(status);
      control->owed &= ~bit;
    }
  }
}

static void loom_serve_text_ring_control_reopen(
    loom_serve_text_ring_control_t* control) {
  bool opened = false;
  iree_status_t status =
      loom_serve_text_ring_control_open_all(control, &opened);
  if (opened) {
    iree_status_free(control->failure);
    control->failure = iree_ok_status();
    control->settled = false;
    control->retry = false;
  } else if (!iree_status_is_ok(status)) {
    control->retry = false;
  }
  iree_status_free(status);
}

iree_status_t loom_serve_text_ring_control_advance(
    loom_serve_text_ring_control_t** control,
    loom_serve_text_telemetry_t* telemetry, iree_string_builder_t* scratch) {
  loom_serve_text_ring_control_t* self = *control;
  for (iree_host_size_t i = 0; i < self->shard.count; ++i) {
    if (self->controls[i] &&
        !loom_serve_text_checkpoint_control_is_complete(self->controls[i])) {
      return iree_ok_status();
    }
  }
  if (!self->settled) {
    loom_serve_text_ring_control_settle(self);
  }
  loom_serve_text_ring_control_withdraw(self);
  if (self->owed) {
    return iree_ok_status();
  }
  if (self->retry) {
    loom_serve_text_ring_control_reopen(self);
    return iree_ok_status();
  }
  const loom_serve_text_checkpoint_consumer_t consumer = self->consumer;
  iree_status_t status = iree_ok_status();
  if (!iree_status_is_ok(self->failure)) {
    status = consumer.end(consumer.self, &self->request, NULL, self->failure,
                          telemetry, &self->receipt, scratch);
  } else if (consumer.is_open(consumer.self)) {
    status = consumer.end(consumer.self, &self->request, &self->result,
                          iree_ok_status(), telemetry, &self->receipt, scratch);
  } else {
    consumer.abort(consumer.self, LOOM_SERVICE_TELEMETRY_CANCELLED,
                   iree_status_from_code(IREE_STATUS_CANCELLED), telemetry,
                   &self->receipt);
  }
  loom_serve_text_ring_control_free(control);
  return status;
}

void loom_serve_text_ring_control_abort(
    loom_serve_text_ring_control_t** control,
    loom_serve_text_telemetry_t* telemetry) {
  if (!*control) {
    return;
  }
  loom_serve_text_ring_control_t* self = *control;
  loom_serve_text_ring_control_close(self);
  const bool failed = !iree_status_is_ok(telemetry->failure);
  self->consumer.abort(
      self->consumer.self,
      failed ? LOOM_SERVICE_TELEMETRY_FAILED : LOOM_SERVICE_TELEMETRY_CANCELLED,
      failed ? telemetry->failure
             : iree_status_from_code(IREE_STATUS_CANCELLED),
      telemetry, &self->receipt);
  loom_serve_text_ring_control_free(control);
}
