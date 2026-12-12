// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/service/execution_reconfiguration.h"

struct loom_service_execution_reconfiguration_t {
  // Allocator owning this policy and captured native-provider locators.
  iree_allocator_t host_allocator;
  // Borrowed live model through every candidate job and payload release.
  loom_service_execution_update_t update;
  // Owned immutable compiled choices; contains no service selection policy.
  loom_runtime_variant_pool_t* pool;
  // Borrowed wake target, installed on the same serialized owner.
  loom_runtime_wake_callback_t observer;
  // Acquired choice currently used by subsequent service invocations.
  loom_runtime_variant_entry_t* selected;
  // First captured compilation awaiting admission by the service owner.
  struct loom_service_execution_reconfiguration_job_t* pending_head;
  // Last queued compilation; NULL when no construction awaits admission.
  struct loom_service_execution_reconfiguration_job_t* pending_tail;
  // One accepted policy change, applied only at the service's quiescent
  // boundary.
  struct {
    // Acquired ready candidate; NULL means no accepted selection.
    loom_runtime_variant_entry_t* entry;
    // Terminal owner-thread notification, never a model callback thread.
    loom_service_variant_selection_fn_t completion;
    // Borrowed caller state until completion, including shutdown cancellation.
    void* user_data;
  } selection;
  // Irrevocable shutdown intent; compilation retirement is independent.
  bool stopping;
};

typedef struct loom_service_execution_reconfiguration_job_t {
  // Allocator retained independently of service retirement.
  iree_allocator_t host_allocator;
  // Next captured compilation, used only before worker submission.
  struct loom_service_execution_reconfiguration_job_t* next;
  // Stable pending entry, published only after the job relinquishes inputs.
  loom_runtime_variant_entry_t* entry;
  // Owned provider locators, filesystem base and retained package, independent
  // of HTTP. Resolution stays with the source reader so relative file bases
  // and package namespaces keep their original meaning.
  loom_runtime_sources_t* sources;
} loom_service_execution_reconfiguration_job_t;

static void loom_service_execution_reconfiguration_job_free(
    loom_service_execution_reconfiguration_job_t* job) {
  loom_runtime_sources_free(job->sources, job->host_allocator);
  iree_allocator_free(job->host_allocator, job);
}

static void loom_service_execution_reconfiguration_complete(
    void* user_data, iree_status_t status, void* variant,
    const loom_runtime_compilation_report_t* report) {
  loom_service_execution_reconfiguration_job_t* job = user_data;
  loom_runtime_variant_entry_t* entry = job->entry;
  loom_service_execution_reconfiguration_job_free(job);
  loom_runtime_variant_entry_complete(entry, status, variant, report);
}

static iree_status_t loom_service_execution_reconfiguration_stage(
    void* self, loom_runtime_variant_id_t base,
    const loom_runtime_sources_t* sources, loom_runtime_variant_id_t* out_id) {
  loom_service_execution_reconfiguration_t* reconfiguration = self;
  *out_id = 0;
  if (reconfiguration->stopping) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "service is stopping");
  }
  if (!sources->count || sources->prepare.size || sources->control.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "native reconfiguration requires providers and "
                            "preserves prepare/control");
  }
  loom_service_execution_reconfiguration_job_t* job = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(reconfiguration->host_allocator,
                                             sizeof(*job), (void**)&job));
  job->host_allocator = reconfiguration->host_allocator;
  iree_status_t status =
      loom_runtime_sources_clone(sources, job->host_allocator, &job->sources);
  if (iree_status_is_ok(status)) {
    status = loom_runtime_variant_pool_begin(reconfiguration->pool, base,
                                             &job->entry);
  }
  if (iree_status_is_ok(status)) {
    *out_id = loom_runtime_variant_entry_id(job->entry);
    // The pool retains this accepted attempt through queued cancellation or
    // compiler completion. Only the service owner admits work to the workers.
    if (reconfiguration->pending_tail) {
      reconfiguration->pending_tail->next = job;
    } else {
      reconfiguration->pending_head = job;
    }
    reconfiguration->pending_tail = job;
    if (reconfiguration->observer.wake) {
      reconfiguration->observer.wake(reconfiguration->observer.user_data);
    }
  } else {
    loom_service_execution_reconfiguration_job_free(job);
  }
  return status;
}

loom_runtime_variant_id_t loom_service_execution_reconfiguration_selected(
    const loom_service_execution_reconfiguration_t* reconfiguration) {
  return reconfiguration
             ? loom_runtime_variant_entry_id(reconfiguration->selected)
             : 0;
}

static loom_runtime_variant_id_t
loom_service_execution_reconfiguration_selected_callback(void* self) {
  const loom_service_execution_reconfiguration_t* reconfiguration = self;
  return loom_service_execution_reconfiguration_selected(reconfiguration);
}

static iree_status_t loom_service_execution_reconfiguration_select(
    void* self, loom_runtime_variant_id_t id,
    loom_runtime_variant_id_t expected,
    loom_service_variant_selection_fn_t completion, void* user_data) {
  loom_service_execution_reconfiguration_t* reconfiguration = self;
  if (reconfiguration->stopping || reconfiguration->selection.entry ||
      loom_runtime_variant_entry_id(reconfiguration->selected) != expected) {
    return iree_make_status(
        IREE_STATUS_FAILED_PRECONDITION,
        "execution selection conflicts with shutdown, a pending "
        "selection or its base");
  }
  loom_runtime_variant_entry_t* entry = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_variant_pool_acquire(reconfiguration->pool, id, &entry));
  reconfiguration->selection.entry = entry;
  reconfiguration->selection.completion = completion;
  reconfiguration->selection.user_data = user_data;
  if (reconfiguration->observer.wake) {
    reconfiguration->observer.wake(reconfiguration->observer.user_data);
  }
  return iree_ok_status();
}

iree_status_t loom_service_execution_reconfiguration_allocate(
    loom_service_execution_update_t update, iree_host_size_t capacity,
    iree_allocator_t host_allocator,
    loom_service_execution_reconfiguration_t** out_reconfiguration) {
  *out_reconfiguration = NULL;
  if (!capacity || !update.compile) {
    return iree_ok_status();
  }
  loom_service_execution_reconfiguration_t* reconfiguration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*reconfiguration), (void**)&reconfiguration));
  reconfiguration->host_allocator = host_allocator;
  reconfiguration->update = update;
  iree_status_t status = loom_runtime_variant_pool_allocate(
      capacity, NULL, update.dispose, host_allocator,
      &reconfiguration->selected, &reconfiguration->pool);
  if (iree_status_is_ok(status)) {
    loom_runtime_variant_entry_retain(reconfiguration->selected);
    *out_reconfiguration = reconfiguration;
  } else {
    loom_service_execution_reconfiguration_free(reconfiguration);
  }
  return status;
}

void loom_service_execution_reconfiguration_free(
    loom_service_execution_reconfiguration_t* reconfiguration) {
  if (!reconfiguration) {
    return;
  }
  IREE_ASSERT(!reconfiguration->selection.entry);
  loom_runtime_variant_entry_release(reconfiguration->selected);
  loom_runtime_variant_pool_free(reconfiguration->pool);
  iree_allocator_free(reconfiguration->host_allocator, reconfiguration);
}

void loom_service_execution_reconfiguration_set_observer(
    loom_service_execution_reconfiguration_t* reconfiguration,
    loom_runtime_wake_callback_t observer) {
  if (!reconfiguration) {
    return;
  }
  reconfiguration->observer = observer;
  loom_runtime_variant_pool_set_observer(reconfiguration->pool, observer);
}

bool loom_service_execution_reconfiguration_pending(
    const loom_service_execution_reconfiguration_t* reconfiguration) {
  return reconfiguration &&
         (reconfiguration->selection.entry ||
          loom_runtime_variant_pool_pending(reconfiguration->pool));
}

bool loom_service_execution_reconfiguration_advance(
    loom_service_execution_reconfiguration_t* reconfiguration, bool quiescent,
    bool stopping) {
  if (!reconfiguration) {
    return false;
  }
  reconfiguration->stopping |= stopping;
  bool progress = false;
  loom_service_execution_reconfiguration_job_t* job =
      reconfiguration->pending_head;
  if (job) {
    // Unlink before submission: inline completion may release the job before
    // compile returns. Later jobs remain eligible while this one compiles.
    reconfiguration->pending_head = job->next;
    if (!reconfiguration->pending_head) {
      reconfiguration->pending_tail = NULL;
    }
    if (reconfiguration->stopping) {
      loom_service_execution_reconfiguration_complete(
          job, iree_make_status(IREE_STATUS_CANCELLED, "service is stopping"),
          NULL, NULL);
    } else {
      iree_status_t status = reconfiguration->update.compile(
          reconfiguration->update.self, job->sources,
          loom_service_execution_reconfiguration_complete, job);
      if (!iree_status_is_ok(status)) {
        loom_service_execution_reconfiguration_complete(job, status, NULL,
                                                        NULL);
      }
    }
    progress = true;
  }
  progress |= loom_runtime_variant_pool_collect(reconfiguration->pool);
  loom_runtime_variant_entry_t* entry = reconfiguration->selection.entry;
  if (!entry || (!quiescent && !reconfiguration->stopping)) {
    return progress;
  }
  iree_status_t status =
      reconfiguration->stopping
          ? iree_make_status(IREE_STATUS_CANCELLED, "service is stopping")
          : reconfiguration->update.select(
                reconfiguration->update.self,
                loom_runtime_variant_entry_value(entry));
  if (iree_status_is_ok(status)) {
    loom_runtime_variant_entry_release(reconfiguration->selected);
    reconfiguration->selected = entry;
  } else {
    loom_runtime_variant_entry_release(entry);
  }
  const loom_service_variant_selection_fn_t completion =
      reconfiguration->selection.completion;
  void* user_data = reconfiguration->selection.user_data;
  reconfiguration->selection.entry = NULL;
  reconfiguration->selection.completion = NULL;
  reconfiguration->selection.user_data = NULL;
  completion(user_data, status,
             loom_runtime_variant_entry_id(reconfiguration->selected));
  return true;
}

loom_service_reconfiguration_t loom_service_execution_reconfiguration_interface(
    loom_service_execution_reconfiguration_t* reconfiguration) {
  if (!reconfiguration) {
    return (loom_service_reconfiguration_t){0};
  }
  return (loom_service_reconfiguration_t){
      .self = reconfiguration,
      .pool = reconfiguration->pool,
      .stage_native = loom_service_execution_reconfiguration_stage,
      .select = loom_service_execution_reconfiguration_select,
      .selected = loom_service_execution_reconfiguration_selected_callback};
}
