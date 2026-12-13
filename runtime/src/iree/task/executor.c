// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/task/executor.h"

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include "iree/base/internal/debugging.h"
#include "iree/base/internal/math.h"
#include "iree/task/affinity_set.h"
#include "iree/task/executor_impl.h"
#include "iree/task/tuning.h"
#include "iree/task/worker.h"

static void iree_task_executor_destroy(iree_task_executor_t* executor);

void iree_task_executor_options_initialize(
    iree_task_executor_options_t* out_options) {
  memset(out_options, 0, sizeof(*out_options));
}

// Returns the size of the worker local memory required by |group| in bytes.
// We don't want destructive sharing between workers so ensure we are aligned to
// at least the destructive interference size, even if a bit larger than what
// the user asked for or the device supports.
static iree_host_size_t iree_task_topology_group_local_memory_size(
    iree_task_executor_options_t options,
    const iree_task_topology_group_t* group) {
  iree_host_size_t worker_local_memory_size = options.worker_local_memory_size;
  if (!worker_local_memory_size) {
    worker_local_memory_size = group->caches.l2_data;
  }
  if (!worker_local_memory_size) {
    worker_local_memory_size = group->caches.l1_data;
  }
  return iree_host_align(worker_local_memory_size,
                         iree_hardware_destructive_interference_size);
}

iree_status_t iree_task_executor_create(iree_task_executor_options_t options,
                                        const iree_task_topology_t* topology,
                                        iree_allocator_t allocator,
                                        iree_task_executor_t** out_executor) {
  iree_host_size_t worker_count = iree_task_topology_group_count(topology);
  if (worker_count == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "task executor requires at least one worker");
  }
  if (worker_count > IREE_TASK_EXECUTOR_MAX_WORKER_COUNT) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "requested %" PRIhsz
                            " workers but must be in [1, %d]",
                            worker_count, IREE_TASK_EXECUTOR_MAX_WORKER_COUNT);
  }

  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_ASSERT_ARGUMENT(out_executor);
  *out_executor = NULL;

  // The executor is followed in memory by worker[] + worker_local_memory[].
  iree_host_size_t total_worker_local_memory_size = 0;
  for (iree_host_size_t i = 0; i < worker_count; ++i) {
    total_worker_local_memory_size +=
        iree_task_topology_group_local_memory_size(
            options, iree_task_topology_get_group(topology, i));
  }
  IREE_TRACE_ZONE_APPEND_VALUE_I64(z0, (int64_t)total_worker_local_memory_size);

  iree_host_size_t executor_base_size =
      iree_host_align(sizeof(iree_task_executor_t),
                      iree_hardware_destructive_interference_size);
  iree_host_size_t worker_list_size =
      iree_host_align(worker_count * sizeof(iree_task_worker_t),
                      iree_hardware_destructive_interference_size);
  iree_host_size_t executor_size =
      executor_base_size + worker_list_size + total_worker_local_memory_size;

  iree_task_executor_t* executor = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc_aligned(allocator, executor_size,
                                        iree_alignof(iree_task_executor_t),
                                        /*offset=*/0, (void**)&executor));
  memset(executor, 0, executor_size);
  iree_atomic_ref_count_init(&executor->ref_count);
  executor->allocator = allocator;
  executor->numa_node_id = iree_task_topology_query_numa_node(topology);
  executor->scheduling_mode = options.scheduling_mode;
  executor->worker_spin_ns = options.worker_spin_ns;
  iree_atomic_store(&executor->wake_epoch, 0, iree_memory_order_relaxed);
  iree_task_process_slist_initialize(&executor->immediate_list);
  static_assert(IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS <= 32,
                "compute slots must fit in the availability mask");
  iree_atomic_store(&executor->available_compute_slots,
                    UINT32_MAX >> (32 - IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS),
                    iree_memory_order_relaxed);
  iree_slim_mutex_initialize(&executor->compute_overflow_mutex);

  IREE_TRACE({
    static iree_atomic_int32_t executor_id = IREE_ATOMIC_VAR_INIT(0);
    char trace_name[32];
    int trace_name_length = iree_snprintf(
        trace_name, sizeof(trace_name), "iree-executor-%d",
        iree_atomic_fetch_add(&executor_id, 1, iree_memory_order_seq_cst));
    IREE_LEAK_CHECK_DISABLE_PUSH();
    executor->trace_name = malloc(trace_name_length + 1);
    memcpy((void*)executor->trace_name, trace_name, trace_name_length + 1);
    IREE_LEAK_CHECK_DISABLE_POP();
    IREE_TRACE_SET_PLOT_TYPE(executor->trace_name,
                             IREE_TRACING_PLOT_TYPE_PERCENTAGE, /*step=*/true,
                             /*fill=*/true, /*color=*/0xFF1F883Du);
    IREE_TRACE_PLOT_VALUE_F32(executor->trace_name, 0.0f);
  });

  // Simple PRNG used to generate seeds for the per-worker PRNGs used to
  // distribute work. This isn't strong (and doesn't need to be); it's just
  // enough to ensure each worker gets a sufficiently random seed for itself to
  // then generate entropy with. As a hack we use out_executor's address, as
  // that should live on the caller stack and with ASLR that's likely pretty
  // random itself. I'm sure somewhere a mathematician just cringed :)
  iree_prng_splitmix64_state_t seed_prng;
  iree_prng_splitmix64_initialize(/*seed=*/(uint64_t)(out_executor),
                                  &seed_prng);

  iree_status_t status = iree_ok_status();

  // Bring up the workers; the threads will be created here but be suspended
  // (if the platform supports it) awaiting the first tasks getting scheduled.
  if (iree_status_is_ok(status)) {
    executor->worker_base_index = options.worker_base_index;
    executor->worker_count = worker_count;
    executor->workers =
        (iree_task_worker_t*)((uint8_t*)executor + executor_base_size);
    uint8_t* worker_local_memory =
        (uint8_t*)executor->workers + worker_list_size;

    iree_task_affinity_set_t worker_mask =
        iree_task_affinity_set_ones(worker_count);
    // Initialize the shared worker liveness/idle state before launching any
    // threads. Workers mark themselves active on entry by decrementing these
    // counters from the full-population snapshot; the invariant is that the
    // counters must carry (worker_count, worker_mask) before any worker
    // thread can run, otherwise the first decrement can land against a zero
    // counter and desync active/idle accounting permanently.
    iree_atomic_task_affinity_set_store(&executor->worker_idle_mask,
                                        worker_mask, iree_memory_order_release);
    iree_atomic_task_affinity_set_store(&executor->worker_live_mask,
                                        worker_mask, iree_memory_order_release);
    iree_atomic_store(&executor->worker_idle_count, (int32_t)worker_count,
                      iree_memory_order_release);

    for (iree_host_size_t i = 0; i < worker_count; ++i) {
      const iree_task_topology_group_t* group =
          iree_task_topology_get_group(topology, i);
      iree_host_size_t worker_local_memory_size =
          iree_task_topology_group_local_memory_size(options, group);
      iree_task_worker_t* worker = &executor->workers[i];
      iree_atomic_fetch_add(&executor->shutdown.live_worker_count, 1,
                            iree_memory_order_relaxed);
      status = iree_task_worker_initialize(
          executor, i, group, options.worker_stack_size,
          iree_make_byte_span(worker_local_memory, worker_local_memory_size),
          &seed_prng, worker);
      worker_local_memory += worker_local_memory_size;
      if (!iree_status_is_ok(status)) {
        iree_atomic_fetch_sub(&executor->shutdown.live_worker_count, 1,
                              iree_memory_order_relaxed);
        break;
      }
    }
  }

  if (!iree_status_is_ok(status)) {
    // NOTE: destroy will ensure that any workers we have initialized are
    // properly cleaned up.
    iree_task_executor_destroy(executor);
    IREE_TRACE_ZONE_END(z0);
    return status;
  }

  *out_executor = executor;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

// Reclaims storage after every worker has completed its final executor access.
// Thread handle release joins the native thread tail, or detaches the caller
// when the last exiting worker owns finalization.
static void iree_task_executor_finalize(iree_task_executor_t* executor) {
  IREE_TRACE_ZONE_BEGIN(z0);

  // No worker can still touch its own or another worker's scheduler state.
  for (iree_host_size_t i = 0; i < executor->worker_count; ++i) {
    iree_task_worker_t* worker = &executor->workers[i];
    iree_task_worker_deinitialize(worker);
  }

  iree_task_process_slist_deinitialize(&executor->immediate_list);
  iree_slim_mutex_deinitialize(&executor->compute_overflow_mutex);
  iree_allocator_free_aligned(executor->allocator, executor);

  IREE_TRACE_ZONE_END(z0);
}

void iree_task_executor_worker_exit(iree_task_executor_t* executor) {
  // Read the finalization mode before relinquishing storage ownership. Another
  // worker may reclaim the executor as soon as this count is decremented.
  const bool release_on_exit = iree_atomic_load(
      &executor->shutdown.release_on_exit, iree_memory_order_acquire);
  if (iree_atomic_fetch_sub(&executor->shutdown.live_worker_count, 1,
                            iree_memory_order_acq_rel) == 1 &&
      release_on_exit) {
    iree_task_executor_finalize(executor);
  }
}

static void iree_task_executor_destroy(iree_task_executor_t* executor) {
  IREE_TRACE_ZONE_BEGIN(z0);
  const bool release_on_exit = iree_task_worker_is_current_executor(executor);
  iree_atomic_store(&executor->shutdown.release_on_exit, release_on_exit,
                    iree_memory_order_release);

  // Request all exits before joining any. For worker-owned final release, the
  // calling worker's lifetime claim protects this loop and its remaining work.
  for (iree_host_size_t i = 0; i < executor->worker_count; ++i) {
    iree_task_worker_request_exit(&executor->workers[i]);
  }
  if (!release_on_exit) {
    for (iree_host_size_t i = 0; i < executor->worker_count; ++i) {
      iree_task_worker_await_exit(&executor->workers[i]);
    }
    iree_task_executor_finalize(executor);
  }
  IREE_TRACE_ZONE_END(z0);
}

void iree_task_executor_retain(iree_task_executor_t* executor) {
  if (executor) {
    iree_atomic_ref_count_inc(&executor->ref_count);
  }
}

void iree_task_executor_release(iree_task_executor_t* executor) {
  if (executor && iree_atomic_ref_count_dec(&executor->ref_count) == 1) {
    iree_task_executor_destroy(executor);
  }
}

iree_numa_node_id_t iree_task_executor_numa_node(
    iree_task_executor_t* executor) {
  return executor->numa_node_id;
}

void iree_task_executor_trim(iree_task_executor_t* executor) {
  // Placeholder for future cache/memory trimming.
}

iree_host_size_t iree_task_executor_worker_count(
    iree_task_executor_t* executor) {
  return executor->worker_count;
}

iree_host_size_t iree_task_executor_minimum_worker_local_memory_size(
    iree_task_executor_t* executor) {
  iree_host_size_t minimum_size = executor->workers[0].local_memory.data_length;
  for (iree_host_size_t i = 1; i < executor->worker_count; ++i) {
    minimum_size =
        iree_min(minimum_size, executor->workers[i].local_memory.data_length);
  }
  return minimum_size;
}

void iree_task_executor_wake_workers(iree_task_executor_t* executor,
                                     int32_t count) {
  if (count <= 0) {
    return;
  }
  IREE_TRACE_ZONE_BEGIN_NAMED(z_wake, "iree_task_executor_wake_workers");

  // Pair with a worker's final sleep enrollment on this same atomic word.
  // Publishing first makes that worker recheck work; enrolling first makes
  // this producer acquire its idle bit before selecting a wake target.
  iree_atomic_fetch_add(&executor->wake_epoch, 1, iree_memory_order_acq_rel);

  int32_t remaining_count = count;

  // Wake currently-idle workers directly. Compute work is usually a short burst
  // of narrow regions; trickling the first wave through the relay tree lets
  // regions finish before enough workers arrive.
  iree_task_affinity_set_t idle_mask = iree_atomic_task_affinity_set_load(
      &executor->worker_idle_mask, iree_memory_order_relaxed);
  while (remaining_count > 0) {
    int idle_target = iree_task_affinity_set_find_first(idle_mask);
    if (idle_target < 0 || idle_target >= (int)executor->worker_count) {
      break;
    }
    iree_task_affinity_set_clear_index(&idle_mask,
                                       (iree_host_size_t)idle_target);
    if (!iree_atomic_task_affinity_set_clear(
            &executor->worker_idle_mask,
            executor->workers[idle_target].worker_bit,
            iree_memory_order_relaxed)) {
      continue;
    }
    IREE_TRACE_ZONE_BEGIN_NAMED(z_post, "iree_task_executor_wake_idle_worker");
    iree_notification_post(&executor->workers[idle_target].wake_notification,
                           1);
    IREE_TRACE_ZONE_END(z_post);
    --remaining_count;
  }

  // Active workers relay the remaining demand. A worker racing into sleep
  // observes the epoch above even if the seed worker is blocked in a drain.
  if (remaining_count > 0) {
    iree_atomic_fetch_add(&executor->desired_wake, remaining_count,
                          iree_memory_order_release);
    if (remaining_count == count) {
      // No idle workers found. Post to any live worker so it loops back and
      // picks up desired_wake on its next iteration.
      iree_task_affinity_set_t live_mask = iree_atomic_task_affinity_set_load(
          &executor->worker_live_mask, iree_memory_order_relaxed);
      int live_target = iree_task_affinity_set_find_first(live_mask);
      if (live_target >= 0 && live_target < (int)executor->worker_count) {
        IREE_TRACE_ZONE_BEGIN_NAMED(z_post,
                                    "iree_task_executor_wake_live_worker");
        iree_notification_post(
            &executor->workers[live_target].wake_notification, 1);
        IREE_TRACE_ZONE_END(z_post);
      }
    }
  }

  IREE_TRACE_ZONE_END(z_wake);
}

// Reserves the lowest available slot. The acquire pairs with the previous
// owner's publication of the reset slot.
static iree_task_compute_slot_t* iree_task_executor_try_acquire_compute_slot(
    iree_task_executor_t* executor) {
  uint32_t available = iree_atomic_load(&executor->available_compute_slots,
                                        iree_memory_order_relaxed);
  while (available &&
         !iree_atomic_compare_exchange_weak(
             &executor->available_compute_slots, &available,
             available & (available - 1), iree_memory_order_acquire,
             iree_memory_order_relaxed)) {
  }
  if (!available) {
    return NULL;
  }
  const int index = iree_math_count_trailing_zeros_u32(available);
  return &executor->compute_slots[index];
}

// The slot is exclusively owned and its drainer generation is ready. Workers
// can retire and reclaim the process immediately after pointer publication.
static void iree_task_executor_publish_compute_slot(
    iree_task_executor_t* executor, iree_task_compute_slot_t* slot,
    iree_task_process_t* process) {
  iree_task_process_acquire_compute_placement(process);
  iree_task_process_advance_placement_epoch(process);
  const int32_t budget = iree_task_process_wake_budget(process);
  iree_atomic_store(&slot->process, (intptr_t)process,
                    iree_memory_order_release);
  iree_task_executor_wake_workers(executor, budget);
}

void iree_task_executor_place_in_compute_slot(iree_task_executor_t* executor,
                                              iree_task_process_t* process) {
  iree_task_compute_slot_t* slot =
      iree_task_executor_try_acquire_compute_slot(executor);
  if (IREE_UNLIKELY(!slot)) {
    // Only a mutex holder can change the mask from zero to nonzero. Either
    // that return has already made room or it must observe our waiter.
    iree_slim_mutex_lock(&executor->compute_overflow_mutex);
    slot = iree_task_executor_try_acquire_compute_slot(executor);
    if (!slot) {
      iree_task_process_slist_set_next(process,
                                       executor->compute_overflow_head);
      executor->compute_overflow_head = process;
    }
    iree_slim_mutex_unlock(&executor->compute_overflow_mutex);
    if (!slot) {
      return;
    }
  }
  iree_task_executor_publish_compute_slot(executor, slot, process);
}

void iree_task_executor_return_compute_slot(iree_task_executor_t* executor,
                                            iree_task_compute_slot_t* slot) {
  const uint32_t bit = 1u << (slot - executor->compute_slots);
  uint32_t available = iree_atomic_load(&executor->available_compute_slots,
                                        iree_memory_order_relaxed);
  // A nonzero mask proves there are no waiters. Preserve that condition
  // atomically with the return or join the overflow handoff below.
  while (available &&
         !iree_atomic_compare_exchange_weak(
             &executor->available_compute_slots, &available, available | bit,
             iree_memory_order_release, iree_memory_order_relaxed)) {
  }
  if (IREE_LIKELY(available)) {
    return;
  }

  iree_slim_mutex_lock(&executor->compute_overflow_mutex);
  iree_task_process_t* process = executor->compute_overflow_head;
  if (process) {
    executor->compute_overflow_head = iree_task_process_slist_get_next(process);
    iree_task_process_slist_set_next(process, NULL);
  } else {
    iree_atomic_fetch_or(&executor->available_compute_slots, bit,
                         iree_memory_order_release);
  }
  iree_slim_mutex_unlock(&executor->compute_overflow_mutex);
  if (process) {
    iree_task_executor_publish_compute_slot(executor, slot, process);
  }
}

// Keep the scheduling protocol out of each readiness and completion callback.
IREE_ATTRIBUTE_NOINLINE void iree_task_executor_schedule_process(
    iree_task_executor_t* executor, iree_task_process_t* process) {
  if (IREE_UNLIKELY(iree_task_process_is_terminal(process))) {
    // A scheduler can race process completion through external readiness
    // callbacks. Terminal processes keep schedule_state non-idle, so a stale
    // wake has no work to preserve.
    return;
  }
  IREE_TRACE_ZONE_BEGIN(z0);

  int32_t budget = iree_task_process_wake_budget(process);
  const bool use_compute_slots =
      budget > 1 || iree_task_process_uses_compute_slots(process);
  if (!use_compute_slots) {
    // A single atomic word carries both ownership and pending wake state. If
    // IDLE, we own enqueueing the process. Otherwise the queued/active worker
    // consumes NOTIFIED before draining and can only go idle via a CAS from
    // DRAINING. A racing wake either prevents that CAS or owns the next
    // enqueue. No process access is allowed after handing it to the immediate
    // list.
    int32_t previous = iree_atomic_exchange(
        &process->schedule_state, (int32_t)IREE_TASK_PROCESS_SCHEDULE_NOTIFIED,
        iree_memory_order_acq_rel);
    if (previous == IREE_TASK_PROCESS_SCHEDULE_IDLE) {
      iree_task_process_slist_push(&executor->immediate_list, process);
      iree_task_executor_wake_workers(executor, 1);
    }
    IREE_TRACE_ZONE_END(z0);
    return;
  }

  // Signal that new compute work is available. Slot release retains process
  // storage while checking this around its transition to idle.
  //
  // This is one half of a Dekker-style sleep/wake protocol with
  // iree_task_worker_release_compute_process:
  //   Scheduler: store_seq_cst(needs_drain=1)
  //              then CAS_seq_cst(schedule_state)
  //   Worker:    store_seq_cst(schedule_state=IDLE)
  //              then load_seq_cst(needs_drain)
  // Both threads store one location and read the other. Release/acquire on
  // different locations is not enough to prevent the forbidden "each side
  // misses the other's store" outcome; the scheduler's CAS read of
  // schedule_state and the worker's final needs_drain load must participate in
  // the same seq-cst order as the stores.
  iree_atomic_store(&process->needs_drain, 1, iree_memory_order_seq_cst);
  // Wake any workers retained near this process without active drainer claims.
  // The epoch is separate from needs_drain: a warm worker only needs to know
  // that process-local state changed and that it should rejoin scheduling.
  iree_task_process_advance_retention_epoch(process);

  // Compute process: place in a compute slot on first activation.
  // Workers scan these slots round-robin and drain cooperatively.
  int32_t expected = IREE_TASK_PROCESS_SCHEDULE_IDLE;
  if (iree_atomic_compare_exchange_strong(
          &process->schedule_state, &expected,
          (int32_t)IREE_TASK_PROCESS_SCHEDULE_DRAINING,
          iree_memory_order_seq_cst, iree_memory_order_seq_cst)) {
    // This fresh compute-slot lifetime consumes the activation that moved the
    // process out of IDLE. Later schedule_process calls while the process is
    // already DRAINING publish needs_drain again and are consumed by the
    // final-drainer release/rejoin checks.
    iree_atomic_store(&process->needs_drain, 0, iree_memory_order_seq_cst);
    iree_task_executor_place_in_compute_slot(executor, process);
  } else {
    iree_task_executor_wake_workers(executor, budget);
  }

  IREE_TRACE_ZONE_END(z0);
}

void iree_task_executor_dump_wake_state(iree_task_executor_t* executor,
                                        FILE* file) {
  fprintf(file, "\n=== EXECUTOR WAKE STATE ===\n");
  fprintf(file, "desired_wake: %d\n",
          iree_atomic_load(&executor->desired_wake, iree_memory_order_relaxed));
  iree_task_affinity_set_t idle_mask = iree_atomic_task_affinity_set_load(
      &executor->worker_idle_mask, iree_memory_order_relaxed);
  iree_task_affinity_set_t live_mask = iree_atomic_task_affinity_set_load(
      &executor->worker_live_mask, iree_memory_order_relaxed);
  fprintf(file, "idle_count: %d  idle_mask:",
          iree_atomic_load(&executor->worker_idle_count,
                           iree_memory_order_relaxed));
  for (iree_host_size_t i = 0; i < IREE_TASK_AFFINITY_SET_WORD_COUNT; ++i) {
    fprintf(file, " 0x%016llx", (unsigned long long)idle_mask.words[i]);
  }
  fprintf(file, "  live_mask:");
  for (iree_host_size_t i = 0; i < IREE_TASK_AFFINITY_SET_WORD_COUNT; ++i) {
    fprintf(file, " 0x%016llx", (unsigned long long)live_mask.words[i]);
  }
  fprintf(file, "\n");

  for (iree_host_size_t i = 0; i < executor->worker_count; ++i) {
    iree_task_worker_t* worker = &executor->workers[i];
    int32_t state = iree_atomic_load(&worker->state, iree_memory_order_relaxed);
    bool is_idle = iree_task_affinity_set_test(idle_mask, worker->worker_bit);
    fprintf(file, "  worker[%zu]: state=%d  idle=%d\n", i, state, (int)is_idle);
  }

  fprintf(file, "compute_slots:\n");
  for (iree_host_size_t i = 0; i < IREE_TASK_EXECUTOR_MAX_COMPUTE_SLOTS; ++i) {
    intptr_t process = iree_atomic_load(&executor->compute_slots[i].process,
                                        iree_memory_order_relaxed);
    if (!process) {
      continue;
    }
    int64_t active_drainers = iree_atomic_load(
        &executor->compute_slots[i].active_drainers, iree_memory_order_relaxed);
    int32_t completion_claimed =
        iree_atomic_load(&executor->compute_slots[i].completion_claimed,
                         iree_memory_order_relaxed);
    fprintf(file,
            "  slot[%zu]: process=%p  active_drainers=gen:%d|count:%d  "
            "completion_claimed=%d\n",
            i, (void*)process, (int32_t)(active_drainers >> 32),
            (int32_t)active_drainers, completion_claimed);
  }
  fprintf(file, "=== END EXECUTOR WAKE STATE ===\n\n");
  fflush(file);
}
