// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/publication.h"

#include "iree/base/internal/memory_copy.h"
#include "iree/hal/driver/amd/gpu/queue/blit.h"
#include "iree/hal/driver/amd/gpu/queue/control_program.h"
#include "iree/hal/driver/amd/gpu/queue/dma_transfer.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/perf_counters.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/state.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/thread_trace.h"

// A local compute join followed by full cache acquisition establishes the
// payload dependency independently of the producer's asynchronous signal write.
// Earlier publications drain their own CP DMA and confirm native control
// writes. Signal references still join producer host retirement and preserve
// failure. A membership slot reuses its pool only after accepted work and
// native shutdown join, so a retained point from a previous incarnation is also
// covered.
static const iree_hal_amd_gpu_signal_pool_t*
iree_hal_amd_gpu_pm4_joined_signal_pool(
    const iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_barrier_t before) {
  return (before.execution & IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE) &&
                 (before.acquire_cache_control &
                  queue->options.barriers.acquire) ==
                     queue->options.barriers.acquire
             ? &queue->options.signals->pool
             : NULL;
}

static uint32_t iree_hal_amd_gpu_pm4_wait_word_count(
    const iree_hal_amd_gpu_signal_pool_t* joined_pool,
    iree_host_size_t wait_count,
    const iree_hal_amd_gpu_pm4_submission_wait_t* waits,
    uint32_t native_wait_count) {
  if (joined_pool) {
    for (iree_host_size_t i = 0; i < wait_count; ++i) {
      if (waits[i].signal && waits[i].signal->block->pool == joined_pool) {
        --native_wait_count;
      }
    }
  }
  return native_wait_count * 7;
}

static uint32_t* iree_hal_amd_gpu_pm4_wait_emit(
    uint32_t* words, const iree_hal_amd_gpu_signal_pool_t* joined_pool,
    iree_host_size_t wait_count,
    const iree_hal_amd_gpu_pm4_submission_wait_t* waits) {
  for (iree_host_size_t i = 0; i < wait_count; ++i) {
    if (waits[i].signal && waits[i].signal->block->pool != joined_pool) {
      words = iree_hal_amd_gpu_pm4_emit_wait32(
          words, waits[i].signal->device_address, 1, UINT32_MAX,
          IREE_HAL_AMD_GPU_PM4_COMPARISON_EQUAL);
    }
  }
  return words;
}

static bool iree_hal_amd_gpu_pm4_needs_native_signal(
    iree_hal_semaphore_list_t signals) {
  for (iree_host_size_t i = 0; i < signals.count; ++i) {
    if (iree_hal_amd_gpu_semaphore_isa(signals.semaphores[i])) {
      return true;
    }
  }
  return false;
}

// Acceptance is irrevocable here. Finish every capture access before
// exposing the retirement record, transferring the final publication reference
// directly to completion. Only a piece with an unpublished suffix needs another
// reference. No capture access follows count publication or native
// notification.
static iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_publish_accepted(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position,
    bool terminal) {
  if (queue->producer.frontier.pending != queue->producer.frontier.published) {
    queue->producer.frontier.scratch = queue->producer.frontier.published;
    queue->producer.frontier.published = queue->producer.frontier.pending;
  }
  queue->producer.frontier.published[queue->options.queue_ordinal] =
      position + 1;
  if (submission->entry.kind == IREE_HAL_AMD_GPU_PM4_ENTRY_ALLOCATION) {
    iree_async_single_frontier_t death_frontier;
    iree_async_single_frontier_initialize(&death_frontier, queue->frontier.axis,
                                          position + 1);
    iree_hal_amd_gpu_allocation_accept(
        submission->allocation.operation,
        queue->frontier.tracker
            ? iree_async_single_frontier_as_const_frontier(&death_frontier)
            : NULL);
  }
  if (submission->entry.kind == IREE_HAL_AMD_GPU_PM4_ENTRY_EXECUTE &&
      submission->execute.instance) {
    iree_hal_amd_gpu_pm4_command_invocation_t* invocation =
        &submission->execute;
    iree_hal_amd_gpu_program_publish(
        &invocation->program->resident, invocation->instance,
        queue->options.queue_ordinal, position + 1);
    invocation->published = true;
    iree_hal_amd_gpu_byte_storage_pool_accept(&queue->values);
  }
  if (submission->signal) {
    iree_hal_amd_gpu_signal_publish_frontier(
        submission->signal, queue->producer.frontier.published);
  }
  if (submission->profiled) {
    if (queue->kernel) {
      iree_hal_amd_gpu_byte_storage_pool_accept(queue->samples);
    }
    iree_hal_amd_gpu_profile_operation_t* profile =
        iree_hal_amd_gpu_pm4_submission_profile(submission);
    iree_hal_amd_gpu_profile_operation_record(queue->profile, profile, true,
                                              profile->event.barrier_count);
  }
  if (!terminal) {
    iree_hal_amd_gpu_pm4_submission_retain(submission);
  }
  queue->issued[position & queue->retirement.capacity_mask].action.scratch =
      iree_hal_amd_gpu_pm4_scratch_publish(
          &queue->producer.scratch, position + 1,
          iree_hal_amd_gpu_pm4_submission_scratch_required(submission));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       terminal && submission->signal && i < submission->signals.count &&
       iree_status_is_ok(status);
       ++i) {
    if (iree_hal_amd_gpu_semaphore_isa(submission->signals.semaphores[i])) {
      status = iree_hal_amd_gpu_semaphore_publish_signal(
          submission->signals.semaphores[i],
          submission->signals.payload_values[i], submission->signal,
          &submission->signal_producers[i]);
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_pm4_submission_fail(submission, status);
  }
  const bool has_host_owner = terminal && submission->has_host_owner;
  if (has_host_owner) {
    submission->has_host_owner = false;
  }
  iree_atomic_store(&queue->producer.count, position + 1,
                    iree_memory_order_release);
  // Native ownership becomes observable before deferred host ownership ends.
  // The publishing caller's trailing accesses remain under publisher ownership.
  if (has_host_owner) {
    iree_atomic_fetch_sub(&queue->pending.host_owners, 1,
                          iree_memory_order_release);
  }
  if (queue->kernel) {
    iree_hal_amd_gpu_completion_notify_publication(
        &queue->kernel->wake_required, &queue->context->kernel_event);
  } else {
    const uint64_t published_words = queue->producer.ring.reserved_words;
    if (queue->producer.ring.host_publish_executor !=
        AMDF_CACHE_TRANSITION_EXECUTOR_NONE) {
      const amdf_status_t publication_status =
          iree_hal_amd_gpu_user_queue_flush(&queue->storage);
      if (IREE_UNLIKELY(!amdf_status_is_ok(publication_status))) {
        iree_hal_amd_gpu_pm4_fail_native(queue, publication_status,
                                         "flush PM4 command publication");
        return terminal ? IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED
                        : IREE_HAL_AMD_GPU_PM4_PUBLICATION_MORE;
      }
    }
    iree_atomic_store(queue->producer.write_index, published_words,
                      iree_memory_order_release);
    const iree_hal_memory_transition_recipe_info_t publication_fence = {
        .host = {.fence_after = IREE_HAL_HOST_CACHE_FENCE_X86_SFENCE},
    };
    iree_hal_memory_transition_execute_host_direct(&publication_fence, NULL, 1);
    *queue->producer.doorbell = published_words;
  }
  return terminal ? IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED
                  : IREE_HAL_AMD_GPU_PM4_PUBLICATION_MORE;
}

iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_publish_allocation(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position,
    iree_hal_amd_gpu_signal_t* completion) {
  if (iree_hal_amd_gpu_pm4_needs_native_signal(submission->signals)) {
    iree_hal_amd_gpu_signal_pool_t* pool = &queue->options.signals->pool;
    submission->signal =
        completion
            ? iree_hal_amd_gpu_signal_pool_try_acquire_alias(pool, completion)
            : iree_hal_amd_gpu_signal_pool_try_acquire(pool, 1);
    if (!submission->signal) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SIGNALS;
    }
  }
  // Retirement drains the prior native prefix before this slot and checks the
  // captured producer outcomes. No command bytes or kernel point are consumed.
  const uint64_t slot = position & queue->retirement.capacity_mask;
  queue->kernel->points[slot] = 0;
  queue->issued[slot].action = (iree_hal_amd_gpu_pm4_retirement_t){
      .tagged_submission = (uintptr_t)submission | 1u,
      .consumed_words = queue->producer.ring.reserved_words,
      .consumed_arguments = queue->producer.arguments->end,
  };
  return iree_hal_amd_gpu_pm4_publish_accepted(queue, submission, position,
                                               true);
}

void iree_hal_amd_gpu_pm4_rollback_kernel(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    const iree_hal_amd_gpu_pm4_submission_t* submission) {
  iree_hal_amd_gpu_pm4_kmq_storage_t* kernel = queue->kernel;
  queue->producer.ring.reserved_words = kernel->rollback.words;
  if (kernel->rollback.storage) {
    kernel->rollback.storage->end = kernel->rollback.bytes;
  }
  if (submission->entry.kind == IREE_HAL_AMD_GPU_PM4_ENTRY_TRANSFER) {
    const uint64_t position = (uint64_t)iree_atomic_load(
        &queue->producer.count, iree_memory_order_relaxed);
    const iree_hal_amd_gpu_pm4_retirement_slot_t* slot =
        &queue->issued[position & queue->retirement.capacity_mask];
    if (slot->rollback_transfers) {
      slot->rollback_transfers->end = slot->rollback_transfer_bytes;
    }
  }
  kernel->pending.byte_length = 0;
  iree_hal_amd_gpu_byte_storage_pool_rollback(queue->samples);
  iree_hal_amd_gpu_byte_storage_pool_rollback(&queue->values);
}

// The exclusive publisher keeps one prepared, unaccepted KERNEL piece. Native
// capacity leaves its bytes/cursors intact. Rejection rolls back storage only;
// accepted earlier pieces retain their independent references and retirement.
iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_kernel(
    iree_hal_amd_gpu_pm4_queue_t* queue, uint64_t position) {
  iree_hal_amd_gpu_pm4_kmq_storage_t* kernel = queue->kernel;
  iree_hal_amd_gpu_pm4_retirement_t* action =
      &queue->issued[position & queue->retirement.capacity_mask].action;
  const amdf_status_t status =
      iree_hal_amd_gpu_pm4_kmq_storage_submit(kernel, position);
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_BUSY) &&
      position != (uint64_t)iree_atomic_load(&queue->completed.count,
                                             iree_memory_order_acquire)) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  if (!amdf_status_is_ok(status)) {
    iree_hal_amd_gpu_pm4_rollback_kernel(
        queue, iree_hal_amd_gpu_pm4_retirement_submission(action));
    iree_hal_amd_gpu_pm4_abandon(
        queue, iree_hal_amd_gpu_pm4_retirement_submission(action),
        IREE_HAL_AMD_STATUS_FROM_AMDF(status, "gpu.kernel_queue_submit"));
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
  }
  return iree_hal_amd_gpu_pm4_publish_accepted(
      queue, iree_hal_amd_gpu_pm4_retirement_submission(action), position,
      iree_hal_amd_gpu_pm4_retirement_is_terminal(action));
}

// Encodes one complete piece before native publication. USER publication is
// infallible; KERNEL acceptance can defer without rebuilding or replaying it.
static iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_publish_commit(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position,
    const iree_hal_amd_gpu_pm4_ring_reservation_t* reservation,
    uint32_t body_words, uint32_t entry_word_count, uint32_t wait_packet_count,
    uint32_t* words, iree_hal_amd_gpu_pm4_barrier_t after,
    uint64_t argument_end, iree_hal_amd_gpu_download_t download,
    bool terminal) {
  iree_hal_amd_gpu_pm4_retirement_t* action =
      &queue->issued[position & queue->retirement.capacity_mask].action;
  *action = (iree_hal_amd_gpu_pm4_retirement_t){
      .tagged_submission = (uintptr_t)submission | (uintptr_t)terminal,
      .consumed_arguments = argument_end,
      .download = download,
  };
  iree_hal_amd_gpu_profile_operation_t* profile =
      iree_hal_amd_gpu_pm4_submission_profile(submission);
  if (profile && !profile->recorded) {
    // KERNEL capacity retries retain this count with the prepared command.
    profile->event.barrier_count = wait_packet_count;
  }
  uint32_t release_cache_control = 0;
  words = iree_hal_amd_gpu_pm4_barrier_emit_tail(words, after,
                                                 &release_cache_control);
  if (submission->signal) {
    // One native completion establishes visibility for both dependent GPU
    // work and CPU retirement. Its signal remains owned by each observer.
    words = iree_hal_amd_gpu_pm4_emit_release32(
        words, release_cache_control, submission->signal->device_address, 1);
  } else {
    words = iree_hal_amd_gpu_pm4_retirement_emit(
        words, &queue->retirement, position, action, release_cache_control);
  }
  if (queue->kernel) {
    // A generation with no bytes in this piece can retire during metadata
    // progress while native capacity is unavailable. Retain only actual
    // borrows.
    if (queue->kernel->rollback.storage &&
        queue->kernel->rollback.storage->end == queue->kernel->rollback.bytes) {
      queue->kernel->rollback.storage = NULL;
    }
    if (entry_word_count) {
      // The resident IB chains into this fixed 32-DWORD continuation. Root
      // padding precedes its terminal CHAIN; only continuation padding is here.
      const uint32_t padding =
          body_words - (uint32_t)(words - reservation->words);
      if (padding) {
        words = iree_hal_amd_gpu_pm4_emit_nop(words, padding);
      }
    }
    IREE_ASSERT_EQ(words - reservation->words, body_words);
    action->consumed_words = queue->producer.ring.reserved_words;
    queue->kernel->pending = (amdf_gpu_kernel_command_t){
        .memory = queue->kernel->memory.handle,
        .byte_offset = (reservation->words - queue->producer.ring.words) * 4,
        .byte_length = entry_word_count ? entry_word_count * 4
                                        : (queue->producer.ring.reserved_words -
                                           reservation->position) *
                                              4,
    };
    return iree_hal_amd_gpu_pm4_publish_kernel(queue, position);
  }
  action->consumed_words = reservation->position + (words - reservation->words);
  words = iree_hal_amd_gpu_pm4_emit_notify32(
      words, 0, queue->context->event_info.mailbox_address,
      queue->context->event_info.trigger_data,
      queue->context->event_info.interrupt_context);
  IREE_ASSERT_EQ(words - reservation->words, body_words);
  return iree_hal_amd_gpu_pm4_publish_accepted(queue, submission, position,
                                               terminal);
}

// A shader can cache neighboring bytes before the host authors them. A later
// ACQUIRE_MEM does not join that reader. Reserve whole granules through
// retirement, even for a short record. Charging the tail to this publication
// lets its retirement return the entire last granule for reuse after wrap.
// The ABI bytes alone are written. No cursor advances until publication.
static iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_reserve_arguments(iree_hal_amd_gpu_pm4_queue_t* queue,
                                       uint64_t length, uint64_t alignment,
                                       uint64_t* out_offset,
                                       uint64_t* out_end) {
  const iree_hal_amd_gpu_byte_storage_t* storage = queue->producer.arguments;
  *out_offset = 0;
  *out_end = storage->end;
  if (!length) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
  }
  const uint64_t granule = queue->options.barriers.shader_input_granule;
  alignment = iree_max(alignment, granule);
  length = iree_align_uint64(length, granule);
  if (length > storage->capacity || alignment > storage->capacity) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_ARGUMENTS;
  }
  uint64_t relative =
      iree_align_uint64(storage->end - storage->begin, alignment);
  uint64_t offset = relative & (storage->capacity - 1);
  if (length > storage->capacity - offset) {
    relative += storage->capacity - offset;
    offset = 0;
  }
  const uint64_t start = storage->begin + relative;
  const uint64_t completed = (uint64_t)iree_atomic_load(
      &queue->completed.arguments, iree_memory_order_acquire);
  const uint64_t reusable =
      completed >= storage->end ? start : iree_max(completed, storage->begin);
  if (start - reusable + length > storage->capacity) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  *out_offset = offset;
  *out_end = start + length;
  return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
}

// Transfers pack as many operations as fit in one contiguous span. Only
// publication commits its end. An empty ring can offer its entire capacity.
typedef struct iree_hal_amd_gpu_pm4_transfer_span_t {
  // Monotonic first reserved byte, after alignment and any wrap.
  uint64_t start;
  // First byte relative to this generation's native allocation.
  uint64_t offset;
  // Available contiguous bytes; no cursor has consumed them yet.
  uint64_t available;
} iree_hal_amd_gpu_pm4_transfer_span_t;

static iree_hal_amd_gpu_pm4_transfer_span_t
iree_hal_amd_gpu_pm4_transfer_reserve(iree_hal_amd_gpu_byte_storage_t* storage,
                                      uint64_t completed, uint64_t granule) {
  if (completed >= storage->end) {
    storage->begin = storage->end;
    return (iree_hal_amd_gpu_pm4_transfer_span_t){
        .start = storage->end, .available = storage->capacity};
  }
  // The granule divides the generation's power-of-two capacity. Alignment
  // handles physical wrap, including a partial tail left by a DMA payload.
  const uint64_t relative = iree_align_uint64(storage->end - storage->begin,
                                              iree_max(granule, UINT64_C(8)));
  const uint64_t offset = relative & (storage->capacity - 1);
  const uint64_t start = storage->begin + relative;
  const uint64_t used = start - iree_max(completed, storage->begin);
  const uint64_t available =
      used >= storage->capacity
          ? 0
          : iree_min(storage->capacity - used, storage->capacity - offset);
  return (iree_hal_amd_gpu_pm4_transfer_span_t){
      .start = start,
      .offset = offset,
      // A retired DMA prefix can still share its last line with live bytes.
      .available = available & ~(granule - 1),
  };
}

iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_transfer(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position) {
  iree_hal_amd_gpu_transfer_t* transfer = &submission->transfer;
  const bool first = !transfer->cursor.index && !transfer->cursor.offset;
  iree_hal_amd_gpu_byte_storage_t* arguments = queue->producer.arguments;
  const iree_hal_amd_gpu_transfer_operation_t* operation =
      &transfer->operations[transfer->cursor.index];
  iree_hal_amd_gpu_byte_storage_t* staging = queue->producer.transfers.current;
  // Small transfers use the full admitted span. Bulk uploads overlap host
  // preparation with native reads; downloads bound each retirement copy so
  // independent work can progress.
  const uint64_t maximum_staging_length =
      transfer->host_completion_required
          ? IREE_HAL_AMD_GPU_PM4_TRANSFER_MAX_DOWNLOAD_LENGTH
          : IREE_HAL_AMD_GPU_PM4_TRANSFER_MAX_UPLOAD_LENGTH;
  const uint64_t operation_length =
      iree_hal_amd_gpu_transfer_operation_length(operation);
  const bool download =
      operation->type == IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
  const bool overlap = transfer->staging_capacity &&
                       operation_length > transfer->staging_capacity;
  uint64_t staging_window_length =
      staging ? iree_min(overlap ? staging->capacity / 2 : staging->capacity,
                         maximum_staging_length)
              : 0;
  if (download &&
      operation_length >= IREE_HAL_AMD_GPU_PM4_TRANSFER_MAX_DOWNLOAD_LENGTH) {
    // Bulk downloads overlap GPU transport with the preceding host copy even
    // when a previous request has grown the ring beyond this payload's size.
    staging_window_length =
        iree_min(staging_window_length, operation_length / 2);
  }
  const bool staged =
      iree_hal_amd_gpu_transfer_operation_has_payload(operation);
  // A blit needs one isolated argument granule. Coexistence with DMA on
  // the same queue does not grant other operations access to the program site.
  const uint64_t granule = queue->options.barriers.shader_input_granule;
  const bool program =
      operation->prefer_program && arguments->capacity >= granule;
  if (transfer->staging_capacity &&
      (!staging || staging->capacity < transfer->staging_capacity)) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_TRANSFERS;
  }
  iree_hal_amd_gpu_pm4_transfer_span_t argument_span = {0};
  if (program) {
    argument_span = iree_hal_amd_gpu_pm4_transfer_reserve(
        arguments,
        (uint64_t)iree_atomic_load(&queue->completed.arguments,
                                   iree_memory_order_acquire),
        granule);
    if (argument_span.available < granule) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
    }
  }
  iree_hal_amd_gpu_pm4_transfer_span_t staging_span = {0};
  uint64_t staging_granule = 1;
  if (staging && (!program || staged)) {
    // Shaders can still be fetching upload bytes or writing a download while
    // the host fills the next span. Isolate both directions. A smaller
    // dedicated allocation belongs to one shader publication in its entirety.
    // CP DMA drains between publications and can keep byte-sized credits.
    staging_granule = program ? iree_min(granule, staging->capacity) : 1;
    staging_span = iree_hal_amd_gpu_pm4_transfer_reserve(
        staging,
        (uint64_t)iree_atomic_load(&queue->completed.transfers,
                                   iree_memory_order_acquire),
        staging_granule);
  }
  // Admission reserves launch capacity beyond native waits. Keep 96 words for
  // signals, retirement, notification, and alignment, leaving room for DMA
  // packets even at the maximum admitted native fan-in.
  const uint32_t word_budget =
      iree_min(queue->producer.ring.capacity / 2, 16384u);
  const uint32_t maximum_wait_words =
      first ? submission->entry.native_wait_count * 7 : 0;
  iree_hal_amd_gpu_dma_transfer_chunk_t chunk;
  const uint32_t word_capacity =
      iree_min(IREE_HAL_AMD_GPU_DMA_TRANSFER_MAX_WORDS,
               word_budget - maximum_wait_words - 96);
  const iree_byte_span_t argument_bytes = iree_make_byte_span(
      arguments->memory.contents.data + argument_span.offset,
      argument_span.available);
  const iree_byte_span_t staging_bytes = iree_make_byte_span(
      staging ? staging->memory.contents.data + staging_span.offset : NULL,
      iree_min(staging_span.available, staging_window_length));
  const uint64_t staging_address =
      staging ? staging->address + staging_span.offset : 0;
  uint32_t argument_length = 0;
  iree_status_t status =
      program ? iree_hal_amd_gpu_pm4_transfer_prepare_program_chunk(
                    transfer, &queue->options.programs->blit, word_capacity,
                    argument_bytes, arguments->address + argument_span.offset,
                    staging_bytes, staging_address, &chunk, &argument_length)
              : iree_hal_amd_gpu_dma_transfer_prepare_chunk(
                    &iree_hal_amd_gpu_pm4_transfer_encoding, transfer,
                    word_capacity, staging_bytes, staging_address, &chunk);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_pm4_abandon(queue, submission, status);
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
  }
  if (!chunk.word_count) {
    // Aligned fills and device copies need no payload storage. A narrow fill
    // edge first discovers its transport requirement at native address
    // resolution.
    if (!staging) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_TRANSFERS;
    }
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  const bool terminal = chunk.next.index == transfer->count;
  iree_hal_amd_gpu_pm4_barrier_t before =
      first ? submission->before : (iree_hal_amd_gpu_pm4_barrier_t){0};
  // Every preceding publication drains its own CP DMA before retirement.
  before.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  if (argument_length || chunk.staging_length > chunk.download.length) {
    // Host-written ABI and transport bytes need visibility even with empty
    // payload barriers.
    before.acquire_cache_control |= queue->options.barriers.acquire;
  }
  iree_hal_amd_gpu_pm4_barrier_t after =
      terminal ? submission->after : (iree_hal_amd_gpu_pm4_barrier_t){0};
  // Earlier publications drain their own DMA. A shader-only piece has no
  // DMA producer to join; RELEASE_MEM joins its dispatch before signaling.
  if (program) {
    after.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  } else {
    after.execution |= IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  }
  if (chunk.download.length) {
    after.release_cache_control |= queue->options.barriers.release;
  }
  const bool native_signal =
      terminal && !transfer->host_completion_required &&
      iree_hal_amd_gpu_pm4_needs_native_signal(submission->signals);
  const iree_hal_amd_gpu_signal_pool_t* joined_pool =
      iree_hal_amd_gpu_pm4_joined_signal_pool(queue, before);
  const uint32_t wait_words =
      first ? iree_hal_amd_gpu_pm4_wait_word_count(
                  joined_pool, submission->wait_count, submission->waits,
                  submission->entry.native_wait_count)
            : 0;
  const uint32_t body_words =
      wait_words + chunk.word_count +
      iree_hal_amd_gpu_pm4_barrier_word_count(before) +
      iree_hal_amd_gpu_pm4_barrier_tail_word_count(after) +
      (native_signal ? 8 : 14) + (queue->kernel ? 0 : 8);
  iree_hal_amd_gpu_pm4_ring_t candidate = queue->producer.ring;
  iree_hal_amd_gpu_pm4_ring_reservation_t reservation;
  if (!iree_hal_amd_gpu_pm4_ring_try_reserve(
          &candidate,
          (uint64_t)iree_atomic_load(&queue->completed.words,
                                     iree_memory_order_acquire),
          body_words, &reservation)) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  if (native_signal) {
    submission->signal = iree_hal_amd_gpu_signal_pool_try_acquire(
        &queue->options.signals->pool, 0);
    if (!submission->signal) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SIGNALS;
    }
  }
  iree_hal_amd_gpu_pm4_retirement_slot_t* slot =
      &queue->issued[position & queue->retirement.capacity_mask];
  if (queue->kernel) {
    slot->rollback_transfers = chunk.staging_length ? staging : NULL;
    slot->rollback_transfer_bytes = staging ? staging->end : 0;
  }
  if (argument_length) {
    // Both argument frontiers advance in whole granules. All the records in
    // this span are authored before publication and retire together.
    arguments->end =
        argument_span.start + iree_align_uint64(argument_length, granule);
  }
  if (chunk.staging_length) {
    staging->end = staging_span.start +
                   iree_align_uint64(chunk.staging_length, staging_granule);
  }
  slot->consumed_transfers = staging ? staging->end : 0;
  queue->producer.ring.reserved_words = candidate.reserved_words;
  transfer->cursor = chunk.next;
  uint32_t* words = iree_hal_amd_gpu_pm4_wait_emit(
      reservation.words, joined_pool, first ? submission->wait_count : 0,
      submission->waits);
  words = iree_hal_amd_gpu_pm4_barrier_emit(words, before);
  iree_memcpy_write_only(words, chunk.words, chunk.word_count * sizeof(*words));
  words += chunk.word_count;
  return iree_hal_amd_gpu_pm4_publish_commit(
      queue, submission, position, &reservation, body_words, 0, wait_words / 7,
      words, after, arguments->end, chunk.download, terminal);
}

static_assert(
    IREE_HAL_AMD_GPU_PM4_INLINE_BYTE_CAPACITY / sizeof(uint32_t) + 8 <=
        IREE_HAL_AMD_GPU_PM4_DISPATCH_MAX_WORDS,
    "inline packets and their acquire must fit the queue wait budget");
static_assert(IREE_HAL_AMD_GPU_PM4_PACKET_FIXUP_WORD_CAPACITY *
                      sizeof(uint32_t) <=
                  IREE_HAL_AMD_GPU_PM4_INLINE_BYTE_CAPACITY,
              "resident packet fixups must fit the shared publication scratch");

// Claims the session's thread-trace bracket for a captured operation on a
// USER ring. KERNEL publication prepares a piece that native capacity can
// defer, which a device-wide bracket cannot follow.
static const iree_hal_amd_gpu_pm4_thread_trace_config_t*
iree_hal_amd_gpu_pm4_trace_claim(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_profile_operation_t* profile) {
  return queue->kernel
             ? NULL
             : iree_hal_amd_gpu_profile_trace_claim(queue->profile, profile);
}

// Admits a captured operation on a USER ring into the session's sampled
// counter range, for the same reason traces are claimed there only. A
// recording passes the counter layout it was recorded with.
static const iree_hal_amd_gpu_profile_counter_storage_t*
iree_hal_amd_gpu_pm4_counter_claim(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_profile_operation_t* profile,
    const uint64_t* recorded_signature) {
  return queue->kernel ? NULL
                       : iree_hal_amd_gpu_profile_counter_claim(
                             queue->profile, profile, recorded_signature);
}

// True when the ring can ever hold a body of |word_count| DWORDs: its padded
// extent stays strictly inside half the ring and within one publication. A
// body that cannot fit would wait for capacity that never comes, so counter
// sequences that push a body past this run their operation unsampled instead.
static bool iree_hal_amd_gpu_pm4_ring_admits(
    const iree_hal_amd_gpu_pm4_queue_t* queue, uint32_t word_count) {
  return word_count + 9 <
         iree_min(queue->producer.ring.capacity / 2, UINT32_C(16384));
}

// Marks every raw counter sample of an operation unwritten, so a copy that
// never ran cannot read as a count.
static void iree_hal_amd_gpu_pm4_counter_samples_reset(
    const iree_hal_amd_gpu_pm4_perf_counter_config_t* config,
    const iree_hal_amd_gpu_profile_completion_t* completion) {
  const uint32_t raw_length =
      iree_hal_amd_gpu_pm4_perf_counter_sample_byte_length(config);
  for (uint32_t i = 0; i < completion->count; ++i) {
    uint8_t* raw = (uint8_t*)completion->samples +
                   (iree_host_size_t)i * completion->sample_stride +
                   sizeof(iree_hal_amd_gpu_profile_sample_t);
    iree_hal_amd_gpu_pm4_perf_counter_sample_reset(config, raw);
    iree_hal_amd_gpu_pm4_perf_counter_sample_reset(config, raw + raw_length);
  }
}

// Both representations use one bounded primary submission. A compact recording
// contributes its packets directly. A resident program executes all its blocks
// through a single entry, regardless of the recorded operation count. A claimed
// thread trace brackets the whole program: a resident recording is immutable,
// so its dispatches cannot be bracketed one at a time.
static iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_publish_execute_traced(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position,
    const iree_hal_amd_gpu_pm4_thread_trace_config_t* trace,
    const iree_hal_amd_gpu_profile_counter_storage_t* counters,
    bool* out_counters_fit) {
  iree_hal_amd_gpu_pm4_command_invocation_t* invocation = &submission->execute;
  iree_hal_amd_gpu_pm4_command_program_t* command = invocation->program;
  iree_hal_amd_gpu_program_t* program = &command->resident;
  iree_hal_amd_gpu_profile_operation_t* profile =
      iree_hal_amd_gpu_pm4_submission_profile(submission);
  const uint64_t sample_length = profile ? (uint64_t)profile->completion.count *
                                               profile->completion.sample_stride
                                         : 0;
  uint64_t sample_offset = 0, sample_end = 0;
  if (sample_length) {
    const iree_hal_amd_gpu_byte_reservation_t sample =
        iree_hal_amd_gpu_byte_storage_pool_reserve(
            queue->samples, sample_length, 8, &sample_offset, &sample_end);
    if (sample != IREE_HAL_AMD_GPU_BYTE_RESERVED) {
      return sample == IREE_HAL_AMD_GPU_BYTE_GROW
                 ? IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SAMPLES
                 : IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
    }
  }
  if (!command->inline_program && !invocation->instance) {
    invocation->instance = iree_hal_amd_gpu_program_try_acquire(
        program, queue->options.queue_ordinal,
        queue->producer.frontier.pending);
    if (!invocation->instance) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_PROGRAM;
    }
  }
  iree_hal_amd_gpu_program_instance_t* instance = invocation->instance;
  iree_hal_amd_gpu_pm4_program_update_t update = {0};
  if (instance) {
    update = iree_hal_amd_gpu_pm4_program_update(
        program, instance, command->fixup_word_count, command->invariant_fixups,
        command->writes_private_data);
  }
  // A warmed fixed-address body refreshes private grids in resident storage.
  // Only inline data and primary shader launches consume the argument arena.
  const uint32_t argument_length =
      command->inline_program || update.shader_copy || update.shader_fixup_count
          ? command->argument_length
          : 0;
  iree_hal_amd_gpu_byte_storage_t* arguments = queue->producer.arguments;
  uint64_t offset, argument_end;
  const iree_hal_amd_gpu_pm4_publication_result_t argument_result =
      iree_hal_amd_gpu_pm4_reserve_arguments(queue, argument_length,
                                             command->argument_alignment,
                                             &offset, &argument_end);
  if (argument_result != IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED) {
    return argument_result;
  }
  uint64_t values_offset = 0, values_end = 0;
  if (update.shader_fixup_count) {
    const iree_hal_amd_gpu_byte_reservation_t reservation =
        iree_hal_amd_gpu_byte_storage_pool_reserve(
            &queue->values, (uint64_t)command->value_count * 8, 8,
            &values_offset, &values_end);
    if (reservation != IREE_HAL_AMD_GPU_BYTE_RESERVED) {
      return reservation == IREE_HAL_AMD_GPU_BYTE_GROW
                 ? IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_VALUES
                 : IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
    }
  }
  const uint64_t values_address =
      update.shader_fixup_count ? queue->values.current->address + values_offset
                                : 0;
  const uint32_t program_words = command->inline_program
                                     ? 8 + command->entry.word_count
                                     : iree_hal_amd_gpu_pm4_program_word_count(
                                           &queue->options.barriers, update);
  const uint32_t scratch_words = iree_hal_amd_gpu_pm4_scratch_word_count(
      &queue->producer.scratch, command->scratch_wave_byte_length,
      queue->kernel != NULL);
  const uint32_t trace_start_words =
      trace ? iree_hal_amd_gpu_pm4_thread_trace_start_word_count(trace) : 0;
  const uint32_t trace_stop_words =
      trace ? iree_hal_amd_gpu_pm4_thread_trace_stop_word_count(trace) : 0;
  // The counters run from before the program to after it; the recording's
  // own sample sequences bracket each dispatch inside.
  const uint32_t counter_start_words =
      counters ? iree_hal_amd_gpu_pm4_perf_counter_start_word_count(
                     &counters->config)
               : 0;
  const uint32_t counter_stop_words =
      counters
          ? iree_hal_amd_gpu_pm4_perf_counter_stop_word_count(&counters->config)
          : 0;
  const uint32_t prefix_words = submission->entry.native_wait_count * 7 +
                                scratch_words + trace_start_words +
                                counter_start_words + program_words;
  const bool native_signal =
      iree_hal_amd_gpu_pm4_needs_native_signal(submission->signals);
  const bool release_to_host = sample_length || (command->inline_program &&
                                                 command->writes_private_data);
  const iree_hal_amd_gpu_pm4_barrier_t after = {
      .release_cache_control =
          command->release_cache_control |
          (release_to_host ? queue->options.barriers.release : 0),
  };
  const uint32_t tail_words =
      counter_stop_words + trace_stop_words +
      iree_hal_amd_gpu_pm4_barrier_tail_word_count(after) +
      (native_signal ? 8 : 14);
  uint32_t root_padding = 0;
  const bool chain = queue->kernel && !command->inline_program;
  if (chain) {
    root_padding = (0u - prefix_words) & 7u;
    if (root_padding == 1) {
      root_padding += 8;
    }
  }
  const uint32_t entry_words = chain ? prefix_words + root_padding : 0;
  const uint32_t body_words =
      chain ? entry_words + 32
            : prefix_words + tail_words + (queue->kernel ? 0 : 8);
  if (counters && !iree_hal_amd_gpu_pm4_ring_admits(queue, body_words)) {
    // Nothing is reserved or committed yet; the caller retries unsampled.
    *out_counters_fit = false;
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  iree_hal_amd_gpu_pm4_ring_t candidate = queue->producer.ring;
  iree_hal_amd_gpu_pm4_ring_reservation_t reservation;
  if (!iree_hal_amd_gpu_pm4_ring_try_reserve(
          &candidate,
          (uint64_t)iree_atomic_load(&queue->completed.words,
                                     iree_memory_order_acquire),
          body_words, &reservation)) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  if (native_signal) {
    submission->signal = iree_hal_amd_gpu_signal_pool_try_acquire(
        &queue->options.signals->pool, 0);
    if (!submission->signal) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SIGNALS;
    }
  }
  const uint64_t dispatch_id = queue->producer.dispatch_count;
  const uint64_t continuation =
      chain
          ? queue->kernel->address +
                (reservation.words - queue->producer.ring.words + entry_words) *
                    4
          : 0;
  uint8_t* upload = arguments->memory.contents.data + offset;
  const uint64_t sample_address =
      sample_length ? queue->samples->current->address + sample_offset : 0;
  uint32_t prepared_words[IREE_HAL_AMD_GPU_PM4_INLINE_BYTE_CAPACITY / 4];
  iree_status_t status = iree_ok_status();
  if (command->inline_program) {
    status = iree_hal_amd_gpu_pm4_command_invocation_inline(
        invocation, queue->options.queue_ordinal, queue->grid.address,
        dispatch_id, sample_address, arguments->address + offset, upload,
        prepared_words);
  } else if (update.shader_fixup_count || update.fixup_word_count) {
    status = iree_hal_amd_gpu_pm4_command_invocation_write(
        invocation, queue->options.queue_ordinal, queue->grid.address,
        dispatch_id, continuation, sample_address, counters != NULL,
        update.shader_fixup_count
            ? (void*)(queue->values.current->memory.contents.data +
                      values_offset)
            : NULL,
        prepared_words);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_pm4_abandon(queue, submission, status);
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
  }
  arguments->end = argument_end;
  queue->issued[position & queue->retirement.capacity_mask].consumed_values =
      values_end;
  if (values_end) {
    iree_hal_amd_gpu_byte_storage_pool_commit(&queue->values, values_end,
                                              queue->kernel != NULL);
  }
  if (sample_length) {
    profile->completion.samples =
        (void*)(queue->samples->current->memory.contents.data + sample_offset);
    profile->completion.samples_end = sample_end;
    iree_hal_amd_gpu_byte_storage_pool_commit(queue->samples, sample_end,
                                              queue->kernel != NULL);
    if (counters) {
      iree_hal_amd_gpu_pm4_counter_samples_reset(&counters->config,
                                                 &profile->completion);
    }
  }
  queue->producer.ring.reserved_words = candidate.reserved_words;
  queue->producer.dispatch_count = dispatch_id + command->dispatch_count;
  // Program fixups and scratch accesses precede the recorded payload barriers.
  // Those later boundaries cannot replace entry dependencies.
  uint32_t* words = iree_hal_amd_gpu_pm4_wait_emit(
      reservation.words, NULL, submission->wait_count, submission->waits);
  words = iree_hal_amd_gpu_pm4_scratch_emit(words, &queue->producer.scratch,
                                            scratch_words);
  if (trace) {
    // Nothing can reject this piece now; completion owns the bracket.
    profile->traced = true;
    words = iree_hal_amd_gpu_pm4_thread_trace_emit_start(words, trace);
  }
  if (counters) {
    // Inside the trace bracket; completion leaves the sampled range.
    profile->counted = true;
    words = iree_hal_amd_gpu_pm4_perf_counter_emit_start(
        words, &counters->config, counters->state_address);
  }
  if (command->inline_program) {
    words = iree_hal_amd_gpu_pm4_emit_acquire(words,
                                              queue->options.barriers.acquire);
    iree_memcpy_write_only(words, prepared_words,
                           command->entry.word_count * sizeof(*words));
    words += command->entry.word_count;
  } else {
    words = iree_hal_amd_gpu_pm4_program_emit(
        program, instance, command->entry, &queue->options.barriers,
        arguments->address + offset, values_address, (void*)upload, update,
        prepared_words, root_padding, words);
  }
  if (counters) {
    // The primary ring resumes here when the resident program returns.
    words =
        iree_hal_amd_gpu_pm4_perf_counter_emit_stop(words, &counters->config);
  }
  if (trace) {
    words = iree_hal_amd_gpu_pm4_thread_trace_emit_stop(words, trace);
  }
  return iree_hal_amd_gpu_pm4_publish_commit(
      queue, submission, position, &reservation, body_words, entry_words,
      submission->entry.native_wait_count, words, after, arguments->end,
      (iree_hal_amd_gpu_download_t){0}, true);
}

iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_execute(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position) {
  iree_hal_amd_gpu_profile_operation_t* profile =
      iree_hal_amd_gpu_pm4_submission_profile(submission);
  const iree_hal_amd_gpu_pm4_thread_trace_config_t* trace =
      iree_hal_amd_gpu_pm4_trace_claim(queue, profile);
  // Counter samples need the timestamp storage their raw words follow.
  const iree_hal_amd_gpu_profile_counter_storage_t* counters =
      profile && profile->completion.sample_stride
          ? iree_hal_amd_gpu_pm4_counter_claim(
                queue, profile, &submission->execute.program->counter_signature)
          : NULL;
  bool counters_fit = true;
  iree_hal_amd_gpu_pm4_publication_result_t result =
      iree_hal_amd_gpu_pm4_publish_execute_traced(
          queue, submission, position, trace, counters, &counters_fit);
  if (!counters_fit) {
    // The start and stop sequences do not fit this ring next to the program.
    iree_hal_amd_gpu_profile_counter_cancel(queue->profile, profile);
    iree_hal_amd_gpu_profile_counter_skip(queue->profile, profile);
    counters = NULL;
    result = iree_hal_amd_gpu_pm4_publish_execute_traced(
        queue, submission, position, trace, NULL, &counters_fit);
  }
  // Capacity, growth and rejection all leave before any word is written.
  if (trace && !profile->traced) {
    iree_hal_amd_gpu_profile_trace_cancel(queue->profile);
  }
  if (counters && !profile->counted) {
    iree_hal_amd_gpu_profile_counter_cancel(queue->profile, profile);
  }
  return result;
}

static iree_hal_amd_gpu_pm4_publication_result_t
iree_hal_amd_gpu_pm4_publish_dispatch_traced(
    iree_hal_amd_gpu_pm4_queue_t* queue, uint64_t position,
    uint32_t scratch_required,
    const iree_hal_amd_gpu_pm4_dispatch_publication_t* request,
    uint64_t* addresses, iree_hal_amd_gpu_pm4_submission_t** inout_submission,
    iree_status_t* out_status,
    const iree_hal_amd_gpu_pm4_thread_trace_config_t* trace, bool* out_traced,
    const iree_hal_amd_gpu_profile_counter_storage_t* counters,
    bool* out_counted, bool* out_counters_fit) {
  const iree_hal_amd_gpu_pm4_dispatch_request_t* dispatch_request =
      request->dispatch;
  const iree_hal_amd_gpu_pm4_function_t* function = dispatch_request->function;
  const bool indirect_parameters =
      function && iree_any_bit_set(dispatch_request->flags,
                                   IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS);
  const bool dispatch =
      function && (indirect_parameters ||
                   (dispatch_request->launch.geometry.workgroup_count[0] &&
                    dispatch_request->launch.geometry.workgroup_count[1] &&
                    dispatch_request->launch.geometry.workgroup_count[2]));
  const bool cooperative = dispatch && (dispatch_request->flags &
                                        IREE_HAL_DISPATCH_FLAG_COOPERATIVE);
  const bool indirect =
      iree_hal_dispatch_uses_indirect_arguments(dispatch_request->flags);
  if (dispatch && function->packet_kernel_object && !queue->packets) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_PACKETS;
  }
  const iree_hal_amd_gpu_pm4_dispatch_storage_t argument_storage =
      dispatch ? iree_hal_amd_gpu_pm4_dispatch_storage(function,
                                                       dispatch_request->flags)
               : (iree_hal_amd_gpu_pm4_dispatch_storage_t){0};
  iree_hal_amd_gpu_profile_operation_t* profile = request->profile;
  const uint64_t sample_length = dispatch && profile
                                     ? (uint64_t)profile->completion.count *
                                           profile->completion.sample_stride
                                     : 0;
  uint64_t sample_offset = 0, sample_end = 0;
  if (sample_length) {
    const iree_hal_amd_gpu_byte_reservation_t sample =
        iree_hal_amd_gpu_byte_storage_pool_reserve(
            queue->samples, sample_length, 8, &sample_offset, &sample_end);
    if (sample != IREE_HAL_AMD_GPU_BYTE_RESERVED) {
      return sample == IREE_HAL_AMD_GPU_BYTE_GROW
                 ? IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SAMPLES
                 : IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
    }
  }
  iree_hal_amd_gpu_byte_storage_t* arguments = queue->producer.arguments;
  uint64_t argument_offset, argument_end;
  const iree_hal_amd_gpu_pm4_publication_result_t argument_result =
      iree_hal_amd_gpu_pm4_reserve_arguments(queue, argument_storage.length,
                                             argument_storage.alignment,
                                             &argument_offset, &argument_end);
  if (argument_result != IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED) {
    return argument_result;
  }
  uint64_t argument_address =
      argument_storage.length ? arguments->address + argument_offset : 0;
  iree_hal_amd_gpu_pm4_barrier_t before = request->before;
  // Transfer chunks and resident-program exits join their own CP DMA. Direct
  // dispatch setup also joins its copies before launching, so neither boundary
  // of this publication has outstanding CP DMA to drain.
  before.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  iree_hal_amd_gpu_pm4_barrier_t after = request->after;
  after.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  if (dispatch) {
    if (cooperative) {
      // Exclusive queue admission prevents competition from other queues;
      // these joins also prevent two resident grids on this queue competing
      // for the resources each was independently admitted to occupy.
      before.execution |= IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE;
      after.execution |= IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE;
    }
    // Loading has already published the immutable instructions. Host argument
    // publication remains mandatory with an empty optional payload boundary.
    before.acquire_cache_control |= queue->options.barriers.acquire;
    if (function->launch.requirements &
        IREE_HAL_AMD_GPU_PM4_LAUNCH_REQUIREMENT_TSAN) {
      before.execution |= IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE;
      before.release_cache_control |= queue->options.barriers.shader;
      before.acquire_cache_control |= queue->options.barriers.shader;
    }
  }
  const uint32_t prepare_words =
      dispatch && argument_storage.prepare_offset != UINT32_MAX
          ? IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_WORDS
          : 0u;
  // The helper-to-kernel dependency can leave hidden counts or dispatch
  // packet geometry dirty in L2. Write them back before retirement lets the
  // host overwrite those slots, even when it never reads the old contents.
  if (sample_length || prepare_words) {
    after.release_cache_control |= queue->options.barriers.release;
  }
  const uint32_t launch_words =
      dispatch ? prepare_words +
                     (function->launch.user_data_count
                          ? 24 + function->launch.user_data_count
                          : 22) +
                     (indirect_parameters ? 4 : 5)
               : 0;
  const bool native_signal =
      iree_hal_amd_gpu_pm4_needs_native_signal(request->signals);
  const uint32_t scratch_words = iree_hal_amd_gpu_pm4_scratch_word_count(
      &queue->producer.scratch, scratch_required, queue->kernel != NULL);
  const iree_hal_amd_gpu_signal_pool_t* joined_pool =
      iree_hal_amd_gpu_pm4_joined_signal_pool(queue, before);
  const uint32_t wait_words = iree_hal_amd_gpu_pm4_wait_word_count(
      joined_pool, request->wait_count, request->waits,
      request->native_wait_count);
  iree_hal_amd_gpu_pm4_barrier_t grid_source = {0};
  uint32_t grid_prefix_words = 0;
  if (cooperative) {
    if (indirect_parameters) {
      // The dynamic total is an input to the command processor. Consume the
      // request dependency before copying it, then separately publish the CP
      // writes to the cooperative shader below.
      grid_source = before;
      before = (iree_hal_amd_gpu_pm4_barrier_t){
          .acquire_cache_control =
              queue->options.barriers.command_processor_bypasses_l2
                  ? queue->options.barriers.acquire
                  : queue->options.barriers.shader,
      };
    } else {
      // The fixed reset carries its own compute join immediately before the
      // write. Leave the remaining cache work after the write so it also
      // publishes the new record.
      grid_prefix_words = 2;
      before.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE;
    }
  }
  // A dispatch with no workgroups launches nothing to trace or count, and
  // raw counter samples follow a timestamp pair.
  if (!dispatch) {
    trace = NULL;
  }
  if (!dispatch || !sample_length) {
    counters = NULL;
  }
  const uint32_t trace_words =
      trace ? iree_hal_amd_gpu_pm4_thread_trace_start_word_count(trace) +
                  iree_hal_amd_gpu_pm4_thread_trace_stop_word_count(trace)
            : 0;
  const uint32_t counter_words =
      counters ? iree_hal_amd_gpu_pm4_perf_counter_start_word_count(
                     &counters->config) +
                     2 * iree_hal_amd_gpu_pm4_perf_counter_sample_word_count(
                             &counters->config) +
                     iree_hal_amd_gpu_pm4_perf_counter_stop_word_count(
                         &counters->config)
               : 0;
  const uint32_t body_words =
      wait_words + launch_words + scratch_words + trace_words + counter_words +
      (cooperative ? grid_prefix_words + 4 +
                         sizeof(iree_hal_amd_gpu_grid_sync_t) / sizeof(uint32_t)
                   : 0) +
      (cooperative && indirect_parameters ? 6 : 0) + (sample_length ? 16 : 0) +
      iree_hal_amd_gpu_pm4_barrier_word_count(grid_source) +
      iree_hal_amd_gpu_pm4_barrier_word_count(before) +
      iree_hal_amd_gpu_pm4_barrier_tail_word_count(after) +
      (native_signal ? 8 : 14) + (queue->kernel ? 0 : 8);
  if (counters && !iree_hal_amd_gpu_pm4_ring_admits(queue, body_words)) {
    // Nothing is reserved or committed yet; the caller retries unsampled.
    *out_counters_fit = false;
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  iree_hal_amd_gpu_pm4_ring_t candidate = queue->producer.ring;
  iree_hal_amd_gpu_pm4_ring_reservation_t reservation;
  if (!iree_hal_amd_gpu_pm4_ring_try_reserve(
          &candidate,
          (uint64_t)iree_atomic_load(&queue->completed.words,
                                     iree_memory_order_acquire),
          body_words, &reservation)) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  uint64_t parameters_address = 0;
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       dispatch && i < dispatch_request->bindings.count &&
       iree_status_is_ok(status);
       ++i) {
    status = iree_hal_amd_gpu_dispatch_resolve_address(
        queue->base.queue_family, IREE_HAL_MEMORY_SITE_PROGRAM,
        dispatch_request->bindings.values[i],
        indirect ? IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS
                 : IREE_HAL_BUFFER_USAGE_STORAGE |
                       IREE_HAL_BUFFER_USAGE_DISPATCH_UNIFORM_READ,
        indirect ? IREE_HAL_MEMORY_ACCESS_READ : 0, &addresses[i]);
  }
  if (indirect_parameters && iree_status_is_ok(status)) {
    status = iree_hal_amd_gpu_dispatch_resolve_address(
        queue->base.queue_family, IREE_HAL_MEMORY_SITE_QUEUE,
        dispatch_request->parameters,
        IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS,
        IREE_HAL_MEMORY_ACCESS_READ, &parameters_address);
    const iree_device_size_t required_alignment =
        iree_hal_dispatch_indirect_parameters_required_alignment(
            dispatch_request->flags);
    if (iree_status_is_ok(status) &&
        (parameters_address & (required_alignment - 1))) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "indirect parameter address is misaligned");
    }
  }
  if (dispatch && indirect && iree_status_is_ok(status)) {
    argument_address = addresses[0];
    if (argument_address & (function->base.kernarg->alignment - 1)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "indirect kernarg address is misaligned");
    }
  }
  if (!iree_status_is_ok(status)) {
    *out_status = status;
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
  }
  iree_hal_amd_gpu_signal_t* signal = NULL;
  if (native_signal) {
    signal = iree_hal_amd_gpu_signal_pool_try_acquire(
        &queue->options.signals->pool, 0);
    if (!signal) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SIGNALS;
    }
  }
  iree_hal_amd_gpu_pm4_submission_t* submission = *inout_submission;
  if (!submission) {
    iree_hal_amd_gpu_pm4_retirement_slot_t* slot =
        &queue->issued[position & queue->retirement.capacity_mask];
    status = iree_hal_amd_gpu_pm4_submission_create_retirement(
        &queue->captures,
        iree_make_byte_span(slot->capture, sizeof(slot->capture)),
        dispatch_request, request->wait_count, request->waits,
        request->native_wait_count, request->signals, request->before,
        request->after, profile, &submission);
    if (!iree_status_is_ok(status)) {
      iree_hal_amd_gpu_signal_release(signal);
      *out_status = status;
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
    }
    *inout_submission = submission;
    profile = iree_hal_amd_gpu_pm4_submission_profile(submission);
  }
  submission->signal = signal;
  arguments->end = argument_end;
  // Reservation commits only the advancing position; ring geometry is fixed.
  queue->producer.ring.reserved_words = candidate.reserved_words;
  if (argument_storage.length && !indirect) {
    iree_hal_amd_gpu_dispatch_emplace_arguments(
        &function->base, &dispatch_request->launch.geometry,
        dispatch_request->constants, addresses, dispatch_request->flags,
        arguments->memory.contents.data + argument_offset);
  }
  uint64_t packet_address = 0;
  if (dispatch && function->packet_kernel_object) {
    const uint64_t packet_offset =
        (position & queue->retirement.capacity_mask) *
        queue->options.barriers.shader_input_granule;
    packet_address = queue->packets->address + packet_offset;
    iree_hal_amd_gpu_pm4_dispatch_packet_t* packet =
        (void*)(queue->packets->memory.contents.data + packet_offset);
    iree_hal_amd_gpu_pm4_dispatch_emplace_packet(
        function, &dispatch_request->launch, dispatch_request->flags, packet);
    packet->kernarg_address = argument_address;
  }
  uint32_t* words = iree_hal_amd_gpu_pm4_wait_emit(
      reservation.words, joined_pool, request->wait_count, request->waits);
  words = iree_hal_amd_gpu_pm4_barrier_emit(words, grid_source);
  if (cooperative) {
    // Reuse the record on the device timeline. Fixed grids join the previous
    // user here; indirect grids joined their source before the CP read above.
    if (!indirect_parameters) {
      words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
    }
    iree_hal_amd_gpu_grid_sync_t grid;
    iree_hal_amd_gpu_dispatch_emplace_grid_sync(
        function->base.kernarg, &dispatch_request->launch.geometry,
        dispatch_request->flags, queue->grid.address,
        arguments->memory.contents.data + argument_offset, &grid);
    words = iree_hal_amd_gpu_pm4_emit_write(words, queue->grid.address,
                                            sizeof(grid) / sizeof(uint32_t),
                                            (const uint32_t*)&grid);
    if (indirect_parameters) {
      words = iree_hal_amd_gpu_pm4_emit_copy64(
          words,
          parameters_address +
              offsetof(iree_hal_dispatch_cooperative_indirect_parameters_t,
                       total_workgroup_count),
          queue->grid.address +
              offsetof(iree_hal_amd_gpu_grid_sync_t, workgroup_count));
    }
  }
  words = iree_hal_amd_gpu_pm4_barrier_emit(words, before);
  words = iree_hal_amd_gpu_pm4_scratch_emit(words, &queue->producer.scratch,
                                            scratch_words);
  if (dispatch) {
    if (prepare_words) {
      const uint64_t offset = argument_offset + argument_storage.prepare_offset;
      const uint64_t address = arguments->address + offset;
      iree_hal_amd_gpu_pm4_grid_emplace(
          address, parameters_address, indirect ? 0 : argument_address,
          packet_address,
          indirect ? (iree_hal_amd_gpu_kernarg_grid_t){0}
                   : function->base.kernarg->grid,
          arguments->memory.contents.data + offset);
      words = iree_hal_amd_gpu_pm4_dispatch_emit_prepare(
          words, &queue->options.programs->grids, address,
          queue->options.barriers.shader);
    }
    const iree_hal_amd_gpu_pm4_launch_inputs_t inputs = {
        .dispatch_pointer = packet_address,
        .kernarg_pointer = argument_address,
        .dispatch_id = queue->producer.dispatch_count++,
        .private_segment_size =
            (function->base.metadata->private_segment_fixed_size + 3u) & ~3u};
    words = iree_hal_amd_gpu_pm4_launch_emit(
        words, &function->launch,
        dispatch_request->launch.geometry.workgroup_size,
        dispatch_request->launch.geometry.partial_size,
        dispatch_request->launch.geometry.group_segment_byte_length, &inputs);
    const uint32_t initiator = iree_hal_amd_gpu_pm4_launch_dispatch_initiator(
        &function->launch, dispatch_request->launch.geometry.partial_size);
    const uint64_t sample_address =
        sample_length ? queue->samples->current->address + sample_offset : 0;
    if (trace) {
      // Outside the clock samples: the dispatch interval excludes the trace's
      // own register programming and its finish wait.
      profile->traced = true;
      *out_traced = true;
      words = iree_hal_amd_gpu_pm4_thread_trace_emit_start(words, trace);
    }
    // The two raw counter samples follow the dispatch's timestamp pair.
    const uint64_t counter_address =
        sample_address + sizeof(iree_hal_amd_gpu_profile_sample_t);
    if (sample_length) {
      profile->completion.samples =
          (void*)(queue->samples->current->memory.contents.data +
                  sample_offset);
      profile->completion.samples_end = sample_end;
      iree_hal_amd_gpu_byte_storage_pool_commit(queue->samples, sample_end,
                                                queue->kernel != NULL);
      if (counters) {
        // Outside the clock samples, like the trace: the dispatch interval
        // excludes the counter programming and the register copies.
        profile->counted = true;
        *out_counted = true;
        iree_hal_amd_gpu_pm4_counter_samples_reset(&counters->config,
                                                   &profile->completion);
        words = iree_hal_amd_gpu_pm4_perf_counter_emit_start(
            words, &counters->config, counters->state_address);
        words = iree_hal_amd_gpu_pm4_perf_counter_emit_sample(
            words, &counters->config, counter_address);
      }
      words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
      words = iree_hal_amd_gpu_pm4_emit_clock(words, sample_address, true);
    }
    if (indirect_parameters) {
      words = iree_hal_amd_gpu_pm4_emit_dispatch_indirect(
          words, parameters_address, initiator);
    } else {
      words = iree_hal_amd_gpu_pm4_emit_dispatch_direct(
          words, dispatch_request->launch.geometry.workgroup_count, initiator);
    }
    if (sample_length) {
      words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
      words = iree_hal_amd_gpu_pm4_emit_clock(words, sample_address + 8, true);
    }
    if (counters) {
      words = iree_hal_amd_gpu_pm4_perf_counter_emit_sample(
          words, &counters->config,
          counter_address +
              iree_hal_amd_gpu_pm4_perf_counter_sample_byte_length(
                  &counters->config));
      words =
          iree_hal_amd_gpu_pm4_perf_counter_emit_stop(words, &counters->config);
    }
    if (trace) {
      words = iree_hal_amd_gpu_pm4_thread_trace_emit_stop(words, trace);
    }
  }
  return iree_hal_amd_gpu_pm4_publish_commit(
      queue, submission, position, &reservation, body_words, 0, wait_words / 7,
      words, after, argument_end, (iree_hal_amd_gpu_download_t){0}, true);
}

iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_dispatch(
    iree_hal_amd_gpu_pm4_queue_t* queue, uint64_t position,
    uint32_t scratch_required,
    const iree_hal_amd_gpu_pm4_dispatch_publication_t* request,
    uint64_t* addresses, iree_hal_amd_gpu_pm4_submission_t** inout_submission,
    iree_status_t* out_status) {
  // The operation still lives in the request or an earlier deferred capture;
  // either way its selection facts are final.
  iree_hal_amd_gpu_profile_operation_t* profile =
      *inout_submission
          ? iree_hal_amd_gpu_pm4_submission_profile(*inout_submission)
          : request->profile;
  const iree_hal_amd_gpu_pm4_thread_trace_config_t* trace =
      iree_hal_amd_gpu_pm4_trace_claim(queue, profile);
  const iree_hal_amd_gpu_profile_counter_storage_t* counters =
      iree_hal_amd_gpu_pm4_counter_claim(queue, profile, NULL);
  bool traced = false, counted = false, counters_fit = true;
  iree_hal_amd_gpu_pm4_publication_result_t result =
      iree_hal_amd_gpu_pm4_publish_dispatch_traced(
          queue, position, scratch_required, request, addresses,
          inout_submission, out_status, trace, &traced, counters, &counted,
          &counters_fit);
  if (!counters_fit) {
    // The start, two sample and stop sequences do not fit this ring next to
    // the dispatch. The first attempt left before creating a submission.
    iree_hal_amd_gpu_profile_counter_cancel(queue->profile, profile);
    iree_hal_amd_gpu_profile_counter_skip(queue->profile, profile);
    counters = NULL;
    result = iree_hal_amd_gpu_pm4_publish_dispatch_traced(
        queue, position, scratch_required, request, addresses, inout_submission,
        out_status, trace, &traced, NULL, &counted, &counters_fit);
  }
  if (trace && !traced) {
    iree_hal_amd_gpu_profile_trace_cancel(queue->profile);
  }
  if (counters && !counted) {
    // The operation may have moved into the submission; both hold the grant.
    iree_hal_amd_gpu_profile_counter_cancel(
        queue->profile,
        *inout_submission
            ? iree_hal_amd_gpu_pm4_submission_profile(*inout_submission)
            : profile);
  }
  return result;
}

iree_hal_amd_gpu_pm4_publication_result_t iree_hal_amd_gpu_pm4_publish_control(
    iree_hal_amd_gpu_pm4_queue_t* queue,
    iree_hal_amd_gpu_pm4_submission_t* submission, uint64_t position) {
  uint64_t target = 0;
  iree_status_t status = iree_hal_amd_gpu_control_resolve(
      &submission->control.target, submission->control.command, &target);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_pm4_abandon(queue, submission, status);
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED;
  }
  const bool program = iree_hal_amd_gpu_control_uses_program(
      queue->base.queue_family, submission->control.target.buffer,
      submission->control.command);
  iree_hal_amd_gpu_byte_storage_t* arguments = queue->producer.arguments;
  uint64_t argument_offset = 0, argument_end = arguments->end;
  if (program) {
    const iree_hal_amd_gpu_pm4_publication_result_t argument_result =
        iree_hal_amd_gpu_pm4_reserve_arguments(
            queue, sizeof(iree_hal_amd_gpu_control_program_arguments_t), 8,
            &argument_offset, &argument_end);
    if (argument_result != IREE_HAL_AMD_GPU_PM4_PUBLICATION_FINISHED) {
      return argument_result;
    }
  }
  iree_hal_amd_gpu_pm4_barrier_t before = submission->before;
  iree_hal_amd_gpu_pm4_barrier_t after = submission->after;
  iree_hal_amd_gpu_pm4_barrier_control(
      &queue->options.barriers, program, submission->control.command.flags,
      (submission->control.command.flags & IREE_HAL_ATOMIC_FLAG_RELEASE)
          ? IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE
          : 0,
      0, &before, &after);
  if (program) {
    // The host writes the shader's target address and operand into a reusable
    // slot. Acquire those bytes from system memory even for a relaxed atomic
    // with no caller-supplied payload barriers.
    before.acquire_cache_control |= queue->options.barriers.acquire;
  }
  // Every earlier publication joins its own DMA before leaving the CP.
  before.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  after.execution &= ~IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  const bool native_signal =
      iree_hal_amd_gpu_pm4_needs_native_signal(submission->signals);
  const iree_hal_amd_gpu_signal_pool_t* joined_pool =
      iree_hal_amd_gpu_pm4_joined_signal_pool(queue, before);
  const uint32_t wait_words = iree_hal_amd_gpu_pm4_wait_word_count(
      joined_pool, submission->wait_count, submission->waits,
      submission->entry.native_wait_count);
  const uint32_t body_words =
      wait_words +
      (program
           ? 31
           : iree_hal_amd_gpu_control_word_count(submission->control.command)) +
      iree_hal_amd_gpu_pm4_barrier_word_count(before) +
      iree_hal_amd_gpu_pm4_barrier_tail_word_count(after) +
      (native_signal ? 8 : 14) + (queue->kernel ? 0 : 8);
  iree_hal_amd_gpu_pm4_ring_t candidate = queue->producer.ring;
  iree_hal_amd_gpu_pm4_ring_reservation_t reservation;
  if (!iree_hal_amd_gpu_pm4_ring_try_reserve(
          &candidate,
          (uint64_t)iree_atomic_load(&queue->completed.words,
                                     iree_memory_order_acquire),
          body_words, &reservation)) {
    return IREE_HAL_AMD_GPU_PM4_PUBLICATION_CAPACITY;
  }
  if (native_signal) {
    submission->signal = iree_hal_amd_gpu_signal_pool_try_acquire(
        &queue->options.signals->pool, 0);
    if (!submission->signal) {
      return IREE_HAL_AMD_GPU_PM4_PUBLICATION_GROW_SIGNALS;
    }
  }
  queue->producer.ring.reserved_words = candidate.reserved_words;
  uint32_t* words =
      iree_hal_amd_gpu_pm4_wait_emit(reservation.words, joined_pool,
                                     submission->wait_count, submission->waits);
  words = iree_hal_amd_gpu_pm4_barrier_emit(words, before);
  if (program) {
    *(iree_hal_amd_gpu_control_program_arguments_t*)(arguments->memory.contents
                                                         .data +
                                                     argument_offset) =
        iree_hal_amd_gpu_control_program_arguments(target,
                                                   submission->control.command);
    arguments->end = argument_end;
    words = iree_hal_amd_gpu_pm4_control_program_emit(
        words,
        &queue->options.programs
             ->control[iree_hal_amd_gpu_control_program_index(
                 submission->control.command)],
        arguments->address + argument_offset);
  } else {
    words = iree_hal_amd_gpu_control_emit(words, target,
                                          submission->control.command);
  }
  return iree_hal_amd_gpu_pm4_publish_commit(
      queue, submission, position, &reservation, body_words, 0, wait_words / 7,
      words, after, argument_end, (iree_hal_amd_gpu_download_t){0}, true);
}
