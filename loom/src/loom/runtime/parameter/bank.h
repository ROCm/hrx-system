// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_RUNTIME_PARAMETER_BANK_H_
#define LOOM_RUNTIME_PARAMETER_BANK_H_

#include "loom/runtime/command/program.h"
#include "loom/runtime/device/device.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/parameter/weights.h"

#ifdef __cplusplus
extern "C" {
#endif

// One owned bank of immutable checkpoint roots. Plans and their fixed-buffer
// views belong to the bank; execution residencies borrow its physical group.
// All operations share the pool's serialized parameter owner, except for
// exclusive source preparation of individual plans on the shared cold worker.
typedef struct loom_runtime_parameter_bank_t loom_runtime_parameter_bank_t;

// Resolves one domain in device-visible host storage or the model's device
// pool. Only elastic device domains can use an arena. Fixed roots join
// |batches| for admission with model storage. The caller owns the plan and
// populated slots even on partial failure (see loom_runtime_weights_allocate).
iree_status_t loom_runtime_parameter_allocate_roots(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool, bool host_local,
    loom_runtime_memory_arena_t* arena,
    const loom_runtime_native_batch_t** batches,
    iree_host_size_t shared_root_count, iree_host_size_t root_count,
    const loom_runtime_weight_root_t* roots, iree_allocator_t host_allocator,
    loom_runtime_weights_t** out_weights);

// Resolves all roots from a checked command layout and adds fixed bindings
// to |batches| for joint admission before recording. Parameter-free programs,
// including NULL, return a NULL bank. Reflection is borrowed only during this
// call. Device and pool outlive the bank and every borrowing residency.
// A partial bank remains caller-owned through normal retirement.
iree_status_t loom_runtime_parameter_bank_allocate(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program,
    const loom_runtime_native_batch_t** batches,
    iree_allocator_t host_allocator, loom_runtime_parameter_bank_t** out_bank);

// Allocates only the selected domain of a checked program. The resulting bank
// has one domain at index zero, independent of its original binding ordinal.
// The selected ordinal is below fixed_buffer_count. Ownership and partial
// failure follow allocate above; other roots are neither allocated nor
// borrowed. Optional arena selects one independently backed range in its shared
// reservation. The arena outlives this bank; its owner completes asynchronous
// group deactivation before free, or checked whole-arena detach after a failed
// mapping and retirement of every arena consumer.
iree_status_t loom_runtime_parameter_bank_allocate_domain(
    loom_runtime_device_t* device, loom_runtime_pool_t* pool,
    const loom_cmd_program_t* program, uint32_t domain,
    loom_runtime_memory_arena_t* arena,
    const loom_runtime_native_batch_t** batches,
    iree_allocator_t host_allocator, loom_runtime_parameter_bank_t** out_bank);

// Domain count and borrowed plans in allocation order.
// A NULL bank has zero domains.
// The caller prepares each plan before admitting any execution of the bank.
iree_host_size_t loom_runtime_parameter_bank_count(
    const loom_runtime_parameter_bank_t* bank);
loom_runtime_weights_t* loom_runtime_parameter_bank_weights(
    const loom_runtime_parameter_bank_t* bank, iree_host_size_t index);

// Borrowed immutable bindings, valid from storage publication until retirement.
// Recordings retain the views and must retire before bank retirement can join.
// A NULL bank has no bindings.
iree_hal_buffer_t* const* loom_runtime_parameter_bank_buffers(
    const loom_runtime_parameter_bank_t* bank);

// Borrowed physical ownership shared by invocation/cohort working sets. Every
// borrowing residency is destroyed before freeing the bank. A NULL bank has no
// group and contributes no entry to an invocation's working set.
loom_runtime_residency_group_t* loom_runtime_parameter_bank_group(
    const loom_runtime_parameter_bank_t* bank);

// A command root bound to independently owned parameter storage. The producer
// resolves checkpoint identity before constructing this mapping. Recordings
// retain buffer views; invocation admission covers each distinct bank's group.
typedef struct loom_runtime_parameter_binding_t {
  // Borrowed, unretired owner through layout checking and recording.
  const loom_runtime_parameter_bank_t* bank;
  // Selected domain below the bank's count, not the command's binding ordinal.
  uint32_t domain;
} loom_runtime_parameter_binding_t;

// Checks mapped roots in the candidate's fixed-buffer binding order. The
// source-selected mapping may reuse domains at different command ordinals.
// Every mapping names an existing domain; count must match the candidate.
// Layout compatibility does not establish checkpoint or numerical identity.
iree_status_t loom_runtime_parameter_bindings_check_layout(
    iree_host_size_t count, const loom_runtime_parameter_binding_t* bindings,
    const loom_cmd_program_t* program, iree_allocator_t host_allocator);

// Matches a single-domain cache entry to a checked command root. The cache
// retains the original packed |byte_length| for its budget. Using that same
// length permits matching another binding before publishing a buffer.
bool loom_runtime_parameter_bank_matches_domain(
    const loom_runtime_parameter_bank_t* bank, uint64_t byte_length,
    const loom_cmd_program_t* program, uint32_t domain);

// Checks a new source program against the bank's retained placement facts.
// Domains, keys, offsets, extents, and alignment must match; row interleaving
// between independent domains is immaterial. This does not establish numerical
// or checkpoint identity, which remains with source preparation. No original
// compiler product is borrowed. NULL denotes a parameter-free bank/program.
iree_status_t loom_runtime_parameter_bank_check_layout(
    const loom_runtime_parameter_bank_t* bank,
    const loom_cmd_program_t* program);

// Begins retirement after preparation and recording consumers relinquish the
// bank. Installs the scheduling-only wake and releases owned root views without
// waiting. Accepted allocation, I/O, and execution retain their own resources.
// Repeated calls update the observer without replaying a release. NULL is
// valid.
void loom_runtime_parameter_bank_retire(loom_runtime_parameter_bank_t* bank,
                                        void (*wake)(void* user_data),
                                        void* user_data);
bool loom_runtime_parameter_bank_is_retired(
    loom_runtime_parameter_bank_t* bank);

// Cold outer-thread join after retire; shared workers use the observer/query.
// Workspace progress failures return only after every plan has retired.
iree_status_t loom_runtime_parameter_bank_await_retirement(
    loom_runtime_parameter_bank_t* bank);

// Destroys a retired bank after all borrowing residencies have been destroyed.
// Native unmapping/release failure preserves the bank and outstanding plans
// for a later cleanup attempt. NULL is accepted.
iree_status_t loom_runtime_parameter_bank_free(
    loom_runtime_parameter_bank_t* bank);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_RUNTIME_PARAMETER_BANK_H_
