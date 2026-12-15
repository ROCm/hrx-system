// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_REPLAY_RECORDER_BUFFER_H_
#define IREE_HAL_REPLAY_RECORDER_BUFFER_H_

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/replay/format.h"
#include "iree/hal/replay/recorder.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_replay_recorder_buffer_t
    iree_hal_replay_recorder_buffer_t;

void iree_hal_replay_recorder_buffer_make_object_payload(
    iree_hal_buffer_t* base_buffer,
    iree_hal_replay_buffer_object_payload_t* out_payload);

// Encodes a slot or a range within its captured object. Returns the borrowed
// owner of a fixed recording buffer, or NULL for a slot or uncaptured buffer.
iree_hal_replay_recorder_t* iree_hal_replay_recorder_buffer_ref_make_payload(
    iree_hal_buffer_ref_t buffer_ref,
    iree_hal_replay_buffer_ref_payload_t* out_payload);

iree_hal_replay_object_id_t iree_hal_replay_recorder_buffer_id_or_none(
    iree_hal_buffer_t* buffer);

// Returns the captured object id for |buffer| when it belongs to |recorder|,
// or NONE for buffers outside that recording session.
iree_hal_replay_object_id_t iree_hal_replay_recorder_find_buffer_id(
    iree_hal_replay_recorder_t* recorder, iree_hal_buffer_t* buffer);

iree_status_t iree_hal_replay_recorder_buffer_create_proxy(
    iree_hal_replay_recorder_t* recorder, iree_hal_replay_object_id_t device_id,
    iree_hal_replay_object_id_t buffer_id, iree_hal_device_t* placement_device,
    iree_hal_buffer_t* base_buffer, iree_allocator_t host_allocator,
    iree_hal_buffer_t** out_buffer);

// Allocates uninitialized proxy storage so a caller can complete all fallible
// host allocation before transferring ownership or submitting a queue
// operation.
iree_status_t iree_hal_replay_recorder_buffer_allocate_proxy(
    iree_allocator_t host_allocator,
    iree_hal_replay_recorder_buffer_t** out_buffer);

// Frees proxy storage that has not been initialized as a HAL buffer.
void iree_hal_replay_recorder_buffer_free_proxy(
    iree_allocator_t host_allocator, iree_hal_replay_recorder_buffer_t* buffer);

// Initializes previously allocated proxy storage around |base_buffer|.
// Initialization is infallible and transfers no caller-owned references.
iree_hal_buffer_t* iree_hal_replay_recorder_buffer_initialize_proxy(
    iree_hal_replay_recorder_t* recorder, iree_hal_replay_object_id_t device_id,
    iree_hal_replay_object_id_t buffer_id, iree_hal_device_t* placement_device,
    iree_hal_buffer_t* base_buffer, iree_allocator_t host_allocator,
    iree_hal_replay_recorder_buffer_t* buffer);

iree_hal_buffer_t* iree_hal_replay_recorder_buffer_base_or_self(
    iree_hal_buffer_t* buffer);

iree_status_t iree_hal_replay_recorder_buffer_unwrap_for_call(
    iree_hal_buffer_t* buffer, iree_allocator_t host_allocator,
    iree_hal_buffer_t** out_base_buffer,
    iree_hal_buffer_t** out_temporary_buffer);

// Rewrites |inout_ref| to the corresponding range on the wrapped device.
// Unlike iree_hal_replay_recorder_buffer_unwrap_for_call this never creates a
// temporary subspan, so the rewritten buffer remains valid while the original
// replay buffer is live.
iree_status_t iree_hal_replay_recorder_buffer_ref_unwrap_for_call(
    iree_hal_buffer_ref_t* inout_ref);

// Borrowed native references and their wire representations for one dispatch.
typedef struct iree_hal_replay_recorder_dispatch_refs_t {
  // Captured count source, or zero for an inline grid.
  iree_hal_replay_buffer_ref_payload_t workgroup_count_ref;
  // Native bindings valid through the wrapped dispatch call.
  iree_hal_buffer_ref_list_t bindings;
  // Serialized bindings in the same order as |bindings|.
  iree_const_byte_span_t binding_payloads;
  // True if every fixed buffer belongs to this recording.
  bool can_record;
  // Owned backing for both lists when they exceed the inline capacity.
  void* allocation;
  // Native references for short lists.
  iree_hal_buffer_ref_t inline_bindings[8];
  // Serialized references for short lists.
  iree_hal_replay_buffer_ref_payload_t inline_payloads[8];
} iree_hal_replay_recorder_dispatch_refs_t;

// Rewrites the selected grid and bindings for the wrapped device. On success
// the caller frees out_refs->allocation after forwarding and recording the
// call.
iree_status_t iree_hal_replay_recorder_prepare_dispatch_refs(
    iree_hal_replay_recorder_t* recorder, iree_hal_dispatch_flags_t flags,
    iree_hal_dispatch_config_t* inout_config,
    iree_hal_buffer_ref_list_t bindings, iree_allocator_t host_allocator,
    iree_hal_replay_recorder_dispatch_refs_t* out_refs);

void iree_hal_replay_recorder_buffer_release_temporary(
    iree_hal_buffer_t* temporary_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_REPLAY_RECORDER_BUFFER_H_
