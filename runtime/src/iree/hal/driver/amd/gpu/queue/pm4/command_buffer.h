// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_COMMAND_BUFFER_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_COMMAND_BUFFER_H_

#include "iree/hal/driver/amd/gpu/profile.h"
#include "iree/hal/driver/amd/gpu/queue/inputs.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/barrier.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/program.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Creates a recorder for the queue family's native packet format. Compact
// one-shot recordings execute in the primary submission. Other recordings
// acquire native storage from the device-owned pool at end. Both the recorder
// and its sealed program borrow the family device. UNRETAINED controls
// ownership of the caller's direct buffers and executables. A recording that
// keeps profile metadata and is created while |counters| is non-NULL also
// brackets each dispatch with that selection's sample sequences, disabled
// unless an execution samples counters. The selection is copied.
iree_status_t iree_hal_amd_gpu_pm4_command_buffer_create(
    const iree_hal_queue_family_t* family,
    iree_hal_amd_gpu_pm4_program_pool_t* pool,
    iree_hal_command_buffer_mode_t mode, iree_hal_command_category_t categories,
    iree_host_size_t binding_capacity,
    uint32_t maximum_group_segment_byte_length,
    uint32_t maximum_scratch_wave_byte_length,
    const iree_hal_amd_gpu_pm4_barrier_profile_t* profile,
    const iree_hal_amd_gpu_pm4_perf_counter_config_t* counters,
    iree_allocator_t host_allocator, iree_hal_command_buffer_t** out_buffer);

// Compact recordings can use the command and argument ranges of the primary
// submission. The bound limits both publisher work and the largest ring
// reservation independent of queue geometry.
enum { IREE_HAL_AMD_GPU_PM4_INLINE_BYTE_CAPACITY = 512 };

// Separately retained cold recording facts read directly by publication. The
// public recording owns user resources; this object contains sealed execution
// facts but no caller resource set, and may outlive the final invocation during
// cold growth.
typedef struct iree_hal_amd_gpu_pm4_command_program_t {
  // Internal owners spanning native growth independently of the recording.
  iree_atomic_ref_count_t ref_count;
  // Logical operations for profiling, including barriers folded into entry
  // or completion.
  uint32_t operation_count;
  // Allocator owning this separately retained program record.
  iree_allocator_t host_allocator;
  // Owned native instances and shared immutable fixup table.
  iree_hal_amd_gpu_program_t resident;
  // Host packet template for small one-shot recordings, otherwise NULL.
  struct iree_hal_amd_gpu_pm4_inline_program_t* inline_program;
  // Extent of the inline packet body or the first resident native block.
  iree_hal_amd_gpu_pm4_program_block_t entry;
  // Dense uint64_t inputs resolved once per invocation.
  uint32_t value_count;
  // Queue argument bytes for private inline data or resident builtin launches.
  uint16_t argument_length;
  // Required alignment of the argument range within its queue allocation.
  uint16_t argument_alignment;
  // Bounded confirmed-write extent, or zero for the shader fixup path.
  uint16_t fixup_word_count;
  // All address repairs remain valid after the instance's first use.
  bool invariant_fixups;
  // The GPU writes invocation data. Inline invocations return that storage
  // to the host, while resident instances keep it on the device timeline.
  bool writes_private_data;
  // Number of public dispatch IDs consumed by one complete execution.
  uint32_t dispatch_count;
  // Maximum admitted private bytes per hardware wave across all dispatches.
  uint32_t scratch_wave_byte_length;
  // Release-directed GCR fields in ACQUIRE_MEM layout for the completion.
  uint32_t release_cache_control;
  // Union of dispatch queue requirements, admitted once at execution.
  iree_hal_queue_feature_flags_t required_features;
  // Optional host-only dispatch attribution, independently retainable by a
  // sink.
  iree_hal_amd_gpu_profile_commands_t* profile;
  // Layout identity of the counter selection whose sample sequences bracket
  // each dispatch, or zero when the recording carries none.
  uint64_t counter_signature;
  // DWORDs of one sample sequence; an unsampled execution replaces each with
  // a NOP of this extent.
  uint32_t counter_sample_word_count;
  // Bytes one dispatch occupies in an execution's sample storage: its
  // timestamp pair followed by two raw counter samples when it carries them.
  uint32_t sample_stride;
} iree_hal_amd_gpu_pm4_command_program_t;

// Retains/releases sealed native program state independently of the recording
// and its user resources. The recording owns one reference; cold native growth
// may hold another after every invocation has retired.
void iree_hal_amd_gpu_pm4_command_program_retain(
    iree_hal_amd_gpu_pm4_command_program_t* program);
void iree_hal_amd_gpu_pm4_command_program_release(
    iree_hal_amd_gpu_pm4_command_program_t* program);

iree_host_size_t iree_hal_amd_gpu_pm4_command_buffer_operation_count(
    iree_hal_command_buffer_t* command_buffer);

typedef struct iree_hal_amd_gpu_pm4_command_invocation_t {
  // Retained recording dominating its native program and direct resources.
  iree_hal_command_buffer_t* command_buffer;
  // Borrowed sealed facts retained by command_buffer.
  iree_hal_amd_gpu_pm4_command_program_t* program;
  // Captured table in submission-owned storage.
  iree_hal_amd_gpu_command_binding_t* bindings;
  // Reserved or published native placement, returned on rejection/retirement.
  iree_hal_amd_gpu_program_instance_t* instance;
  // Native acceptance transferred the reservation to a causal lease.
  bool published;
  // Binding buffers are borrowed; the table itself is always copied.
  bool borrow_bindings;
} iree_hal_amd_gpu_pm4_command_invocation_t;

// Captures an already validated public table. storage covers binding_count
// entries. Failure leaves a deinitializable prefix; success retains used
// buffers unless borrowed, plus the command buffer independently of caller
// ownership.
iree_status_t iree_hal_amd_gpu_pm4_command_invocation_initialize(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t bindings, void* storage,
    iree_hal_queue_execute_flags_t flags,
    iree_hal_amd_gpu_pm4_command_invocation_t* out_invocation);

// Releases the binding capture and native instance. Published uses require
// proven native retirement; cancellation preserves earlier causal state.
void iree_hal_amd_gpu_pm4_command_invocation_deinitialize(
    iree_hal_amd_gpu_pm4_command_invocation_t* invocation);

// Prepares a bounded one-shot recording after its dependencies are admitted.
// |words| provides INLINE_BYTE_CAPACITY bytes of host scratch for the complete
// image. On success its first entry.word_count words form the primary packet
// body, and |arguments| contains the relocated private data.
iree_status_t iree_hal_amd_gpu_pm4_command_invocation_inline(
    const iree_hal_amd_gpu_pm4_command_invocation_t* invocation,
    uint32_t queue_ordinal, uint64_t cooperative_address, uint64_t dispatch_id,
    uint64_t profile_address, uint64_t argument_address, void* arguments,
    uint32_t* words);

// Resolves the dense input vector after dependencies commit backing addresses.
// The shader path writes its separate values mapping. A bounded packet plan
// keeps values on the CPU and fills out_fixup_words; its values mapping is
// NULL. Program emission independently fills actual builtin ABI arguments.
// cooperative_address comes from the current queue, including after trim.
// sample_counters enables the recording's counter sample sequences for this
// execution; it requires a profile address and a recording that carries them.
iree_status_t iree_hal_amd_gpu_pm4_command_invocation_write(
    const iree_hal_amd_gpu_pm4_command_invocation_t* invocation,
    uint32_t queue_ordinal, uint64_t cooperative_address, uint64_t dispatch_id,
    uint64_t continuation, uint64_t profile_address, bool sample_counters,
    uint64_t* values, uint32_t* out_fixup_words);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_COMMAND_BUFFER_H_
