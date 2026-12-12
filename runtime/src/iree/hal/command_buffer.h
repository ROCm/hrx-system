// Copyright 2020 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_COMMAND_BUFFER_H_
#define IREE_HAL_COMMAND_BUFFER_H_

#include <stdbool.h>
#include <stdint.h>

#include "iree/base/api.h"
#include "iree/hal/atomic.h"
#include "iree/hal/buffer.h"
#include "iree/hal/executable.h"
#include "iree/hal/memory_scope.h"
#include "iree/hal/queue.h"
#include "iree/hal/resource.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

typedef struct iree_hal_device_t iree_hal_device_t;

//===----------------------------------------------------------------------===//
// Types and Enums
//===----------------------------------------------------------------------===//

// A bitfield specifying the mode of operation for a command buffer.
enum iree_hal_command_buffer_mode_bits_t {
  IREE_HAL_COMMAND_BUFFER_MODE_DEFAULT = 0u,

  // Command buffer will be submitted once and never used again.
  // This may enable in-place patching of command buffers that reduce overhead
  // when it's known that command buffers will not be reused.
  // If this bit is not set the command buffer may be submitted multiple times.
  IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT = 1u << 0,

  // Disables additional command buffer validation (if present).
  // By default all command buffers will be validated if
  // `IREE_HAL_COMMAND_BUFFER_VALIDATION_ENABLE=1` - if shimming command buffers
  // or performing replay this validation can be disabled per-command buffer.
  IREE_HAL_COMMAND_BUFFER_MODE_UNVALIDATED = 1u << 5,

  // Disables resource lifetime management.
  // ***DANGER***: all resources used in the command buffer will not be retained
  // and **MUST** remain valid for the lifetime of the command buffer. This is
  // not safe in IREE as all code assumes proper retain semantics. If layering
  // on top of the HAL with a different programming model that makes assumptions
  // about lifetime this flag disables the internal resource tracking to reduce
  // overhead.
  IREE_HAL_COMMAND_BUFFER_MODE_UNRETAINED = 1u << 6,

  // Retains producer metadata required for command-buffer profiling.
  // This makes profiling possible for the command buffer but does not enable
  // profiling by itself. Implementations may spend additional recording-time
  // CPU and memory to retain command operation metadata and compact sidecars
  // used by profiling sessions. This is intended for rich host profiling that
  // needs source/correlation records, not minimal production timestamp capture.
  IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA = 1u << 7,

  // Retains compact dispatch metadata required for command-buffer timestamping.
  // This makes dispatch timestamp capture possible for the command buffer but
  // does not enable timestamp capture by itself. Implementations may spend
  // additional recording-time CPU and memory to retain compact per-dispatch
  // packet/correlation sidecars without requiring full profile metadata.
  IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA = 1u << 8,
};
typedef uint32_t iree_hal_command_buffer_mode_t;

// A bitfield specifying the categories of commands in a command buffer.
enum iree_hal_command_category_bits_t {
  // Command is considered a transfer operation (memcpy, etc).
  IREE_HAL_COMMAND_CATEGORY_TRANSFER = 1u << 0,
  // Command is considered a dispatch operation (dispatch/execute).
  IREE_HAL_COMMAND_CATEGORY_DISPATCH = 1u << 1,
  // Command is considered an atomic memory operation.
  IREE_HAL_COMMAND_CATEGORY_ATOMIC = 1u << 2,
  // Commands may be of any type.
  // Using this value may prevent optimizations and if possible callers should
  // always specify the strictest set possible (for example, only transfer
  // commands to ensure they get placed on a DMA queue).
  IREE_HAL_COMMAND_CATEGORY_ANY = IREE_HAL_COMMAND_CATEGORY_TRANSFER |
                                  IREE_HAL_COMMAND_CATEGORY_DISPATCH |
                                  IREE_HAL_COMMAND_CATEGORY_ATOMIC,
};
typedef uint32_t iree_hal_command_category_t;

// Specifies a direct or indirect buffer binding.
// The range specified by [offset, length) of either the specified buffer or
// a buffer slot in the binding table will be used at the time the command is
// executed.
//
// The IREE HAL buffer type may internally be offset; such offset is applied
// here as if it were the base address of the buffer. Note that the offset will
// be applied at the time the binding is recording into the command buffer.
//
// Roughly maps to VkDescriptorSetBinding.
typedef struct iree_hal_buffer_ref_t {
  // Currently unused and should be 0.
  uint32_t reserved : 8;
  // Binding table slot the buffer will be sourced from if buffer is NULL.
  // Only valid on command buffers that support indirect execution.
  uint32_t buffer_slot : 24;
  // Buffer bound to the binding number.
  // If NULL then the buffer_slot will be used to resolve the buffer at command
  // buffer execution time from the binding table.
  iree_hal_buffer_t* buffer;
  // Offset, in bytes, into the buffer that the binding starts at.
  // When indirectly referencing a binding table buffer this will be added to
  // the base offset of the bound buffer.
  iree_device_size_t offset;
  // Length, in bytes, of the buffer after the offset that is accessed.
  // This can be IREE_HAL_WHOLE_BUFFER, however note that if the entire buffer
  // contents are larger than supported by the device (~128MiB, usually) this
  // will fail.
  iree_device_size_t length;
} iree_hal_buffer_ref_t;

static inline iree_hal_buffer_ref_t iree_hal_make_buffer_ref(
    iree_hal_buffer_t* buffer, iree_device_size_t offset,
    iree_device_size_t length) {
  iree_hal_buffer_ref_t buffer_ref = {0};
  buffer_ref.reserved = 0;
  buffer_ref.buffer_slot = 0;
  buffer_ref.buffer = buffer;
  buffer_ref.offset = offset;
  buffer_ref.length = length;
  return buffer_ref;
}

static inline iree_hal_buffer_ref_t iree_hal_make_indirect_buffer_ref(
    uint32_t buffer_slot, iree_device_size_t offset,
    iree_device_size_t length) {
  iree_hal_buffer_ref_t buffer_ref = {0};
  buffer_ref.reserved = 0;
  buffer_ref.buffer_slot = buffer_slot;
  buffer_ref.buffer = NULL;
  buffer_ref.offset = offset;
  buffer_ref.length = length;
  return buffer_ref;
}

// A list of buffer references.
typedef struct iree_hal_buffer_ref_list_t {
  iree_host_size_t count;
  const iree_hal_buffer_ref_t* values;
} iree_hal_buffer_ref_list_t;

// Returns an empty buffer ref list.
static inline iree_hal_buffer_ref_list_t iree_hal_buffer_ref_list_empty(void) {
  iree_hal_buffer_ref_list_t list = {0};
  return list;
}

// Bitfield specifying which execution stage a barrier should start/end at.
//
// Maps to VkPipelineStageFlagBits.
enum iree_hal_execution_stage_bits_t {
  // Top of the pipeline when commands are initially issued by the device.
  IREE_HAL_EXECUTION_STAGE_COMMAND_ISSUE = 1u << 0,
  // Stage of the pipeline when dispatch parameter data is consumed.
  IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS = 1u << 1,
  // Stage where dispatch commands execute.
  IREE_HAL_EXECUTION_STAGE_DISPATCH = 1u << 2,
  // Stage where transfer (copy/clear/fill/etc) commands execute.
  IREE_HAL_EXECUTION_STAGE_TRANSFER = 1u << 3,
  // Final stage in the pipeline when commands are retired on the device.
  IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE = 1u << 4,
  // Pseudo-stage for read/writes by the host. Not executed on device.
  IREE_HAL_EXECUTION_STAGE_HOST = 1u << 5,
  // Stage where atomic memory operations execute.
  IREE_HAL_EXECUTION_STAGE_ATOMIC = 1u << 6,
};
typedef uint32_t iree_hal_execution_stage_t;

// Bitfield specifying global cache-coherence semantics for an execution
// dependency. Buffer-specific dependencies do not narrow these explicit flags.
enum iree_hal_barrier_flag_bits_t {
  IREE_HAL_BARRIER_FLAG_NONE = 0,

  // Makes memory writes published by agents in the system coherence domain
  // visible to accesses in the target scope. Implementations whose ordinary
  // memory model is already system coherent may ignore this flag.
  IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE = 1ull << 0,

  // Makes memory writes in the source scope available to agents in the system
  // coherence domain. Implementations whose ordinary memory model is already
  // system coherent may ignore this flag.
  IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE = 1ull << 1,
};
typedef uint64_t iree_hal_barrier_flags_t;

// Bitfield specifying which scopes will access memory and how.
//
// Maps to VkAccessFlagBits.
enum iree_hal_access_scope_bits_t {
  // Read access to indirect command data as part of an indirect dispatch.
  IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ = 1u << 0,
  // Constant uniform buffer reads by the device.
  IREE_HAL_ACCESS_SCOPE_CONSTANT_READ = 1u << 1,
  // Storage buffer reads by dispatch commands.
  IREE_HAL_ACCESS_SCOPE_DISPATCH_READ = 1u << 2,
  // Storage buffer writes by dispatch commands.
  IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE = 1u << 3,
  // Source of a transfer operation.
  IREE_HAL_ACCESS_SCOPE_TRANSFER_READ = 1u << 4,
  // Target of a transfer operation.
  IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE = 1u << 5,
  // Read operation by the host through mapped memory.
  IREE_HAL_ACCESS_SCOPE_HOST_READ = 1u << 6,
  // Write operation by the host through mapped memory.
  IREE_HAL_ACCESS_SCOPE_HOST_WRITE = 1u << 7,
  // External/non-specific read.
  IREE_HAL_ACCESS_SCOPE_MEMORY_READ = 1u << 8,
  // External/non-specific write.
  IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE = 1u << 9,
  // Read performed by an atomic memory operation.
  IREE_HAL_ACCESS_SCOPE_ATOMIC_READ = 1u << 10,
  // Write performed by an atomic memory operation.
  IREE_HAL_ACCESS_SCOPE_ATOMIC_WRITE = 1u << 11,
};
typedef uint32_t iree_hal_access_scope_t;

// Defines a global memory barrier.
// These are cheaper to encode than buffer-specific barriers but may cause
// stalls and bubbles in device pipelines if applied too broadly. Prefer them
// over equivalently large sets of buffer-specific barriers (such as when
// completely changing execution contexts).
//
// Maps to VkMemoryBarrier.
typedef struct iree_hal_memory_barrier_t {
  // All access scopes prior-to the barrier (inclusive).
  iree_hal_access_scope_t source_scope;
  // All access scopes following the barrier (inclusive).
  iree_hal_access_scope_t target_scope;
} iree_hal_memory_barrier_t;

// Defines a memory barrier that applies to a range of a specific buffer.
// Use of these (vs. global memory barriers) provides fine-grained execution
// ordering to device command processors and allows for more aggressive
// reordering.
//
// Maps to VkBufferMemoryBarrier.
typedef struct iree_hal_buffer_barrier_t {
  // All access scopes prior-to the barrier (inclusive).
  iree_hal_access_scope_t source_scope;
  // All access scopes following the barrier (inclusive).
  iree_hal_access_scope_t target_scope;
  // Direct or indirect logical buffer range the barrier applies to.
  iree_hal_buffer_ref_t buffer_ref;
  // Prepared range actions supported by the recording queue family, or NULL
  // when this is only an ordinary local access dependency. CPU families may
  // execute host cache recipes. Recording copies all actions.
  const iree_hal_memory_transition_recipe_t* recipe;
} iree_hal_buffer_barrier_t;

// One local execution and memory dependency. Visibility effects come from a
// prepared memory transition query and may be combined across buffers at this
// boundary. Execution ordering remains explicit even when effects are empty.
typedef struct iree_hal_barrier_t {
  // Earlier local stages; zero contributes no source execution dependency.
  iree_hal_execution_stage_t source_stage_mask;
  // Later local stages; zero contributes no target execution dependency.
  iree_hal_execution_stage_t target_stage_mask;
  // Explicit global minimum semantics independent of prepared queries.
  iree_hal_barrier_flags_t flags;
  // Combined visibility actions for this local queue executor.
  iree_hal_memory_effects_t effects;
  // Number of global access dependencies.
  iree_host_size_t memory_barrier_count;
  // Borrowed global access dependencies consumed during recording.
  const iree_hal_memory_barrier_t* memory_barriers;
  // Number of buffer access dependencies.
  iree_host_size_t buffer_barrier_count;
  // Borrowed buffer access dependencies consumed during recording.
  const iree_hal_buffer_barrier_t* buffer_barriers;
} iree_hal_barrier_t;

// Validates the descriptor and recipe executors admitted by |queue_family|.
// Host cache recipes require HOST_MEMORY_BARRIERS family support. This does not
// validate buffer binding slots or native resource compatibility.
IREE_API_EXPORT iree_status_t
iree_hal_barrier_validate(const iree_hal_barrier_t* barrier,
                          const iree_hal_queue_family_t* queue_family);

// Resolves minimum native cache semantics from HOST stages and global effects.
// Executors lower ranged recipes independently. These flags may require
// whole-cache actions but do not widen the descriptor's logical dependencies.
// This is a value transform; it queries no buffers, contracts, or native
// driver.
static inline iree_hal_barrier_flags_t iree_hal_barrier_resolve_cache_flags(
    const iree_hal_barrier_t* barrier) {
  iree_hal_barrier_flags_t flags = barrier->flags;
  if (iree_any_bit_set(barrier->target_stage_mask,
                       IREE_HAL_EXECUTION_STAGE_HOST) ||
      iree_any_bit_set(barrier->effects.bits,
                       IREE_HAL_MEMORY_EFFECT_GLOBAL_RELEASE_TO_SYSTEM)) {
    flags |= IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE;
  }
  if (iree_any_bit_set(barrier->source_stage_mask,
                       IREE_HAL_EXECUTION_STAGE_HOST) ||
      iree_any_bit_set(barrier->effects.bits,
                       IREE_HAL_MEMORY_EFFECT_GLOBAL_ACQUIRE_FROM_SYSTEM)) {
    flags |= IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE;
  }
  return flags;
}

// Resolves globally requested visibility into explicit flags. HOST stages
// preserve authored access/range dependencies; without those dependencies they
// request conservative global visibility. Native cache lowering is separate.
static inline iree_hal_barrier_flags_t iree_hal_barrier_resolve_flags(
    const iree_hal_barrier_t* barrier) {
  if (!barrier->memory_barrier_count && !barrier->buffer_barrier_count) {
    return iree_hal_barrier_resolve_cache_flags(barrier);
  }
  iree_hal_barrier_flags_t flags = barrier->flags;
  if (iree_any_bit_set(barrier->effects.bits,
                       IREE_HAL_MEMORY_EFFECT_GLOBAL_RELEASE_TO_SYSTEM)) {
    flags |= IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE;
  }
  if (iree_any_bit_set(barrier->effects.bits,
                       IREE_HAL_MEMORY_EFFECT_GLOBAL_ACQUIRE_FROM_SYSTEM)) {
    flags |= IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE;
  }
  return flags;
}

// Bitfield indicating advice for implementations managing a buffer.
typedef uint64_t iree_hal_memory_advise_flags_t;
enum iree_hal_memory_advise_flag_bits_t {
  IREE_HAL_MEMORY_ADVISE_FLAG_NONE = 0,
  // TODO(benvanik): cache control operations (invalidate/flush). arg0/arg1
  // could identify source/target queue families.
  // TODO(benvanik): prefetch and access type hints.
  // TODO(benvanik): ASAN hints (protect/unprotect).
};

// Configuration defining how a dispatch is performed.
typedef struct iree_hal_dispatch_config_t {
  // Optional workgroup size for targets that have workgroup sizes specified by
  // their functions. If all zeros the default workgroup size of the function is
  // used and otherwise must be at least 1x1x1.
  uint32_t workgroup_size[3];
  // Static workgroup count, used when one of the _INDIRECT_PARAMETERS flags is
  // not specified and otherwise ignored.
  uint32_t workgroup_count[3];
  // Device-authored workgroup geometry fetched from a buffer when the
  // appropriate flag is specified:
  // - IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_PARAMETERS:
  //   Device will fetch the workgroup count immediately before issuing the
  //   dispatch. An execution barrier must have been inserted between any
  //   operation producing the parameters and the dispatch to ensure the proper
  //   values are observed.
  // - IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_PARAMETERS:
  //   Device _may_ fetch the workgroup count at any point after the command
  //   buffer submission is issued (all wait conditions satisfied) as the
  //   flag indicates the parameters will not change during the execution of
  //   the command buffer.
  // The workgroup count buffer must have been allocated with
  // IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS and be of
  // IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE. Without
  // IREE_HAL_DISPATCH_FLAG_COOPERATIVE the reference contains an
  // iree_hal_dispatch_indirect_parameters_t. Cooperative dispatches use an
  // iree_hal_dispatch_cooperative_indirect_parameters_t. Required range and
  // alignment are returned by
  // iree_hal_dispatch_indirect_parameters_required_byte_length() and
  // iree_hal_dispatch_indirect_parameters_required_alignment().
  iree_hal_buffer_ref_t workgroup_count_ref;
  // Size, in bytes, of any dynamically-sized workgroup local memory required.
  // This is added on top of the static workgroup local memory declared by the
  // function metadata.
  uint32_t dynamic_workgroup_local_memory;
  // Exact work-item count when IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT is
  // specified. Each dimension may populate only part of its final workgroup
  // and must be greater than zero. Otherwise these fields must be zero.
  uint32_t workitem_count[3];
} iree_hal_dispatch_config_t;

// Creates a default dispatch config with the given static workgroup count.
static inline iree_hal_dispatch_config_t iree_hal_make_static_dispatch_config(
    uint32_t workgroup_count_x, uint32_t workgroup_count_y,
    uint32_t workgroup_count_z) {
  iree_hal_dispatch_config_t config = {};
  config.workgroup_count[0] = workgroup_count_x;
  config.workgroup_count[1] = workgroup_count_y;
  config.workgroup_count[2] = workgroup_count_z;
  return config;
}

// Returns true when the host-visible grid guarantees no shader invocations.
// Indirect parameters and exact work-item counts do not use workgroup_count.
static inline bool iree_hal_dispatch_is_statically_empty(
    iree_hal_dispatch_config_t config, iree_hal_dispatch_flags_t flags) {
  return !iree_hal_dispatch_uses_indirect_parameters(flags) &&
         !iree_any_bit_set(flags,
                           IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT) &&
         (config.workgroup_count[0] == 0 || config.workgroup_count[1] == 0 ||
          config.workgroup_count[2] == 0);
}

// An RGBA color.
typedef struct iree_hal_label_color_t {
  union {
    struct {
      uint8_t r;
      uint8_t g;
      uint8_t b;
      uint8_t a;
    };
    uint32_t value;
  };
} iree_hal_label_color_t;

// A source location attached to debug labels.
typedef struct iree_hal_label_location_t {
  iree_string_view_t file;
  int line;
} iree_hal_label_location_t;

// An unspecified color; debugging tools are to choose their own.
static inline iree_hal_label_color_t iree_hal_label_color_unspecified() {
  iree_hal_label_color_t color = {{{0, 0, 0, 0}}};
  return color;
}

// Formats a command buffer mode bitfield as a string.
// See iree_bitfield_format for usage.
IREE_API_EXPORT iree_string_view_t
iree_hal_command_buffer_mode_format(iree_hal_command_buffer_mode_t value,
                                    iree_bitfield_string_temp_t* out_temp);

// Formats a command category bitfield as a string.
// See iree_bitfield_format for usage.
IREE_API_EXPORT iree_string_view_t iree_hal_command_category_format(
    iree_hal_command_category_t value, iree_bitfield_string_temp_t* out_temp);

// Maximum size of any update in iree_hal_command_buffer_update_buffer_linear.
// 64KB is the limit on Vulkan and we uniformly use that today across all
// targets as to not need too much command buffer memory.
#define IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE \
  ((iree_device_size_t)(64 * 1024))

// Returns an unretained buffer specified in |buffer_ref| or from
// |binding_table| with the slot specified if indirect. If the caller needs to
// preserve the buffer for longer than the (known) lifetime of the binding table
// then it must be retained or added to a resource set.
static inline iree_status_t iree_hal_buffer_binding_table_resolve_ref(
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_buffer_ref_t buffer_ref, iree_hal_buffer_ref_t* out_resolved_ref) {
  if (buffer_ref.buffer) {
    // Direct buffer reference.
    *out_resolved_ref = buffer_ref;
    return iree_ok_status();
  } else if (binding_table.count == 0) {
    // NULL buffer reference.
    memset(out_resolved_ref, 0, sizeof(*out_resolved_ref));
    return iree_ok_status();
  } else if (IREE_UNLIKELY(buffer_ref.buffer_slot >= binding_table.count)) {
    // Out of bounds slot (validation should have caught). May be worth removing
    // this case as this is a hot path.
    // NOTE: this asserts that all incoming buffers must not be NULL. That may
    // not be true.
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "buffer binding %u out of range of binding table "
                            "with capacity %" PRIhsz,
                            buffer_ref.buffer_slot, binding_table.count);
  } else {
    // Indirect buffer reference - need to combine the final range based on
    // the binding table range and the range of the reference.
    const iree_hal_buffer_binding_t* binding =
        &binding_table.bindings[buffer_ref.buffer_slot];
    out_resolved_ref->reserved = buffer_ref.reserved;
    out_resolved_ref->buffer_slot = 0;
    out_resolved_ref->buffer = binding->buffer;
    const iree_device_size_t max_length =
        binding->length != IREE_HAL_WHOLE_BUFFER
            ? binding->length
            : iree_hal_buffer_byte_length(binding->buffer) - binding->offset;
    return iree_hal_buffer_calculate_range(
        binding->offset, max_length, buffer_ref.offset, buffer_ref.length,
        &out_resolved_ref->offset, &out_resolved_ref->length);
  }
}

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_t
//===----------------------------------------------------------------------===//

// Asynchronous reusable command recording interface.
// Commands are captured by the implementation for later submission to queues
// in one queue family, amortizing recording and synchronization setup across
// repeated executions. A HAL command buffer does not imply a native hardware
// command buffer: implementations may lower the captured commands to native
// command buffers, packet streams, queue operations, or another family-specific
// representation.
//
// Every queue family supports command buffers for the command categories it
// advertises. Families may use entirely different command buffer
// implementations; the abstraction guarantees reusable capture, not a common
// native representation.
//
// Resources referenced must remain valid and not be modified or read while
// there are commands in-flight. The usual flow is to populate input buffers,
// dispatch using those buffers, wait on a semaphore until the buffers are
// guaranteed to no longer be in use, and then reuse the buffers. Lifetimes are
// managed by the command buffer and all used resources will be retained for as
// long as the command buffer is live.
//
// Buffers referenced by a command buffer may be either direct (a concrete
// iree_hal_buffer_t reference) or indirect (a binding table slot ordinal).
// Direct buffer references are embedded in the command buffer and cannot be
// changed and the referenced resources will be kept live for as long as the
// command buffer is live. Indirect references are placeholders indicating that
// at the time the command buffer is submitted to a device queue a buffer will
// be provided allowing for the same command buffer to be reused with different
// buffers. Indirect command buffers are not concurrently schedulable unless
// specified as many implementations need per submission shadow resources.
// Validation of direct buffer references happens as the commands are recorded
// and further validation is not required. Indirect buffer references are
// validated upon submission with a populated binding table.
//
// Errors that can be recognized when operations are enqueued will be returned
// immediately, such as invalid argument errors. Errors that can only be
// determined at execution time are reported by failing the submission's signal
// semaphores. Semaphores remain permanently failed, and submissions waiting on
// a failed semaphore also fail.
//
// Command buffers are thread-compatible. Use multiple command buffers if trying
// to record commands from multiple threads. Command buffers must not be mutated
// between when they are submitted for execution on a queue and when the
// semaphore fires indicating the completion of their execution.
typedef struct iree_hal_command_buffer_t iree_hal_command_buffer_t;

// Creates a command buffer ready to begin recording for |queue_family|.
//
// |binding_capacity| specifies the maximum number of indirect binding slots
// available for commands referencing the binding table. Must only be non-zero
// for command buffer modes supporting indirect bindings.
//
// |queue_family| identifies the one queue family the command buffer may be
// submitted to. The family owner must outlive the command buffer.
// On success, |out_command_buffer| receives one owning reference. It is
// unchanged on failure.
IREE_API_EXPORT iree_status_t
iree_hal_command_buffer_create(const iree_hal_queue_family_t* queue_family,
                               iree_hal_command_buffer_mode_t mode,
                               iree_hal_command_category_t command_categories,
                               iree_host_size_t binding_capacity,
                               iree_hal_command_buffer_t** out_command_buffer);

// Retains the given |command_buffer| for the caller.
IREE_API_EXPORT void iree_hal_command_buffer_retain(
    iree_hal_command_buffer_t* command_buffer);

// Releases the given |command_buffer| from the caller.
IREE_API_EXPORT void iree_hal_command_buffer_release(
    iree_hal_command_buffer_t* command_buffer);

// Returns a bitmask indicating the behavior of the command buffer.
IREE_API_EXPORT iree_hal_command_buffer_mode_t
iree_hal_command_buffer_mode(const iree_hal_command_buffer_t* command_buffer);

// Returns a bitmask indicating which command categories this command buffer
// can record.
IREE_API_EXPORT iree_hal_command_category_t
iree_hal_command_buffer_allowed_categories(
    const iree_hal_command_buffer_t* command_buffer);

// Returns the queue family the command buffer was created for.
// The returned pointer is borrowed from the parent device.
IREE_API_EXPORT const iree_hal_queue_family_t*
iree_hal_command_buffer_queue_family(
    const iree_hal_command_buffer_t* command_buffer);

// Returns the process-local nonzero profiling identifier for |command_buffer|.
IREE_API_EXPORT uint64_t iree_hal_command_buffer_profile_id(
    const iree_hal_command_buffer_t* command_buffer);

// Begins recording into the command buffer.
// The command buffer must not have been recorded already; this is only valid to
// call once after creation and must be paired with iree_hal_command_buffer_end.
IREE_API_EXPORT iree_status_t
iree_hal_command_buffer_begin(iree_hal_command_buffer_t* command_buffer);

// Ends recording into the command buffer.
// This must be called prior to submitting the command buffer for execution.
IREE_API_EXPORT iree_status_t
iree_hal_command_buffer_end(iree_hal_command_buffer_t* command_buffer);

// Pushes a new debug group with the given |label|.
// All commands between this and a mandatory matching call to
// iree_hal_command_buffer_end_debug_group will be grouped together with the
// given label. If a source location is available it can be provided via
// |location| to allow mapping back into the source program that issued the
// commands.
//
// An optional RGBA color to show in the debug UI may be provided via
// |label_color|; otherwise iree_hal_label_color_unspecified can be used to let
// the debug tool choose.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_begin_debug_group(
    iree_hal_command_buffer_t* command_buffer, iree_string_view_t label,
    iree_hal_label_color_t label_color,
    const iree_hal_label_location_t* location);

// Pops a debug group from the stack.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_end_debug_group(
    iree_hal_command_buffer_t* command_buffer);

// Defines execution and memory dependencies between commands recorded before
// and after the barrier. Memory and buffer barriers specify the access scopes
// and resources participating in those dependencies.
//
// |barrier->flags| specifies minimum cache-coherence semantics. Implementations
// may provide stronger visibility when that is inherent in their memory model.
// IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE imports writes from the
// system coherence domain before target-scope accesses, while
// IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE publishes source-scope
// writes to that domain. HOST source and target stages imply the corresponding
// acquire-system and release-system semantics for the declared access/range
// dependencies. Without such dependencies, HOST requests global visibility.
// Explicit flags and prepared global effects apply globally even when buffer
// dependencies are also present. Native cache operations may have broader
// physical scope without widening logical dependencies on unrelated buffers.
//
// Prepared global queue effects are resolved while recording and compose with
// the explicit minimum flags. Prepared ranged queue effects are correlated
// with buffer barriers and copied by the accepting recorder. No table or scope
// is retained or queried during submission. Unqualified effects fail with
// IREE_STATUS_UNAVAILABLE; host and program actions require their qualified
// executor and fail here with IREE_STATUS_UNIMPLEMENTED. An empty effect adds
// no cache work beyond that required by stages, flags, and access dependencies.
IREE_API_EXPORT iree_status_t
iree_hal_command_buffer_barrier(iree_hal_command_buffer_t* command_buffer,
                                const iree_hal_barrier_t* barrier);

// Writes one raw 64-bit timestamp to |target_ref| during execution.
//
// |source_stage_mask| names earlier stages that must complete before capture.
// |target_stage_mask| names later stages that cannot begin until capture.
// A zero mask adds no dependency on that side; stages outside the masks may
// overlap. HOST is not an execution stage for this operation. Execution-only
// barriers order captures without requiring delivery to the destination.
//
// Result delivery may be deferred and batched until a memory dependency on the
// destination or normal completion. A subsequent consumer requires an ordinary
// TRANSFER_WRITE memory dependency covering the target range. Execution
// ordering alone does not make the result available or replace payload
// visibility.
//
// The timestamp has the same clock domain, frequency, and valid-bit width as
// iree_hal_queue_timestamp on this family. Differences are modulo that width;
// timestamps from different families need not be comparable. Successful
// completion and the required visibility transition make the sample available.
// Zero is a valid tick. Results of failed execution are unspecified.
//
// This is a TRANSFER-stage, TRANSFER_WRITE access. The target requires WRITE
// access and TRANSFER_TARGET usage. The reference length must be exactly eight
// bytes, and its offset and resolved binding base must be eight-byte aligned.
// Binding-table targets resolve independently for each invocation. The caller
// owns the target range through execution and its subsequent consumption.
//
// Requires COMMAND_TIMESTAMPS in the queue family specification, and
// INDIRECT_COMMAND_TIMESTAMPS for a binding-table reference. No profiling
// session or metadata retention is required. |flags| must be NONE.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_timestamp(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_timestamp_flags_t flags);

// Waits until the atomic value at |target_ref| satisfies |params.condition|.
//
// |source_stage_mask| names earlier stages that must complete before the wait
// begins. |target_stage_mask| names later stages that cannot begin until the
// wait completes. Stages outside those masks may overlap the wait.
//
// Implementations may actively poll and occupy queue or execution resources
// until the predicate is satisfied. If the producer is ordered behind the wait
// or requires resources exhausted by waits, execution may deadlock. Issued
// waits are not guaranteed to be cancellable and may prevent device teardown
// from completing. Callers are responsible for constructing a producer
// placement and dependency graph that can make progress.
//
// |target_ref.length| must equal the selected atomic width in bytes and the
// resolved address must be naturally aligned. The buffer requires
// IREE_HAL_BUFFER_USAGE_STORAGE_READ and IREE_HAL_MEMORY_ACCESS_READ.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_atomic_wait(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_wait_params_t params);

// Atomically stores |params.value| to |target_ref|.
//
// |source_stage_mask| names earlier stages that must complete before the store
// begins. |target_stage_mask| names later stages that cannot begin until the
// store completes. Stages outside those masks may overlap the store.
//
// |target_ref.length| must equal the selected atomic width in bytes and the
// resolved address must be naturally aligned. The buffer requires
// IREE_HAL_BUFFER_USAGE_STORAGE_WRITE and IREE_HAL_MEMORY_ACCESS_WRITE.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_atomic_store(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_store_params_t params);

// Atomically applies |params.operation| to |target_ref| and discards the prior
// value.
//
// |source_stage_mask| names earlier stages that must complete before the RMW
// begins. |target_stage_mask| names later stages that cannot begin until the
// RMW completes. Stages outside those masks may overlap the RMW.
//
// |target_ref.length| must equal the selected atomic width in bytes and the
// resolved address must be naturally aligned. The buffer requires
// IREE_HAL_BUFFER_USAGE_STORAGE and both IREE_HAL_MEMORY_ACCESS_READ and
// IREE_HAL_MEMORY_ACCESS_WRITE.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_atomic_rmw(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_execution_stage_t source_stage_mask,
    iree_hal_execution_stage_t target_stage_mask,
    iree_hal_buffer_ref_t target_ref, iree_hal_atomic_rmw_params_t params);

// Advises the device about the usage of the given buffer.
// The device may use this information to perform cache management or ignore it
// entirely.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_advise_buffer(
    iree_hal_command_buffer_t* command_buffer, iree_hal_buffer_ref_t buffer_ref,
    iree_hal_memory_advise_flags_t flags, uint64_t arg0, uint64_t arg1);

// Fills the useful bytes of |region|; padding is unchanged. The shape and
// pattern are captured before return. The origin, row length, and used strides
// must be aligned to the 1/2/4-byte pattern. A one-row, one-slice WHOLE_BUFFER
// row length uses the remaining target binding at execution.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_fill_buffer(
    iree_hal_command_buffer_t* command_buffer, iree_hal_buffer_ref_t target_ref,
    const void* pattern, iree_host_size_t pattern_length,
    const iree_hal_fill_region_t* region, iree_hal_fill_flags_t flags);

// Captures the useful source bytes of |region| before returning, then writes
// them to the target geometry at execution. Source padding is not captured.
// The useful byte count is at most IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE.
// The shape is fixed at recording; the target binding may remain indirect.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_update_buffer(
    iree_hal_command_buffer_t* command_buffer, const void* source_buffer,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
    const iree_hal_transfer_region_t* region, iree_hal_update_flags_t flags);

// Copies the useful bytes of |region| between independently bounded binding
// windows. The shape is captured before return and fixed across replay. Useful
// writes must not alias reads or other writes; padding overlap is permitted.
// A one-row, one-slice WHOLE_BUFFER row length uses equal remaining bindings.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_copy_buffer(
    iree_hal_command_buffer_t* command_buffer, iree_hal_buffer_ref_t source_ref,
    iree_hal_buffer_ref_t target_ref, const iree_hal_transfer_region_t* region,
    iree_hal_copy_flags_t flags);

// Fills the target buffer with the given repeating value.
// Expects that |pattern_length| is one of 1, 2, or 4 and that the offset and
// length are aligned to the natural alignment of the value.
// The target buffer must be compatible with the devices owned by this
// device queue and be allocated with IREE_HAL_BUFFER_USAGE_TRANSFER.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_fill_buffer_linear(
    iree_hal_command_buffer_t* command_buffer, iree_hal_buffer_ref_t target_ref,
    const void* pattern, iree_host_size_t pattern_length,
    iree_hal_fill_flags_t flags);

// Updates a range of the given target buffer from the source host memory.
// The source host memory is copied immediately into the command buffer and
// occupies command buffer space. It is strongly recommended that large buffer
// updates are performed via iree_hal_command_buffer_copy_buffer_linear where
// there is the possibility of a zero-copy path. The |source_buffer| may be
// released by the caller immediately after this call returns. The target range
// has an explicit length of at most IREE_HAL_COMMAND_BUFFER_MAX_UPDATE_SIZE;
// WHOLE_BUFFER cannot specify the amount of host data captured during
// recording. The |target_buffer| must be compatible with the devices owned by
// this device queue and be allocated with IREE_HAL_BUFFER_USAGE_TRANSFER.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_update_buffer_linear(
    iree_hal_command_buffer_t* command_buffer, const void* source_buffer,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
    iree_hal_update_flags_t flags);

// Copies a range of one buffer to another.
// Both buffers must be compatible with the devices owned by this device
// queue and be allocated with IREE_HAL_BUFFER_USAGE_TRANSFER. Though the source
// and target buffer may be the same the ranges must not overlap (as with
// memcpy).
//
// This can be used to perform device->host, host->device, and device->device
// copies.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_copy_buffer_linear(
    iree_hal_command_buffer_t* command_buffer, iree_hal_buffer_ref_t source_ref,
    iree_hal_buffer_ref_t target_ref, iree_hal_copy_flags_t flags);

// Dispatches an execution request over a 3D grid of workgroups.
// The request may execute overlapped with any other transfer operation or
// dispatch made within the same barrier-defined sequence. The executable
// specified must be registered for use with the device driver owning the
// queue it is scheduled on.
//
// The provided constant data and binding list will be recorded into the command
// buffer and need not remain live beyond the call. If binding buffers are
// specified directly they will be retained by the command buffer until it is
// destroyed and otherwise substituted with binding table values provided during
// submission.
//
// By default |constants| and |bindings| use the dense HAL argument layout.
// With IREE_HAL_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS, pack the explicit
// arguments in |constants| using the target ABI and pass empty |bindings|.
// The target may supply additional implicit arguments.
//
// With IREE_HAL_DISPATCH_FLAG_STATIC_INDIRECT_ARGUMENTS or
// IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS, pass empty |constants|
// and a single binding containing the native argument block. This buffer
// requires IREE_HAL_BUFFER_USAGE_DISPATCH_INDIRECT_PARAMETERS and
// IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE. In both direct and indirect native
// layouts, allocations addressed by embedded pointers are not retained and
// must remain live through completion of every execution.
//
// Fails if the queue does not support dispatch operations or
// IREE_HAL_COMMAND_CATEGORY_DISPATCH was not set.
//
// May fail during recording if validation is enabled and the dispatch
// configuration is not supported by the device or function. Some
// implementations cannot verify statically and may fail asynchronously during
// execution.
//
// |executable| must have been loaded for the command buffer's exact queue
// family.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_dispatch(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    const iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags);

//===----------------------------------------------------------------------===//
// Validation support
//===----------------------------------------------------------------------===//

// Validates that all bindings in the provided |binding_table| match the
// requirements of |command_buffer| as recorded. If the command buffer does not
// use any indirect bindings the table will be ignored. If more bindings than
// are used by the command buffer are provided they will be ignored.
IREE_API_EXPORT iree_status_t iree_hal_command_buffer_validate_submission(
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table);

//===----------------------------------------------------------------------===//
// iree_hal_command_buffer_t implementation details
//===----------------------------------------------------------------------===//

typedef struct iree_hal_command_buffer_vtable_t {
  void(IREE_API_PTR* destroy)(iree_hal_command_buffer_t* command_buffer);

  iree_status_t(IREE_API_PTR* begin)(iree_hal_command_buffer_t* command_buffer);
  iree_status_t(IREE_API_PTR* end)(iree_hal_command_buffer_t* command_buffer);

  iree_status_t(IREE_API_PTR* begin_debug_group)(
      iree_hal_command_buffer_t* command_buffer, iree_string_view_t label,
      iree_hal_label_color_t label_color,
      const iree_hal_label_location_t* location);
  iree_status_t(IREE_API_PTR* end_debug_group)(
      iree_hal_command_buffer_t* command_buffer);

  // Receives global prepared effects resolved into minimum flags; effects is
  // empty and all referenced descriptor storage is borrowed for this call.
  iree_status_t(IREE_API_PTR* barrier)(
      iree_hal_command_buffer_t* command_buffer,
      const iree_hal_barrier_t* barrier);

  // Required when the family advertises COMMAND_TIMESTAMPS; otherwise NULL.
  iree_status_t(IREE_API_PTR* timestamp)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_execution_stage_t source_stage_mask,
      iree_hal_execution_stage_t target_stage_mask,
      iree_hal_buffer_ref_t target_ref, iree_hal_timestamp_flags_t flags);

  iree_status_t(IREE_API_PTR* atomic_wait)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_execution_stage_t source_stage_mask,
      iree_hal_execution_stage_t target_stage_mask,
      iree_hal_buffer_ref_t target_ref, iree_hal_atomic_wait_params_t params);

  iree_status_t(IREE_API_PTR* atomic_store)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_execution_stage_t source_stage_mask,
      iree_hal_execution_stage_t target_stage_mask,
      iree_hal_buffer_ref_t target_ref, iree_hal_atomic_store_params_t params);

  iree_status_t(IREE_API_PTR* atomic_rmw)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_execution_stage_t source_stage_mask,
      iree_hal_execution_stage_t target_stage_mask,
      iree_hal_buffer_ref_t target_ref, iree_hal_atomic_rmw_params_t params);

  iree_status_t(IREE_API_PTR* advise_buffer)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_buffer_ref_t buffer_ref, iree_hal_memory_advise_flags_t flags,
      uint64_t arg0, uint64_t arg1);

  // Fixed geometry references are narrowed to their addressed spans after
  // public validation. WHOLE_BUFFER retains dynamic remaining-range behavior.
  iree_status_t(IREE_API_PTR* fill_buffer)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_buffer_ref_t target_ref, const void* pattern,
      iree_host_size_t pattern_length, const iree_hal_fill_region_t* region,
      iree_hal_fill_flags_t flags);

  iree_status_t(IREE_API_PTR* update_buffer)(
      iree_hal_command_buffer_t* command_buffer, const void* source_buffer,
      iree_host_size_t source_offset, iree_hal_buffer_ref_t target_ref,
      const iree_hal_transfer_region_t* region, iree_hal_update_flags_t flags);

  iree_status_t(IREE_API_PTR* copy_buffer)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_buffer_ref_t source_ref, iree_hal_buffer_ref_t target_ref,
      const iree_hal_transfer_region_t* region, iree_hal_copy_flags_t flags);

  iree_status_t(IREE_API_PTR* dispatch)(
      iree_hal_command_buffer_t* command_buffer,
      iree_hal_executable_t* executable,
      iree_hal_executable_function_t function,
      const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
      iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags);
} iree_hal_command_buffer_vtable_t;
IREE_HAL_ASSERT_VTABLE_LAYOUT(iree_hal_command_buffer_vtable_t);

struct iree_hal_command_buffer_t {
  // Base HAL resource state. Must be at offset zero.
  iree_hal_resource_t resource;

  // Queue family this command buffer can be submitted to. Borrowed.
  const iree_hal_queue_family_t* queue_family;

  // Recording and lifetime mode bits.
  iree_hal_command_buffer_mode_t mode;

  // Categories permitted while recording this command buffer.
  iree_hal_command_category_t allowed_categories;

  // Process-local nonzero command-buffer identifier used by profiling sessions.
  uint64_t profile_id;

  // Maximum number of indirect binding slots.
  uint32_t binding_capacity;

  // Number of indirect binding slots referenced by recorded commands.
  uint32_t binding_count;

  // Optional implementation-independent validation state.
  void* validation_state;
};

// Returns the total size of the additional command buffer storage required for
// validating the command buffer. Returns 0 if no validation state is required.
IREE_API_EXPORT iree_host_size_t iree_hal_command_buffer_validation_state_size(
    iree_hal_command_buffer_mode_t mode, iree_host_size_t binding_capacity);

IREE_API_EXPORT void iree_hal_command_buffer_initialize(
    const iree_hal_queue_family_t* queue_family,
    iree_hal_command_buffer_mode_t mode,
    iree_hal_command_category_t command_categories,
    iree_host_size_t binding_capacity, void* validation_state,
    const iree_hal_command_buffer_vtable_t* vtable,
    iree_hal_command_buffer_t* command_buffer);

IREE_API_EXPORT void iree_hal_command_buffer_destroy(
    iree_hal_command_buffer_t* command_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_COMMAND_BUFFER_H_
