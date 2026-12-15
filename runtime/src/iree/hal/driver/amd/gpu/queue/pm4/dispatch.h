// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_DISPATCH_H_
#define IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_DISPATCH_H_

#include "iree/hal/command_buffer.h"
#include "iree/hal/driver/amd/gpu/dispatch.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/launch.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// One placed PM4 function. The executable dominates every borrowed pointer;
// captured dispatches keep that executable alive through native completion.
typedef struct iree_hal_amd_gpu_pm4_function_t {
  // Executable-owned reflection and shared argument representation.
  iree_hal_amd_gpu_function_t base;
  // Placed register/SGPR state prepared once for this exact family.
  iree_hal_amd_gpu_pm4_launch_t launch;
  // Placed AMDHSA descriptor for a shader-visible packet, or zero if unused.
  uint64_t packet_kernel_object;
} iree_hal_amd_gpu_pm4_function_t;
static_assert(sizeof(void*) != 8 ||
                  sizeof(iree_hal_amd_gpu_pm4_function_t) == 64,
              "placed functions occupy one cache line");

// Shader-readable AMDHSA packet. It is never submitted to the PM4 firmware;
// command packets independently own execution and cache transitions.
typedef struct iree_hal_amd_gpu_pm4_dispatch_packet_t {
  // KERNEL_DISPATCH packet type with no implicit ordering or fence requests.
  uint16_t header;
  // Number of active grid axes, from one through three.
  uint16_t setup;
  // Nominal workitems per group along each axis.
  uint16_t workgroup_size[3];
  // Reserved AMDHSA field, initialized to zero.
  uint16_t reserved0;
  // Exact workitems along each axis, including any partial final group.
  uint32_t grid_size[3];
  // Fixed private bytes per workitem; dynamic scratch needs separate admission.
  uint32_t private_segment_size;
  // Fixed and dynamic LDS bytes per workgroup.
  uint32_t group_segment_size;
  // Placed 64-byte AMDHSA descriptor address.
  uint64_t kernel_object;
  // Invocation's actual native kernarg address, including external arguments.
  uint64_t kernarg_address;
  // Reserved AMDHSA field, initialized to zero.
  uint64_t reserved1;
  // Zero: completion belongs to the native PM4 retirement protocol.
  uint64_t completion_signal;
} iree_hal_amd_gpu_pm4_dispatch_packet_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_dispatch_packet_t) == 64,
              "AMDHSA dispatch packets must match the 64-byte ABI");

// One target in an ordered batch. The only user address is a read-only
// 12-byte row. Both destinations are relative to invocation-private roots.
typedef struct iree_hal_amd_gpu_pm4_grid_row_t {
  // Native address of the public XYZ workgroup counts.
  uint64_t counts;
  // Byte offset of private native kernargs, ignored when grid is empty.
  uint32_t argument_offset;
  // Byte offset of a shader-readable packet, or UINT32_MAX when absent.
  uint32_t packet_offset;
  // Hidden XYZ field locations, empty for caller-owned arguments.
  iree_hal_amd_gpu_kernarg_grid_t grid;
} iree_hal_amd_gpu_pm4_grid_row_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_grid_row_t) == 24,
              "grid rows must match the resident kernel");

// A dispatch on the resident writer prepares one row per workgroup.
typedef struct iree_hal_amd_gpu_pm4_grid_arguments_t {
  // First contiguous target row in this batch.
  uint64_t rows;
  // Base of private native kernargs for all targets.
  uint64_t arguments;
  // Base of private packet storage, possibly a separate retirement pool.
  uint64_t packets;
} iree_hal_amd_gpu_pm4_grid_arguments_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_grid_arguments_t) == 24,
              "grid kernargs must match the resident kernel");

// PM4 reads groups natively. A writer is only needed for shader-visible ABI
// inputs that the runtime owns.
static inline bool iree_hal_amd_gpu_pm4_dispatch_needs_grid(
    const iree_hal_amd_gpu_pm4_function_t* function,
    iree_hal_dispatch_flags_t flags) {
  return (flags & IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS) &&
         (function->packet_kernel_object ||
          (!iree_hal_dispatch_uses_indirect_arguments(flags) &&
           iree_hal_amd_gpu_kernarg_grid_present(
               function->base.kernarg->grid)));
}

// Immediate submissions append one writer's arguments and row when needed.
typedef struct iree_hal_amd_gpu_pm4_dispatch_storage_t {
  // Total byte extent of the immediate argument reservation.
  uint32_t length;
  // Power-of-two alignment of the reservation.
  uint32_t alignment;
  // Byte offset of writer arguments and row, or UINT32_MAX if absent.
  uint32_t prepare_offset;
} iree_hal_amd_gpu_pm4_dispatch_storage_t;

iree_hal_amd_gpu_pm4_dispatch_storage_t iree_hal_amd_gpu_pm4_dispatch_storage(
    const iree_hal_amd_gpu_pm4_function_t* function,
    iree_hal_dispatch_flags_t flags);

// Returns relocation-free grid writer instructions and descriptor facts.
iree_status_t iree_hal_amd_gpu_pm4_grid_program_query(
    iree_hal_amd_gpu_gfxip_version_t gfxip, iree_const_byte_span_t* out_code,
    iree_hal_amd_gpu_image_kernel_t* out_kernel);

// Admitted dispatch geometry, independent of packet publication mode.
typedef struct iree_hal_amd_gpu_pm4_dispatch_t {
  // Shared launch geometry admitted at the public boundary.
  iree_hal_amd_gpu_dispatch_geometry_t geometry;
  // Admitted private storage per hardware wave slot, rounded to 256 bytes.
  uint32_t scratch_wave_byte_length;
} iree_hal_amd_gpu_pm4_dispatch_t;

// One launch, including any device-side ABI copies, fits the smallest queue's
// bounded publication window alongside its dependencies and retirement tail.
enum {
  IREE_HAL_AMD_GPU_PM4_DISPATCH_MAX_WORDS = 160,
  // Program binding with two user SGPRs, direct launch, join, and acquire.
  IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_WORDS = 26 + 5 + 2 + 8,
  // Word offsets in this fixed launch contract used by command recording.
  IREE_HAL_AMD_GPU_PM4_GRID_ARGUMENT_WORD = 24,
  IREE_HAL_AMD_GPU_PM4_GRID_COUNT_WORD = 27,
};

// Admits public launch geometry and argument representation against a prepared
// executable. Does not access buffers, capture caller storage, or resolve
// native addresses. Direct calls and command recording use the same ABI
// contract; their respective public boundaries validate direct or indirect
// references.
iree_status_t iree_hal_amd_gpu_pm4_dispatch_prepare(
    const iree_hal_amd_gpu_pm4_function_t* function,
    uint32_t maximum_group_segment_byte_length,
    uint32_t maximum_scratch_wave_byte_length,
    iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_host_size_t binding_count, iree_hal_dispatch_flags_t flags,
    iree_hal_amd_gpu_pm4_dispatch_t* out_dispatch);

// Writes one immediate grid writer's arguments and row at |target|. Its
// device address is |address|. |packet| and |arguments| name independently
// reserved destinations and the shader always reads one exact XYZ tuple.
void iree_hal_amd_gpu_pm4_grid_emplace(uint64_t address, uint64_t counts,
                                       uint64_t arguments, uint64_t packet,
                                       iree_hal_amd_gpu_kernarg_grid_t grid,
                                       void* target);

// Initializes the immutable packet fields. Device preparation fills indirect
// grid counts; publication binds the invocation's actual kernarg address. The
// supplied target may be a recording template; the final invocation storage
// is 64-byte aligned and owned through native retirement.
void iree_hal_amd_gpu_pm4_dispatch_emplace_packet(
    const iree_hal_amd_gpu_pm4_function_t* function,
    const iree_hal_amd_gpu_pm4_dispatch_t* dispatch,
    iree_hal_dispatch_flags_t flags,
    iree_hal_amd_gpu_pm4_dispatch_packet_t* target);

// Launches one grid batch, then joins its private writes before consumption.
uint32_t* iree_hal_amd_gpu_pm4_dispatch_emit_prepare(
    uint32_t* words, const iree_hal_amd_gpu_pm4_launch_t* program,
    uint64_t arguments, uint32_t cache_control);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_DISPATCH_H_
