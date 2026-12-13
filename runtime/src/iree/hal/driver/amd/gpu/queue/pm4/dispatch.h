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

// Executable-owned packet inputs for a function requesting the dispatch ABI.
typedef struct iree_hal_amd_gpu_pm4_dispatch_packet_info_t {
  // Placed AMDHSA descriptor address, independent of its instruction entry.
  uint64_t kernel_object;
  // Borrowed executable-owned program converting indirect groups to items.
  const iree_hal_amd_gpu_pm4_launch_t* prepare;
} iree_hal_amd_gpu_pm4_dispatch_packet_info_t;

// One placed PM4 function. The executable dominates every borrowed pointer;
// captured dispatches keep that executable alive through native completion.
typedef struct iree_hal_amd_gpu_pm4_function_t {
  // Executable-owned reflection and shared argument representation.
  iree_hal_amd_gpu_function_t base;
  // Placed register/SGPR state prepared once for this exact family.
  iree_hal_amd_gpu_pm4_launch_t launch;
  // Borrowed executable-owned packet inputs, or NULL when unused by the ABI.
  const iree_hal_amd_gpu_pm4_dispatch_packet_info_t* packet;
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
              "AMDHSA dispatch packets occupy one cache line");

// Kernarg geometry, independent of the invocation's native addresses. The
// shader-readable dispatch packet has separate retirement or invocation
// storage.
typedef struct iree_hal_amd_gpu_pm4_dispatch_storage_t {
  // Native kernargs, optional preparation arguments, and their count-copy
  // table.
  uint32_t length;
  // Power-of-two alignment of the complete allocation.
  uint32_t alignment;
  // Helper argument offset; unused without indirect packet preparation.
  uint32_t prepare_offset;
  // Private packing program arguments, or zero when it has no writes.
  uint32_t count_offset;
} iree_hal_amd_gpu_pm4_dispatch_storage_t;

// Native arguments for the resident count program. The private copy ranges
// follow this record in the same allocation as their destination kernargs.
typedef struct iree_hal_amd_gpu_pm4_count_arguments_t {
  // Source of the three device-produced workgroup counts.
  uint64_t counts;
  // Invocation-private native kernarg address.
  uint64_t target;
  // Byte displacement of the packed ranges relative to target.
  uint32_t table_offset;
  // Number of ranges copied by one workgroup.
  uint32_t range_count;
} iree_hal_amd_gpu_pm4_count_arguments_t;
static_assert(sizeof(iree_hal_amd_gpu_pm4_count_arguments_t) == 24,
              "count kernargs match the resident program");

// Queries bounded argument storage for an admitted function/argument mode.
iree_hal_amd_gpu_pm4_dispatch_storage_t iree_hal_amd_gpu_pm4_dispatch_storage(
    const iree_hal_amd_gpu_pm4_function_t* function,
    iree_hal_dispatch_flags_t flags);

// Native program bytes and descriptor facts; both have static lifetime.
typedef struct iree_hal_amd_gpu_pm4_dispatch_program_t {
  // Relocation-free instructions; the owner appends speculative fetch padding.
  iree_const_byte_span_t code;
  // Descriptor register facts, with entry_offset zero before placement.
  iree_hal_amd_gpu_image_kernel_t kernel;
} iree_hal_amd_gpu_pm4_dispatch_program_t;

// Selects the indirect packet preparation program for a physical instruction
// set. Its two native arguments are the count tuple and destination packet
// addresses. One workitem writes exactly the three packet grid fields.
iree_status_t iree_hal_amd_gpu_pm4_dispatch_program_query(
    iree_hal_amd_gpu_gfxip_version_t gfxip,
    iree_hal_amd_gpu_pm4_dispatch_program_t* out_program);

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
  // Each geometry writer has two user SGPRs and one direct workgroup.
  IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_LAUNCH_WORDS = 26 + 5,
  // All geometry writers precede one shared compute join and cache acquire.
  IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_JOIN_WORDS = 2 + 8,
  // Instruction extent, including alignment and speculative fetch padding.
  IREE_HAL_AMD_GPU_PM4_DISPATCH_PROGRAM_LENGTH = 512,
};

static inline uint32_t iree_hal_amd_gpu_pm4_dispatch_prepare_word_count(
    bool packet, bool counts) {
  const uint32_t writers = (uint32_t)packet + (uint32_t)counts;
  return writers
             ? writers * IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_LAUNCH_WORDS +
                   IREE_HAL_AMD_GPU_PM4_DISPATCH_PREPARE_JOIN_WORDS
             : 0;
}

// Selects the resident program that writes the requested native block counts.
iree_status_t iree_hal_amd_gpu_pm4_count_program_query(
    iree_hal_amd_gpu_gfxip_version_t gfxip,
    iree_hal_amd_gpu_pm4_dispatch_program_t* out_program);

// Admits public launch geometry and argument representation against a prepared
// executable. Does not access buffers, capture caller storage, or resolve
// native addresses. Direct calls and command recording use the same ABI
// contract; their respective public boundaries validate direct or indirect
// references. A nonzero hostcall_buffer_address provisions the hostcall
// argument service: kernels naming a hidden hostcall buffer are admitted and
// receive that address. Zero rejects such kernels.
iree_status_t iree_hal_amd_gpu_pm4_dispatch_prepare(
    const iree_hal_amd_gpu_pm4_function_t* function,
    uint32_t maximum_group_segment_byte_length,
    uint32_t maximum_scratch_wave_byte_length, uint64_t hostcall_buffer_address,
    iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_host_size_t binding_count, iree_hal_dispatch_flags_t flags,
    iree_hal_amd_gpu_pm4_dispatch_t* out_dispatch);

// Writes admitted native kernargs from captured or recording-time inputs. Dense
// arguments consume one resolved address per binding; custom direct arguments
// preserve native explicit offsets. Hidden geometry, helper arguments, and
// padding are initialized here. Shader-readable packets are initialized
// separately. Target covers dispatch_storage().length and does not overlap the
// inputs. This transform cannot fail.
void iree_hal_amd_gpu_pm4_dispatch_emplace_arguments(
    const iree_hal_amd_gpu_pm4_function_t* function,
    const iree_hal_amd_gpu_pm4_dispatch_t* dispatch,
    iree_const_byte_span_t constants, const uint64_t* binding_addresses,
    iree_hal_dispatch_flags_t flags,
    const iree_hal_amd_gpu_pm4_dispatch_storage_t* storage, void* target);

// Same as iree_hal_amd_gpu_pm4_dispatch_emplace_arguments, and additionally
// writes hostcall_buffer_address into the hidden hostcall buffer argument.
// Used only for kernels whose layout names that argument (requirements has
// IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_HOSTCALL); all other launches take the
// function above, which is unchanged.
void iree_hal_amd_gpu_pm4_dispatch_emplace_arguments_hostcall(
    const iree_hal_amd_gpu_pm4_function_t* function,
    const iree_hal_amd_gpu_pm4_dispatch_t* dispatch,
    iree_const_byte_span_t constants, const uint64_t* binding_addresses,
    iree_hal_dispatch_flags_t flags, uint64_t hostcall_buffer_address,
    const iree_hal_amd_gpu_pm4_dispatch_storage_t* storage, void* target);

// Initializes the immutable packet fields. Device preparation fills indirect
// grid counts; publication binds the invocation's actual kernarg address. The
// supplied target may be a recording template; the final invocation storage
// is 64-byte aligned and owned through native retirement.
void iree_hal_amd_gpu_pm4_dispatch_emplace_packet(
    const iree_hal_amd_gpu_pm4_function_t* function,
    const iree_hal_amd_gpu_pm4_dispatch_t* dispatch,
    iree_hal_dispatch_flags_t flags,
    iree_hal_amd_gpu_pm4_dispatch_packet_t* target);

// Emits each selected geometry writer, then joins their independent writes
// before the consuming launch is bound. At least one program is selected.
uint32_t* iree_hal_amd_gpu_pm4_dispatch_emit_prepare(
    uint32_t* words, const iree_hal_amd_gpu_pm4_launch_t* packet,
    uint64_t packet_arguments, const iree_hal_amd_gpu_pm4_launch_t* counts,
    uint64_t count_arguments, uint32_t cache_control);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_AMD_GPU_QUEUE_PM4_DISPATCH_H_
