// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_AMD_DRIVER_H_
#define IREE_HAL_DRIVER_AMD_DRIVER_H_

#include "amdf/rocjitsu.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Cold fabric configuration, borrowed only during driver creation.
typedef struct iree_hal_amd_driver_options_t {
  // Native provider lifetime policy; defaults to PROCESS.
  amdf_native_lifetime_t native_lifetime;
  // Number of explicitly configured simulator machines, zero for native only.
  uint32_t rocjitsu_machine_count;
  // Borrowed machine descriptions and strings, copied by libamdf at bootstrap.
  const amdf_rocjitsu_machine_create_info_t* rocjitsu_machines;
} iree_hal_amd_driver_options_t;

void iree_hal_amd_driver_options_initialize(
    iree_hal_amd_driver_options_t* out_options);

// Creates an independent AMD driver and libamdf fabric. Devices retain
// that fabric independently of the driver and registry. Discovery creates no
// schedulable device state. GPU scheme filtering uses query-only endpoint
// identity and queue-family descriptors; activation occurs only when the
// selected device is created.
// |options| and its referenced inputs are borrowed only during this call.
// Explicit simulator machines are added before passive discovery. Each may
// contain multiple devices. Configured machines define the complete fabric;
// native endpoints are excluded from discovery and device creation.
// |options.native_lifetime| is passed unchanged to libamdf. PROCESS supports
// Linux KFD host registration and requires coordination with foreign KFD VM
// mutations. Its primary VM can survive fabric destruction and prevent fresh
// acquisition; retain one driver/fabric for all GPU devices using that process
// context. INSTANCE bounds acquired native state to this fabric's lifetime;
// unsupported native services fail explicitly. It does not promise isolated GPU
// addresses.
//
// The XDNA engine exposes `xdna`; the GPU engine exposes `rdna`, `cdna`, and
// `amdgpu`. Only engines selected at build time are available. Each scheme has
// an independent ordinal namespace: NPUs, RDNA GPUs, CDNA GPUs, and all
// supported GPUs, respectively. GPU discovery requires a usable native compute
// family; architecture alone is insufficient. A bare scheme selects visible
// ordinal zero; `rdna:N` and `rdna://N` index the same visible list.
// The scheme-less default is the first visible endpoint in native order.
//
// Driver creation captures HAL_AMD_GPU_ASSIGNMENT when the GPU engine is built.
// This optional ordered list restricts every GPU scheme and opaque device ID
// to exact OS identities: linux_device:<decimal major>:<decimal minor> or
// windows_adapter:<hex LUID>:<decimal physical adapter index>. Unset preserves
// native enumeration order; empty or whitespace-only assigns no GPUs. Entries
// must each identify exactly one GPU in the passive native snapshot. Malformed,
// missing, ambiguous, non-GPU, and duplicate entries fail with
// INVALID_ARGUMENT. An assigned GPU still requires supported execution; another
// unassigned GPU never substitutes for it. Assignment does not affect XDNA or
// native topology. These OS identities are machine-local and can change on
// reboot or removal.
//
// Driver creation also captures the enabled schemes' HAL_VISIBLE_XDNA_DEVICES,
// HAL_VISIBLE_RDNA_DEVICES, HAL_VISIBLE_CDNA_DEVICES, and
// HAL_VISIBLE_AMDGPU_DEVICES variables. Each list selects and orders ordinals
// from that scheme's supported endpoints in assignment order (native order
// without assignment). They cannot widen the physical GPU assignment. Unset
// exposes all; empty or whitespace-only exposes none. Duplicate, malformed, and
// out-of-range ordinals fail driver creation with INVALID_ARGUMENT. Variables
// are independent: filtering amdgpu does not filter rdna. Changing environment
// values afterward does not change this driver or its native topology.
//
// Enumeration emits `GPU-<16 hexadecimal digits>` when a native persistent
// GPU identifier selects exactly one visible endpoint. Missing or ambiguous
// identifiers use `id/<32 hexadecimal digits>` paths instead. Exact `id/`
// paths remain accepted for all endpoints; those instance-local identities may
// become stale after native removal, reset, or reboot. GPU identifiers may
// change with device partitioning. Identity selection requires a full
// identifier and still requires the endpoint to match the requested scheme's
// visible set. An unsupported or hidden identity fails with UNAVAILABLE before
// native activation. Opaque numeric device IDs returned by enumeration name
// native endpoints without a scheme and retain their meaning across aliases;
// they are not the public URI ordinals. Visibility is device selection policy,
// not access control. The `columns` XDNA parameter selects context width
// (default 1). GPU options are `queue_count` (default 4), `queue_family` (an
// exact native family ordinal; otherwise prefer AQL on CDNA and PM4 on RDNA),
// and `host_numa_node` (an explicit CPU NUMA override). GPU and XDNA devices
// automatically prefer their native host node within the caller's proactor
// pool, otherwise using its first entry. An override must name a pool entry.
iree_status_t iree_hal_amd_driver_create(
    const iree_hal_amd_driver_options_t* options,
    iree_allocator_t host_allocator, iree_hal_driver_t** out_driver);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // IREE_HAL_DRIVER_AMD_DRIVER_H_
