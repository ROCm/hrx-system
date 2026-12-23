// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_XDNA_UMD_DRM_CONTEXT_H_
#define AMDF_SRC_XDNA_UMD_DRM_CONTEXT_H_

#include <drm/amdxdna_accel.h>

#include "libamdf/src/atomics.h"
#include "libamdf/src/xdna/umd/context.h"
#include "libamdf/src/xdna/umd/drm/device.h"

// One schedulable hardware context and its private execution state.
struct amdf_xdna_umd_context_t {
  // Ordinary-address-domain device borrowed through context destruction.
  amdf_xdna_umd_device_t* device;
  // Hardware context, or AMDXDNA_INVALID_CTX_HANDLE after destruction.
  uint32_t handle;
  // Native DRM timeline handle, or zero without a timeline.
  uint32_t completion_syncobj;
  // Driver-owned controller ring in context-lifetime shared backing.
  amdf_linux_xdna_buffer_t controller_queue;
  // Firmware-configured no-effects PDI for transaction-interpreter targets
  // whose command transport requires a CU image before submission.
  amdf_linux_xdna_buffer_t bootstrap_pdi;
  // Validated native ring capacity, or zero for the DRM timeline path.
  uint32_t controller_capacity;
  // Exclusive lease to publish work and consume its native results.
  amdf_atomic_uint32_t queue_leased;
  // First observed terminal firmware or bootstrap-admission failure.
  amdf_atomic_uint64_t terminal_status;
  // Last native sequence plus one, assigned under the exclusive queue lease.
  uint64_t last_native_sequence;
  // Temporary execution-admission backing, retained after uncertain native
  // failure until context destruction proves that it is no longer reachable.
  struct {
    // CPU-visible native command/result packet.
    amdf_linux_xdna_buffer_t packet;
    // Heap suballocation containing a transaction with no device effects.
    amdf_linux_xdna_buffer_t instructions;
  } admission;
};

#ifdef __cplusplus
extern "C" {
#endif

// Qualifies direct ELF submission once per context. Controller contexts
// already have their kernel-managed ring at hardware context creation.
// Called only by cold queue construction under the exclusive queue lease.
// Failure records a terminal status and retains any unretired native backing
// on this live context. Ordinary memory use does not require this operation.
amdf_status_t amdf_linux_xdna_context_prepare_execution(
    amdf_xdna_umd_context_t* context);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AMDF_SRC_XDNA_UMD_DRM_CONTEXT_H_
