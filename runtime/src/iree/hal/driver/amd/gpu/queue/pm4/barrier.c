// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/barrier.h"

#include "iree/hal/driver/amd/gpu/queue/isa.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"

// ACQUIRE_MEM GCR fields. Bit 6 writes back scalar K$ on GFX11/GFX12.0 and
// vector V$ on GFX12.5. Whole-cache promotion must preserve either kind of
// dirty line; a graphics compiler's read-only scalar-cache premise does not
// apply to arbitrary HIP/Loom code. Forward order carries lower writeback
// through L2.
enum {
  IREE_HAL_AMD_GPU_PM4_GCR_GLM_INV = 1u << 5,
  IREE_HAL_AMD_GPU_PM4_GCR_LOWER_WB = 1u << 6,
  IREE_HAL_AMD_GPU_PM4_GCR_GLK_INV = 1u << 7,
  IREE_HAL_AMD_GPU_PM4_GCR_GLV_INV = 1u << 8,
  IREE_HAL_AMD_GPU_PM4_GCR_GL1_INV = 1u << 9,
  IREE_HAL_AMD_GPU_PM4_GCR_GL2_INV = 1u << 14,
  IREE_HAL_AMD_GPU_PM4_GCR_GL2_WB = 1u << 15,
  IREE_HAL_AMD_GPU_PM4_GCR_SEQ_FORWARD = 1u << 16,
  IREE_HAL_AMD_GPU_PM4_GCR_GL2_SCOPE_ALL = 2u << 4,
};

iree_status_t iree_hal_amd_gpu_pm4_barrier_profile_initialize(
    iree_hal_amd_gpu_gfxip_version_t gfxip,
    iree_hal_amd_gpu_pm4_barrier_profile_t* out_profile) {
  *out_profile = (iree_hal_amd_gpu_pm4_barrier_profile_t){0};
  const iree_hal_amd_gpu_queue_isa_t isa = iree_hal_amd_gpu_queue_isa(gfxip);
  if (!iree_hal_amd_gpu_queue_isa_has_pm4(isa)) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "PM4 cache encoding is unavailable for gfx%u.%u.%u",
                            gfxip.major, gfxip.minor, gfxip.stepping);
  }
  const bool gfx11 = isa == IREE_HAL_AMD_GPU_QUEUE_ISA_GFX11;
  const bool gfx125 = isa == IREE_HAL_AMD_GPU_QUEUE_ISA_GFX125;
  const uint32_t lower_writeback =
      IREE_HAL_AMD_GPU_PM4_GCR_LOWER_WB | IREE_HAL_AMD_GPU_PM4_GCR_SEQ_FORWARD;
  const uint32_t shader = lower_writeback | IREE_HAL_AMD_GPU_PM4_GCR_GLK_INV |
                          IREE_HAL_AMD_GPU_PM4_GCR_GLV_INV |
                          (gfx11 ? IREE_HAL_AMD_GPU_PM4_GCR_GLM_INV |
                                       IREE_HAL_AMD_GPU_PM4_GCR_GL1_INV
                                 : 0);
  const uint32_t system_scope =
      gfx125 ? IREE_HAL_AMD_GPU_PM4_GCR_GL2_SCOPE_ALL : 0;
  *out_profile = (iree_hal_amd_gpu_pm4_barrier_profile_t){
      .shader = shader,
      .release =
          lower_writeback | IREE_HAL_AMD_GPU_PM4_GCR_GL2_WB | system_scope,
      .acquire = shader | IREE_HAL_AMD_GPU_PM4_GCR_GL2_WB |
                 IREE_HAL_AMD_GPU_PM4_GCR_GL2_INV | system_scope,
      // Cover the shader cache lines that can fetch a neighboring slot.
      // PAL uses the same spacing for execute-indirect spill tables.
      .shader_input_granule = gfx11 ? 128 : 256,
      .command_processor_bypasses_l2 = !gfx11,
  };
  return iree_ok_status();
}

static uint32_t iree_hal_amd_gpu_pm4_barrier_execution(
    iree_hal_execution_stage_t stages) {
  if (stages & (IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS |
                IREE_HAL_EXECUTION_STAGE_TRANSFER |
                IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE)) {
    return IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE |
           IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA;
  }
  // Scalar atomics may execute on shaders. Confirmed MEC operations need no
  // independent join, but the public stage covers both implementations.
  return (stages &
          (IREE_HAL_EXECUTION_STAGE_DISPATCH | IREE_HAL_EXECUTION_STAGE_ATOMIC))
             ? IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE
             : 0;
}

void iree_hal_amd_gpu_pm4_barrier_control(
    const iree_hal_amd_gpu_pm4_barrier_profile_t* profile, bool program,
    iree_hal_atomic_flags_t flags, iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage,
    iree_hal_amd_gpu_pm4_barrier_t* before,
    iree_hal_amd_gpu_pm4_barrier_t* after) {
  before->execution |= iree_hal_amd_gpu_pm4_barrier_execution(source_stage);
  const bool system = (flags & IREE_HAL_ATOMIC_FLAG_SYSTEM_SCOPE) ||
                      (!program && profile->command_processor_bypasses_l2);
  if (flags & IREE_HAL_ATOMIC_FLAG_RELEASE) {
    before->release_cache_control |=
        system ? profile->release : profile->shader;
  }
  if (program && (target_stage & ~IREE_HAL_EXECUTION_STAGE_HOST)) {
    after->execution |= IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE;
  }
  if (flags & IREE_HAL_ATOMIC_FLAG_ACQUIRE) {
    // An acquired payload can include shader-written grids consumed by
    // bypassing command fetch, even when the wait itself runs on a shader.
    const bool command_fetch =
        profile->command_processor_bypasses_l2 &&
        (target_stage & IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS);
    after->acquire_cache_control |=
        system || command_fetch ? profile->acquire : profile->shader;
  }
}

void iree_hal_amd_gpu_pm4_barrier_add(
    const iree_hal_amd_gpu_pm4_barrier_profile_t* profile,
    iree_hal_execution_stage_t source_stage,
    iree_hal_amd_gpu_barrier_scopes_t scopes,
    iree_hal_amd_gpu_pm4_barrier_t* barrier) {
  const iree_hal_access_scope_t source = scopes.source;
  const iree_hal_access_scope_t target = scopes.target;
  iree_hal_barrier_flags_t flags = scopes.flags;
  const iree_hal_access_scope_t transfer = IREE_HAL_ACCESS_SCOPE_TRANSFER_READ |
                                           IREE_HAL_ACCESS_SCOPE_TRANSFER_WRITE;
  const iree_hal_access_scope_t shader =
      IREE_HAL_ACCESS_SCOPE_CONSTANT_READ |
      IREE_HAL_ACCESS_SCOPE_DISPATCH_READ |
      IREE_HAL_ACCESS_SCOPE_DISPATCH_WRITE | IREE_HAL_ACCESS_SCOPE_ATOMIC_READ |
      IREE_HAL_ACCESS_SCOPE_ATOMIC_WRITE | transfer;
  const iree_hal_access_scope_t command_processor =
      IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ |
      IREE_HAL_ACCESS_SCOPE_ATOMIC_READ | IREE_HAL_ACCESS_SCOPE_ATOMIC_WRITE |
      transfer;
  if (source & shader) {
    barrier->release_cache_control |= profile->shader;
  }
  if (target & shader) {
    barrier->acquire_cache_control |= profile->shader;
  }
  // The CP reads grids natively. A shader may also read them to prepare
  // private ABI fields. Include that reader at publication when the
  // producer can bypass L2, even if a direct command consumes the barrier.
  const iree_hal_access_scope_t shader_readers =
      shader | IREE_HAL_ACCESS_SCOPE_INDIRECT_COMMAND_READ;
  if (profile->command_processor_bypasses_l2 && (source & command_processor) &&
      (target & shader_readers)) {
    flags |= IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE;
  }
  if (profile->command_processor_bypasses_l2 && (source & shader) &&
      (target & command_processor)) {
    // GFX12 shader reads can leave earlier dirty L2 lines behind. Crossing to
    // a bypassing CP reader requires writeback even for a read/read edge.
    flags |= IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE;
  }
  if (flags & IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE) {
    barrier->release_cache_control |= profile->release;
  }
  if (flags & IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE) {
    barrier->acquire_cache_control |= profile->acquire;
  }
  iree_hal_execution_stage_t stages = source_stage;
  if (!stages && (source || flags)) {
    // A visibility-only record still covers its local producers. Explicit
    // source stages (including HOST) let the caller narrow that domain.
    if ((source & (transfer | IREE_HAL_ACCESS_SCOPE_MEMORY_READ |
                   IREE_HAL_ACCESS_SCOPE_MEMORY_WRITE)) ||
        !source) {
      stages = IREE_HAL_EXECUTION_STAGE_COMMAND_RETIRE;
    } else if (source & shader) {
      stages = IREE_HAL_EXECUTION_STAGE_DISPATCH;
    }
  }
  barrier->execution |= iree_hal_amd_gpu_pm4_barrier_execution(stages);
}

iree_hal_amd_gpu_pm4_barrier_t iree_hal_amd_gpu_pm4_barrier_prepare(
    const iree_hal_amd_gpu_pm4_barrier_profile_t* profile,
    const iree_hal_barrier_list_t* barriers) {
  if (!barriers) {
    return (iree_hal_amd_gpu_pm4_barrier_t){
        .release_cache_control = profile->release,
        .acquire_cache_control = profile->acquire,
        .execution = IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE |
                     IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA,
    };
  }
  iree_hal_amd_gpu_pm4_barrier_t result = {0};
  for (iree_host_size_t i = 0; i < barriers->count; ++i) {
    const iree_hal_barrier_t* barrier = &barriers->values[i];
    iree_hal_amd_gpu_pm4_barrier_add(profile, barrier->source_stage_mask,
                                     iree_hal_amd_gpu_barrier_scopes(barrier),
                                     &result);
  }
  return result;
}

uint32_t* iree_hal_amd_gpu_pm4_barrier_emit(
    uint32_t* words, iree_hal_amd_gpu_pm4_barrier_t barrier) {
  if (barrier.execution & IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_COMPUTE) {
    words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
  }
  if (barrier.execution & IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA) {
    words = iree_hal_amd_gpu_pm4_emit_dma_flush(words);
  }
  const uint32_t cache_control =
      barrier.release_cache_control | barrier.acquire_cache_control;
  if (cache_control) {
    words = iree_hal_amd_gpu_pm4_emit_acquire(words, cache_control);
  }
  return words;
}

uint32_t* iree_hal_amd_gpu_pm4_barrier_emit_tail(
    uint32_t* words, iree_hal_amd_gpu_pm4_barrier_t barrier,
    uint32_t* out_release_cache_control) {
  // Acquire work must complete synchronously before completion publication.
  // Include release work in the same action so mixed barriers retain their
  // established release-before-publication behavior without reversing the
  // two cache directions around an asynchronous release.
  if (barrier.acquire_cache_control) {
    words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
  }
  if (barrier.execution & IREE_HAL_AMD_GPU_PM4_BARRIER_EXECUTION_DMA) {
    words = iree_hal_amd_gpu_pm4_emit_dma_flush(words);
  }
  if (barrier.acquire_cache_control) {
    words = iree_hal_amd_gpu_pm4_emit_acquire(
        words, barrier.release_cache_control | barrier.acquire_cache_control);
    *out_release_cache_control = 0;
    return words;
  }

  // RELEASE_MEM has no instruction invalidation field. All instruction
  // publication is acquire-directed and therefore took the synchronous path.
  IREE_ASSERT(!(barrier.release_cache_control & 3u));
  const uint32_t acquire = barrier.release_cache_control;
  // GCR's middle fields retain their relative order in the release layout.
  // Low metadata/scope bits, lower writeback, and scalar invalidation move
  // separately. These mappings also preserve GFX12.5's repurposed fields.
  *out_release_cache_control =
      ((acquire >> 4) & 3u) | ((acquire >> 6) & 0xffcu) |
      ((acquire & (1u << 6)) << 6) | ((acquire & (1u << 7)) << 11);
  return words;
}
