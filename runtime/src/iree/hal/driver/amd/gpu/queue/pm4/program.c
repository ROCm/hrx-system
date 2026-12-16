// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/pm4/program.h"

#include "iree/base/internal/memory_copy.h"
#include "iree/hal/driver/amd/gpu/queue/builtin.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"
#include "iree/hal/driver/amd/status.h"

iree_status_t iree_hal_amd_gpu_pm4_program_pool_initialize(
    iree_hal_amd_gpu_context_t* context, uint32_t native_family_ordinal,
    uint32_t queue_count, bool chain, iree_allocator_t host_allocator,
    iree_hal_amd_gpu_pm4_program_pool_t* out_pool) {
  *out_pool = (iree_hal_amd_gpu_pm4_program_pool_t){.chain = chain};
  const iree_hal_amd_gpu_gfxip_version_t gfxip = {
      context->target_info.gfx_ip.major, context->target_info.gfx_ip.minor,
      context->target_info.gfx_ip.stepping};
  const iree_hal_amd_gpu_builtin_set_t* set =
      iree_hal_amd_gpu_builtin_set(gfxip);
  if (!set || !set->prepare_grids.code_length) {
    return iree_make_status(
        IREE_STATUS_UNIMPLEMENTED,
        "PM4 queue programs are unavailable for gfx%u.%u.%u", gfxip.major,
        gfxip.minor, gfxip.stepping);
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_program_pool_initialize(
      context, native_family_ordinal, queue_count,
      AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE |
          AMDF_MEMORY_ACCESS_EXECUTE,
      host_allocator, &out_pool->storage));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_input_memory_initialize(
      context, native_family_ordinal, AMDF_MEMORY_ACCESS_READ,
      &out_pool->inputs));
  const struct {
    // Immutable instructions and native launch requirements.
    const iree_hal_amd_gpu_builtin_t* program;
    // Register state prepared for the placed kernel.
    iree_hal_amd_gpu_pm4_launch_t* launch;
  } builtins[] = {
      {&set->apply_fixups, &out_pool->fixup},
      {&set->blit, &out_pool->blit},
      {&set->prepare_grids, &out_pool->grids},
      {&set->control_device_32, &out_pool->control[0]},
      {&set->control_device_64, &out_pool->control[1]},
      {&set->control_system_32, &out_pool->control[2]},
      {&set->control_system_64, &out_pool->control[3]},
  };
  const uint32_t builtin_count = IREE_ARRAYSIZE(builtins);
  uint64_t byte_length =
      256;  // Instruction fetch padding after the final entry.
  for (uint32_t i = 0; i < builtin_count; ++i) {
    byte_length += iree_align_uint64(builtins[i].program->code_length, 256);
  }
  iree_byte_span_t contents;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_code_allocate(
      context, &out_pool->storage.resident, byte_length, 256, host_allocator,
      &out_pool->code, &out_pool->code_upload, &contents));
  uint64_t address = 0;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      context->api->memory_query_address(out_pool->code.handle, 0,
                                         AMDF_MEMORY_ADDRESS_GPU, &address),
      "query program builtin address"));
  const amdf_queue_format_features_t format_features =
      context->families[native_family_ordinal].format_features;
  memset(contents.data, 0, byte_length);
  uint64_t offset = 0;
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < builtin_count && iree_status_is_ok(status); ++i) {
    const iree_hal_amd_gpu_builtin_t* builtin = builtins[i].program;
    memcpy(contents.data + offset, iree_hal_amd_gpu_builtin_code(builtin),
           builtin->code_length);
    const iree_hal_amd_gpu_image_kernel_t kernel =
        iree_hal_amd_gpu_builtin_kernel(builtin, offset);
    status = iree_hal_amd_gpu_pm4_launch_initialize(
        gfxip, format_features, &kernel, address, builtins[i].launch);
    offset += iree_align_uint64(builtin->code_length, 256);
  }
  return status;
}

void iree_hal_amd_gpu_pm4_program_pool_deinitialize(
    iree_hal_amd_gpu_pm4_program_pool_t* pool) {
  if (!pool->storage.context) {
    return;
  }
  iree_hal_amd_gpu_code_upload_free(pool->code_upload);
  iree_hal_amd_fabric_memory_deinitialize(pool->storage.context->api,
                                          pool->storage.context->event_sink,
                                          &pool->code);
  iree_hal_amd_gpu_program_pool_deinitialize(&pool->storage);
}

uint32_t* iree_hal_amd_gpu_pm4_fixup_emit(
    uint32_t* words, const iree_hal_amd_gpu_pm4_launch_t* launch,
    uint64_t arguments_address, uint32_t entry_count) {
  const uint32_t size[3] = {64, 1, 1};
  const uint32_t partial[3] = {0, 0, 0};
  const uint32_t groups[3] = {(entry_count - 1) / 64 + 1, 1, 1};
  const iree_hal_amd_gpu_pm4_launch_inputs_t inputs = {.kernarg_pointer =
                                                           arguments_address};
  words = iree_hal_amd_gpu_pm4_launch_emit(words, launch, size, partial, 0,
                                           &inputs);
  return iree_hal_amd_gpu_pm4_emit_dispatch_direct(words, groups,
                                                   launch->dispatch_initiator);
}

uint32_t* iree_hal_amd_gpu_pm4_blit_emit(
    uint32_t* words, const iree_hal_amd_gpu_pm4_launch_t* launch,
    uint64_t argument_address, const uint32_t groups[3]) {
  const uint32_t size[3] = {64, 1, 1};
  const uint32_t partial[3] = {0, 0, 0};
  const iree_hal_amd_gpu_pm4_launch_inputs_t inputs = {
      .kernarg_pointer = argument_address,
  };
  words = iree_hal_amd_gpu_pm4_launch_emit(words, launch, size, partial, 0,
                                           &inputs);
  return iree_hal_amd_gpu_pm4_emit_dispatch_direct(words, groups,
                                                   launch->dispatch_initiator);
}

uint32_t* iree_hal_amd_gpu_pm4_control_program_emit(
    uint32_t* words, const iree_hal_amd_gpu_pm4_launch_t* launch,
    uint64_t argument_address) {
  const uint32_t one[3] = {1, 1, 1};
  const uint32_t partial[3] = {0, 0, 0};
  const iree_hal_amd_gpu_pm4_launch_inputs_t inputs = {
      .kernarg_pointer = argument_address,
  };
  words =
      iree_hal_amd_gpu_pm4_launch_emit(words, launch, one, partial, 0, &inputs);
  return iree_hal_amd_gpu_pm4_emit_dispatch_direct(words, one,
                                                   launch->dispatch_initiator);
}

uint32_t iree_hal_amd_gpu_pm4_fixup_packet_word_count(
    const iree_hal_amd_gpu_fixup_t* entries, uint32_t entry_count) {
  uint32_t word_count = entry_count;
  for (uint32_t i = 0; i < entry_count; ++i) {
    if (entries[i].target_offset & 3u) {
      return 0;
    }
    if (!i || entries[i].target_offset != entries[i - 1].target_offset + 4) {
      word_count += 4;
    }
  }
  return word_count;
}

uint32_t* iree_hal_amd_gpu_pm4_fixup_packets_emit(
    const iree_hal_amd_gpu_fixup_t* entries, uint32_t entry_count,
    const uint64_t* values, uint64_t target_address, uint32_t* words) {
  uint32_t payload[IREE_HAL_AMD_GPU_PM4_PACKET_FIXUP_CAPACITY];
  for (uint32_t first = 0; first < entry_count;) {
    uint32_t end = first + 1;
    while (end < entry_count &&
           entries[end].target_offset == entries[end - 1].target_offset + 4) {
      ++end;
    }
    for (uint32_t i = first; i < end; ++i) {
      const iree_hal_amd_gpu_fixup_t entry = entries[i];
      payload[i - first] =
          (uint32_t)((values[entry.source & 0xFFFFFFu] + entry.addend) >>
                     ((entry.source >> 24) & 63));
    }
    words = iree_hal_amd_gpu_pm4_emit_write(
        words, target_address + entries[first].target_offset, end - first,
        payload);
    first = end;
  }
  return words;
}

iree_hal_amd_gpu_pm4_program_update_t iree_hal_amd_gpu_pm4_program_update(
    const iree_hal_amd_gpu_program_t* program,
    const iree_hal_amd_gpu_program_instance_t* instance,
    uint16_t fixup_word_count, bool invariant_fixups,
    bool writes_private_data) {
  iree_hal_amd_gpu_pm4_program_update_t update = {0};
  if (!instance->initialized) {
    update.copy_length =
        instance->ordinal
            ? program->byte_length
            : program->fixup_offset + (uint64_t)program->fixup_count *
                                          sizeof(iree_hal_amd_gpu_fixup_t);
    update.shader_copy = update.copy_length > UINT64_C(0x03ffffff);
  }
  // A nonzero epoch means the instance's first repairs were accepted.
  if (!invariant_fixups || !instance->last_epoch) {
    update.fixup_word_count = fixup_word_count;
    update.shader_fixup_count = fixup_word_count ? 0 : program->fixup_count;
  }
  update.join_previous = instance->join_previous &&
                         (update.shader_fixup_count ||
                          update.fixup_word_count || writes_private_data);
  return update;
}

uint32_t iree_hal_amd_gpu_pm4_program_word_count(
    const iree_hal_amd_gpu_pm4_barrier_profile_t* profile,
    iree_hal_amd_gpu_pm4_program_update_t update) {
  uint32_t count = 8 + 4;  // Host input publication and resident IB entry.
  if (update.join_previous) {
    count += 2;
  }
  if (update.copy_length) {
    if (update.shader_copy) {
      count += 31 + 2 + 8;  // Shader copy, execution join, and visibility.
    } else {
      count += 7 + 7;  // CP-DMA copy and execution join.
      if (!update.fixup_word_count && !update.shader_fixup_count &&
          profile->command_processor_bypasses_l2) {
        count += 8;  // Publish copied commands to bypassing command fetch.
      }
    }
  }
  if (update.fixup_word_count) {
    count += update.fixup_word_count + 8;
  } else if (update.shader_fixup_count) {
    count += 31 + 2 + 8;
  }
  return count;
}

uint32_t* iree_hal_amd_gpu_pm4_program_emit(
    const iree_hal_amd_gpu_program_t* program,
    const iree_hal_amd_gpu_program_instance_t* instance,
    iree_hal_amd_gpu_pm4_program_block_t entry,
    const iree_hal_amd_gpu_pm4_barrier_profile_t* profile,
    uint64_t argument_address, uint64_t values_address,
    iree_hal_amd_gpu_pm4_program_arguments_t* arguments,
    iree_hal_amd_gpu_pm4_program_update_t update, const uint32_t* fixup_words,
    uint32_t padding, uint32_t* words) {
  const iree_hal_amd_gpu_pm4_program_pool_t* pool = iree_containerof(
      program->pool, iree_hal_amd_gpu_pm4_program_pool_t, storage);
  const uint32_t command_publication =
      profile->command_processor_bypasses_l2 ? profile->release : 0;
  iree_hal_amd_gpu_program_source_t source = {0};
  if (update.copy_length || update.shader_fixup_count) {
    source = iree_hal_amd_gpu_program_source(program);
  }
  if (update.shader_fixup_count) {
    arguments->fixup = (iree_hal_amd_gpu_fixup_arguments_t){
        .entries = source.fixups,
        .values = values_address,
        .target = instance->address,
        .entry_count = update.shader_fixup_count,
    };
  }
  if (update.join_previous) {
    words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
  }
  words = iree_hal_amd_gpu_pm4_emit_acquire(words, profile->acquire);
  if (update.copy_length) {
    const uint64_t length = update.copy_length;
    if (update.shader_copy) {
      arguments->copy = (iree_hal_amd_gpu_blit_arguments_t){
          .source = source.address,
          .target = instance->address,
          .length = length,
          .row_count = 1,
          .slice_count = 1,
          .groups_y = 1,
          .groups_z = 1,
      };
      const uint32_t groups[3] = {iree_hal_amd_gpu_blit_workgroup_count(length),
                                  1, 1};
      words = iree_hal_amd_gpu_pm4_blit_emit(
          words, &pool->blit,
          argument_address +
              offsetof(iree_hal_amd_gpu_pm4_program_arguments_t, copy),
          groups);
      words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
      // A shader-produced clone must reach bypassing CP clients before either
      // packet fixups overwrite it or command fetch reads the unpatched body.
      words = iree_hal_amd_gpu_pm4_emit_acquire(
          words, profile->shader |
                     (update.shader_fixup_count ? 0 : command_publication));
    } else {
      words = iree_hal_amd_gpu_pm4_emit_dma_copy(
          words, source.address, instance->address, (uint32_t)length);
      words = iree_hal_amd_gpu_pm4_emit_dma_flush(words);
      if (!update.fixup_word_count && !update.shader_fixup_count &&
          command_publication) {
        // CP-DMA writes through L2 even where command fetch bypasses it. An
        // immutable IB still needs publication after its cold native copy.
        words = iree_hal_amd_gpu_pm4_emit_acquire(words, command_publication);
      }
    }
  }
  if (update.fixup_word_count) {
    iree_memcpy_write_only(words, fixup_words,
                           update.fixup_word_count * sizeof(*words));
    words += update.fixup_word_count;
    words = iree_hal_amd_gpu_pm4_emit_acquire(
        words, profile->command_processor_bypasses_l2 ? profile->acquire
                                                      : profile->shader);
  } else if (update.shader_fixup_count) {
    words = iree_hal_amd_gpu_pm4_fixup_emit(
        words, &pool->fixup, argument_address, update.shader_fixup_count);
    words = iree_hal_amd_gpu_pm4_emit_compute_flush(words);
    words = iree_hal_amd_gpu_pm4_emit_acquire(
        words, profile->shader | command_publication);
  }
  if (padding) {
    words = iree_hal_amd_gpu_pm4_emit_nop(words, padding);
  }
  return iree_hal_amd_gpu_pm4_emit_indirect_buffer(
      words, instance->address + entry.offset, entry.word_count, pool->chain);
}
