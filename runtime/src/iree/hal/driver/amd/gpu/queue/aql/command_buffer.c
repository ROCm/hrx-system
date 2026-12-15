// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/queue/aql/command_buffer.h"

#include "iree/base/internal/arena.h"
#include "iree/base/internal/memory_copy.h"
#include "iree/hal/driver/amd/gpu/executable.h"
#include "iree/hal/driver/amd/gpu/queue/aql/barrier.h"
#include "iree/hal/driver/amd/gpu/queue/aql/transfer.h"
#include "iree/hal/driver/amd/gpu/queue/control_program.h"
#include "iree/hal/driver/amd/gpu/queue/pm4/commands.h"
#include "iree/hal/driver/amd/gpu/queue/recording.h"
#include "iree/hal/driver/amd/gpu/queue/timestamp.h"
#include "iree/hal/utils/resource_set.h"

// Ordinary grids in an interval are prepared together. A dependency bounds
// how early the next grid may be read, even across intervening direct work.
typedef enum iree_hal_amd_gpu_aql_grid_state_e {
  IREE_HAL_AMD_GPU_AQL_GRID_ENTRY,
  IREE_HAL_AMD_GPU_AQL_GRID_ACQUIRED,
  IREE_HAL_AMD_GPU_AQL_GRID_AFTER_DEPENDENCY,
} iree_hal_amd_gpu_aql_grid_state_t;

typedef struct iree_hal_amd_gpu_aql_command_buffer_t {
  // Public identity and external recording validation.
  iree_hal_command_buffer_t base;
  // Allocator for this object and recording-only metadata.
  iree_allocator_t host_allocator;
  // Device-owned placement and immutable descriptor kernels.
  iree_hal_amd_gpu_aql_program_pool_t* pool;
  // Independently retained native execution facts after sealing.
  iree_hal_amd_gpu_aql_command_program_t* program;
  // Append-only native bytes/private data/fixups, released after sealing.
  iree_hal_amd_gpu_recording_t recording;
  // Dense unique invocation values and aggregated binding requirements.
  iree_hal_amd_gpu_command_inputs_t inputs;
  // Allocated host block descriptor capacity, grown only while recording.
  uint32_t block_capacity;
  // Maximum packets per block from the family's native ring geometry.
  uint32_t maximum_packet_count;
  // Physical LDS capacity used at the public dispatch boundary.
  uint32_t maximum_group_segment_byte_length;
  // Adjacent explicit execution/cache barriers, combined before emission.
  uint32_t pending_barrier;
  // Packet count to finalize in the block descriptor or continuation ABI.
  uint32_t* span_count;
  // Byte offset of the current span in the packet stream.
  uint32_t span_offset;
  // Whether a grid needs a continuation or an initial argument acquire.
  iree_hal_amd_gpu_aql_grid_state_t grid_state;
  // Host payload header. Cooperative indirect targets name the desired
  // header in private arguments instead of their INVALID packet.
  uint32_t* last_header;
  // The last payload begins after all earlier payloads have completed, so its
  // release fence can cover their writes without an additional native packet.
  bool last_ordered;
  // GPU-mutated packet/state bytes and captured transfer payloads stay
  // resident.
  bool requires_resident_storage;
  // Posted clock destinations awaiting a native write drain.
  iree_hal_amd_gpu_timestamp_writes_t timestamps;
  // Command-data offset of the invocation-owned posted-write acknowledgement.
  uint32_t timestamp_scratch_offset;
  // Last clock carrier, extendible only while no native bytes follow it.
  iree_hal_amd_gpu_aql_packet_t* timestamp_tail;
  // Optional single-XCC predicate whose span grows with the carrier body.
  uint32_t* timestamp_predicate;
  // End of the last clock's native packet in recording command coordinates.
  uint32_t timestamp_command_end;
  // End of the last clock's native body in recording command-data coordinates.
  uint32_t timestamp_data_end;
  // First failed mutation, preventing partial native programs from sealing.
  iree_status_t recording_status;
  // Blocks backing optional direct-resource retention.
  iree_arena_block_pool_t resource_blocks;
  // Retained direct resources, or NULL for UNRETAINED recordings.
  iree_hal_resource_set_t* resources;
} iree_hal_amd_gpu_aql_command_buffer_t;

static const iree_hal_command_buffer_vtable_t
    iree_hal_amd_gpu_aql_command_buffer_vtable;

void iree_hal_amd_gpu_aql_command_program_retain(
    iree_hal_amd_gpu_aql_command_program_t* program) {
  if (program) {
    iree_atomic_ref_count_inc(&program->ref_count);
  }
}

void iree_hal_amd_gpu_aql_command_program_release(
    iree_hal_amd_gpu_aql_command_program_t* program) {
  if (!program) {
    return;
  }
  if (iree_atomic_ref_count_dec(&program->ref_count) != 1) {
    return;
  }
  const iree_allocator_t host_allocator = program->host_allocator;
  iree_hal_amd_gpu_profile_commands_release(program->profile);
  iree_hal_amd_gpu_program_range_release(&program->constants);
  iree_hal_amd_gpu_program_deinitialize(&program->resident);
  iree_allocator_free(host_allocator, program->blocks);
  iree_allocator_free(host_allocator, program->host_template);
  iree_allocator_free(host_allocator, program);
}

static void iree_hal_amd_gpu_aql_command_buffer_destroy(
    iree_hal_command_buffer_t* base) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  const iree_allocator_t host_allocator = buffer->host_allocator;
  iree_hal_amd_gpu_aql_command_program_t* program = buffer->program;
  // Cold clone growth retains only native program facts. Public invocation
  // retirement releases direct resources independently of that allocation.
  iree_status_free(buffer->recording_status);
  iree_hal_amd_gpu_timestamp_writes_deinitialize(host_allocator,
                                                 &buffer->timestamps);
  iree_hal_amd_gpu_recording_deinitialize(&buffer->recording);
  iree_hal_amd_gpu_command_inputs_deinitialize(&buffer->inputs);
  iree_hal_resource_set_free(buffer->resources);
  iree_arena_block_pool_deinitialize(&buffer->resource_blocks);
  iree_allocator_free(host_allocator, buffer);
  iree_hal_amd_gpu_aql_command_program_release(program);
}

iree_status_t iree_hal_amd_gpu_aql_command_buffer_create(
    const iree_hal_queue_family_t* family,
    iree_hal_amd_gpu_aql_program_pool_t* pool,
    iree_hal_command_buffer_mode_t mode, iree_hal_command_category_t categories,
    iree_host_size_t binding_capacity, uint32_t maximum_packet_count,
    uint32_t maximum_group_segment_byte_length, iree_allocator_t host_allocator,
    iree_hal_command_buffer_t** out_buffer) {
  *out_buffer = NULL;
  if (binding_capacity >= UINT32_MAX) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "resident binding table exceeds its index space");
  }
  iree_host_size_t size = 0, requirements_offset = 0, validation_offset = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      sizeof(iree_hal_amd_gpu_aql_command_buffer_t), &size,
      IREE_STRUCT_FIELD(binding_capacity + 1,
                        iree_hal_amd_gpu_binding_requirement_t,
                        &requirements_offset),
      IREE_STRUCT_FIELD(
          iree_hal_command_buffer_validation_state_size(mode, binding_capacity),
          uint8_t, &validation_offset)));
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, size, (void**)&buffer));
  iree_hal_command_buffer_initialize(
      family, mode, categories, binding_capacity,
      (uint8_t*)buffer + validation_offset,
      &iree_hal_amd_gpu_aql_command_buffer_vtable, &buffer->base);
  buffer->host_allocator = host_allocator;
  buffer->pool = pool;
  buffer->maximum_packet_count = maximum_packet_count;
  buffer->maximum_group_segment_byte_length = maximum_group_segment_byte_length;
  iree_hal_amd_gpu_recording_initialize(host_allocator, &buffer->recording);
  iree_hal_amd_gpu_command_inputs_initialize(
      &buffer->base, 1, NULL, (void*)((uint8_t*)buffer + requirements_offset),
      host_allocator, &buffer->inputs);
  iree_arena_block_pool_initialize(4096, host_allocator,
                                   &buffer->resource_blocks);
  iree_status_t status = iree_allocator_malloc(
      host_allocator, sizeof(*buffer->program), (void**)&buffer->program);
  if (iree_status_is_ok(status)) {
    buffer->program->host_allocator = host_allocator;
    iree_atomic_ref_count_init(&buffer->program->ref_count);
  }
  if (iree_status_is_ok(status) &&
      iree_any_bit_set(
          mode, IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_PROFILE_METADATA |
                    IREE_HAL_COMMAND_BUFFER_MODE_RETAIN_DISPATCH_METADATA)) {
    iree_hal_profile_command_buffer_record_t record =
        iree_hal_profile_command_buffer_record_default();
    record.command_buffer_id =
        iree_hal_command_buffer_profile_id(&buffer->base);
    record.mode = mode;
    record.command_categories = categories;
    record.queue_family_ordinal = family->ordinal;
    record.physical_device_ordinal = 0;
    status = iree_hal_amd_gpu_profile_commands_create(
        &record, host_allocator, &buffer->program->profile);
  }
  if (iree_status_is_ok(status) &&
      !(mode & IREE_HAL_COMMAND_BUFFER_MODE_UNRETAINED)) {
    status = iree_hal_resource_set_allocate(&buffer->resource_blocks,
                                            &buffer->resources);
  }
  if (iree_status_is_ok(status)) {
    buffer->inputs.resources = buffer->resources;
    *out_buffer = &buffer->base;
  } else {
    iree_hal_command_buffer_release(&buffer->base);
  }
  return status;
}

iree_hal_amd_gpu_aql_command_program_t*
iree_hal_amd_gpu_aql_command_buffer_program(iree_hal_command_buffer_t* base) {
  return ((iree_hal_amd_gpu_aql_command_buffer_t*)base)->program;
}

// Close each span once, before a block reallocation can move its descriptor.
static void iree_hal_amd_gpu_aql_command_end_span(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer) {
  if (buffer->span_count) {
    *buffer->span_count =
        (buffer->recording.commands.length - buffer->span_offset) / 64;
  }
  buffer->span_offset = buffer->recording.commands.length;
}

// Starts a native block before its operation records ABI bytes or relocations.
// Producer/user pairs remain together; publication consumes these exact ranges.
static iree_status_t iree_hal_amd_gpu_aql_command_reserve_block(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint32_t count) {
  iree_hal_amd_gpu_aql_command_program_t* program = buffer->program;
  if (!program->block_count ||
      program->blocks[program->block_count - 1].packet_count + count >
          buffer->maximum_packet_count) {
    iree_hal_amd_gpu_aql_command_end_span(buffer);
    if (program->block_count == buffer->block_capacity) {
      const uint32_t capacity = iree_max(buffer->block_capacity * 2, 4u);
      IREE_RETURN_IF_ERROR(iree_allocator_realloc(
          buffer->host_allocator, capacity * sizeof(*program->blocks),
          (void**)&program->blocks));
      buffer->block_capacity = capacity;
    }
    program->blocks[program->block_count++] =
        (iree_hal_amd_gpu_aql_program_block_t){
            .offset = buffer->recording.commands.length,
            .dispatches = {.first = program->dispatch_count},
            .data = {.offset = buffer->recording.data.length},
            .fixups = {.first = iree_hal_amd_gpu_recording_fixup_count(
                           &buffer->recording)},
        };
    buffer->span_count = &program->blocks[program->block_count - 1].entry_count;
    // The block prelude already orders and acquires all preceding work.
    buffer->grid_state = IREE_HAL_AMD_GPU_AQL_GRID_ENTRY;
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_packets(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint32_t count,
    uint32_t* out_offset, iree_hal_amd_gpu_aql_packet_t** out_packets) {
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_aql_command_reserve_block(buffer, count));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_commands(
      &buffer->recording, count * 64, 64, out_offset, (void**)out_packets));
  buffer->program->blocks[buffer->program->block_count - 1].packet_count +=
      count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_flush_barrier(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer) {
  if (!buffer->pending_barrier) {
    return iree_ok_status();
  }
  uint32_t offset = 0;
  iree_hal_amd_gpu_aql_packet_t* packet = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_aql_command_packets(buffer, 1, &offset, &packet));
  *packet = iree_hal_amd_gpu_aql_packet_barrier(
      IREE_HAL_AMD_GPU_AQL_HEADER_BARRIER_AND | buffer->pending_barrier, 0,
      NULL, 0);
  buffer->pending_barrier = 0;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_record_status(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, iree_status_t status) {
  if (!iree_status_is_ok(status) &&
      iree_status_is_ok(buffer->recording_status)) {
    buffer->recording_status = iree_status_clone(status);
  }
  return status;
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_begin(
    iree_hal_command_buffer_t* base) {
  return iree_ok_status();
}

// A format-1 carrier issues on the same MEC as clock captures. Confirming this
// private write drains earlier MEC writes without relying on a firmware
// completion signal to do so. Only an authored payload dependency may add a
// shader join; terminal chunk completion already supplies its own join.
static iree_status_t iree_hal_amd_gpu_aql_command_drain_timestamps(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint32_t header) {
  if (!buffer->timestamps.count) {
    return iree_ok_status();
  }
  const uint32_t xcc_count =
      buffer->pool->storage.context->target_info.topology.xcc_count;
  // Appending at the exact same native position avoids a second carrier when
  // capture is immediately followed by its delivery boundary. Moving an
  // acknowledgement across intervening work would serialize that work.
  const bool append =
      buffer->timestamp_tail &&
      buffer->timestamp_command_end == buffer->recording.commands.length &&
      buffer->timestamp_data_end == buffer->recording.command_data.length;
  const uint32_t predicate_words = !append && xcc_count > 1 ? 2 : 0;
  if (!append) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_reserve_block(buffer, 1));
  }
  uint32_t data_offset = 0;
  uint32_t* words = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_command_data(
      &buffer->recording, (predicate_words + 5) * 4, &data_offset,
      (void**)&words));
  uint32_t* cursor =
      append ? words
             : iree_hal_amd_gpu_aql_emit_single_executor(words, xcc_count, 5);
  const uint32_t value = 0;
  iree_hal_amd_gpu_pm4_emit_write(cursor, 0, 1, &value);
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_fixup(
      &buffer->recording, data_offset + 4 * (predicate_words + 2), 0,
      buffer->timestamp_scratch_offset, 0,
      IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_COMMAND_DATA |
          IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_COMMAND_DATA |
          IREE_HAL_AMD_GPU_RECORDING_FIXUP_WIDE));
  if (append) {
    buffer->timestamp_tail->words[4] += 5;
    if (buffer->timestamp_predicate) {
      *buffer->timestamp_predicate += 5;
    }
  } else {
    uint32_t packet_offset = 0;
    iree_hal_amd_gpu_aql_packet_t* packet = NULL;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_packets(
        buffer, 1, &packet_offset, &packet));
    *packet = iree_hal_amd_gpu_aql_packet_indirect_buffer(
        header, 0, predicate_words + 5, 0);
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_fixup(
        &buffer->recording, packet_offset + 8, 0, data_offset, 0,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_COMMAND_DATA |
            IREE_HAL_AMD_GPU_RECORDING_FIXUP_WIDE));
    buffer->last_ordered = (header & IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED) != 0;
    buffer->last_header = &packet->words[0];
  }
  buffer->timestamp_tail = NULL;
  buffer->timestamps.count = 0;
  return iree_ok_status();
}

// Direct dispatches with immutable address inputs have immutable argument
// bytes. Resolve argument and packet relocations once while sealing. Profiling
// writes invocation-specific completion operands into native slots.
static iree_status_t iree_hal_amd_gpu_aql_command_write_constants(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint8_t* commands) {
  const uint32_t data_offset =
      iree_hal_amd_gpu_recording_data_offset(&buffer->recording);
  const uint32_t fixup_count =
      iree_hal_amd_gpu_recording_fixup_count(&buffer->recording);
  const iree_host_size_t fixup_offset =
      iree_host_align(data_offset + buffer->recording.data.length, 16);
  iree_host_size_t values_offset = 0;
  iree_host_size_t allocation_size = 0;
  if (!iree_host_size_checked_mul_add(fixup_offset, fixup_count,
                                      sizeof(iree_hal_amd_gpu_fixup_t),
                                      &values_offset) ||
      !iree_host_size_checked_mul_add(values_offset,
                                      buffer->program->value_count,
                                      sizeof(uint64_t), &allocation_size)) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "immutable argument preparation size overflows");
  }
  uint8_t* preparation = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      buffer->host_allocator, allocation_size, (void**)&preparation));
  iree_byte_span_t contents;
  uint64_t address = 0;
  iree_status_t status = iree_hal_amd_gpu_program_range_allocate(
      &buffer->pool->storage.constants, buffer->recording.data.length,
      buffer->recording.alignment, &buffer->program->constants, &contents,
      &address);
  if (iree_status_is_ok(status)) {
    iree_hal_amd_gpu_fixup_t* fixups = (void*)(preparation + fixup_offset);
    uint64_t* values = (void*)(preparation + values_offset);
    iree_hal_amd_gpu_recording_write(&buffer->recording, preparation, 0,
                                     fixups);
    // Only ABI data occupies native storage. The fixed-address predicate
    // excludes queue images, cooperative state, and invocation table bindings.
    values[0] = address - data_offset;
    status = iree_hal_amd_gpu_command_inputs_write(&buffer->inputs, NULL, 0, 0,
                                                   values + 1);
    if (iree_status_is_ok(status)) {
      iree_hal_amd_gpu_fixup_apply(fixups, fixup_count, values, preparation);
      memcpy(commands, preparation, buffer->recording.commands.length);
      iree_memcpy_write_only(contents.data, preparation + data_offset,
                             buffer->recording.data.length);
      status =
          iree_hal_amd_gpu_program_range_publish(&buffer->program->constants);
    }
  }
  iree_allocator_free(buffer->host_allocator, preparation);
  return status;
}

static iree_status_t iree_hal_amd_gpu_aql_command_end(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer) {
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_aql_command_drain_timestamps(buffer, 0));
  // Native completion joins each chunk. A trailing execution-only dependency
  // needs no separate packet before that boundary.
  if (buffer->pending_barrier == IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED) {
    buffer->pending_barrier = 0;
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_flush_barrier(buffer));
  iree_hal_amd_gpu_aql_command_end_span(buffer);
  uint64_t length = iree_align_uint64(buffer->recording.commands.length,
                                      buffer->recording.alignment) +
                    buffer->recording.data.length;
  if (buffer->recording.command_data.length) {
    length =
        iree_align_uint64(length, 4) + buffer->recording.command_data.length;
  }
  if (length > UINT32_MAX - 15) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "command/data placement exceeds 4 GiB");
  }
  buffer->program->value_count = 1 + buffer->inputs.count;
  if (length) {
    const uint32_t fixup_count =
        iree_hal_amd_gpu_recording_fixup_count(&buffer->recording);
    for (uint32_t i = 0; i < buffer->program->block_count; ++i) {
      iree_hal_amd_gpu_aql_program_block_t* block = &buffer->program->blocks[i];
      const bool terminal = i + 1 == buffer->program->block_count;
      block->data.length =
          (terminal ? buffer->recording.data.length
                    : buffer->program->blocks[i + 1].data.offset) -
          block->data.offset;
      block->fixups.count =
          (terminal ? fixup_count
                    : buffer->program->blocks[i + 1].fixups.first) -
          block->fixups.first;
    }
    // Preparation follows native ring chunks, independently of recording size.
    // Reusable immutable direct sequences amortize resident arguments; mutable
    // invocations publish each chunk's ABI through the argument pool.
    const bool direct = buffer->recording.commands.length / 64 ==
                        buffer->program->dispatch_count;
    const bool constants =
        direct &&
        !(buffer->base.mode & IREE_HAL_COMMAND_BUFFER_MODE_ONE_SHOT) &&
        iree_hal_amd_gpu_command_inputs_are_fixed_addresses(&buffer->inputs) &&
        buffer->recording.data.length &&
        (buffer->pool->storage.resident.host_access &
         AMDF_MEMORY_MAP_FLAG_WRITE);
    if (!buffer->requires_resident_storage &&
        (!buffer->recording.command_data.length ||
         (buffer->program->block_count == 1 &&
          buffer->recording.command_data.length <=
              IREE_HAL_AMD_GPU_AQL_INDIRECT_COMMAND_BYTE_STRIDE))) {
      const uint32_t template_length =
          constants ? buffer->recording.commands.length : (uint32_t)length;
      const uint32_t template_fixup_count = constants ? 0 : fixup_count;
      const uint32_t fixup_offset = iree_host_align(template_length, 16);
      iree_host_size_t allocation_size = 0;
      iree_host_size_t preparation_size =
          buffer->recording.command_data.length ? template_length : 0;
      if (!iree_host_size_checked_add(sizeof(*buffer->program->host_template),
                                      fixup_offset, &allocation_size) ||
          !iree_host_size_checked_mul_add(allocation_size, template_fixup_count,
                                          sizeof(iree_hal_amd_gpu_fixup_t),
                                          &allocation_size)) {
        return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                "CPU command preparation size overflows");
      }
      if (!constants) {
        for (uint32_t i = 0; i < buffer->program->block_count; ++i) {
          const iree_hal_amd_gpu_aql_program_block_t block =
              buffer->program->blocks[i];
          const iree_host_size_t block_length =
              iree_host_align((iree_host_size_t)block.packet_count * 64,
                              buffer->recording.alignment) +
              (block.data.offset & (buffer->recording.alignment - 1)) +
              block.data.length;
          preparation_size = iree_max(preparation_size, block_length);
        }
      }
      IREE_RETURN_IF_ERROR(
          iree_allocator_malloc(buffer->host_allocator, allocation_size,
                                (void**)&buffer->program->host_template));
      *buffer->program->host_template = (iree_hal_amd_gpu_aql_host_template_t){
          .preparation_byte_length = preparation_size,
          .byte_length = template_length,
          .data_offset = constants ? template_length
                                   : iree_hal_amd_gpu_recording_data_offset(
                                         &buffer->recording),
          .command_data_offset =
              constants ? template_length
                        : iree_hal_amd_gpu_recording_command_data_offset(
                              &buffer->recording),
          .alignment = buffer->recording.alignment,
          .fixup_count = template_fixup_count,
          .fixup_offset = fixup_offset,
      };
      uint8_t* contents = (void*)(buffer->program->host_template + 1);
      if (constants) {
        IREE_RETURN_IF_ERROR(
            iree_hal_amd_gpu_aql_command_write_constants(buffer, contents));
      } else {
        iree_hal_amd_gpu_recording_write(&buffer->recording, contents,
                                         buffer->program->value_count,
                                         (void*)(contents + fixup_offset));
        buffer->program->value_count +=
            buffer->recording.command_data.length != 0;
        iree_hal_amd_gpu_fixup_t* fixups = (void*)(contents + fixup_offset);
        const uint32_t data_offset =
            buffer->program->host_template->data_offset;
        for (uint32_t i = 0; i < buffer->program->block_count; ++i) {
          const iree_hal_amd_gpu_aql_program_block_t block =
              buffer->program->blocks[i];
          const uint32_t local_data_offset = iree_host_align(
              block.packet_count * 64, buffer->recording.alignment);
          const uint32_t leading =
              block.data.offset & (buffer->recording.alignment - 1);
          for (uint32_t j = 0; j < block.fixups.count; ++j) {
            iree_hal_amd_gpu_fixup_t* fixup = &fixups[block.fixups.first + j];
            fixup->target_offset = fixup->target_offset >= data_offset
                                       ? fixup->target_offset - data_offset -
                                             block.data.offset +
                                             local_data_offset + leading
                                       : fixup->target_offset - block.offset;
          }
        }
      }
      // Each independently prepared block publishes new ABI bytes.
      // Dispatch-only blocks use bulk packet publication and therefore carry
      // their acquire in the sealed first header, even when another block
      // contains a barrier.
      for (uint32_t i = 0; i < buffer->program->block_count; ++i) {
        const iree_hal_amd_gpu_aql_program_block_t block =
            buffer->program->blocks[i];
        if (block.packet_count == block.dispatches.count) {
          iree_hal_amd_gpu_aql_packet_t* packet =
              (void*)(contents + block.offset);
          packet->words[0] = (packet->words[0] & ~(3u << 9)) |
                             IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM |
                             IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED;
        }
      }
    } else {
      iree_hal_amd_gpu_program_t* program = &buffer->program->resident;
      IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_program_initialize(
          &buffer->pool->storage, buffer->recording.alignment, (uint32_t)length,
          fixup_count, program));
      iree_hal_amd_gpu_recording_write(
          &buffer->recording, program->contents.data, 0,
          (void*)(program->contents.data + program->fixup_offset));
      IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_program_seal(program));
    }
  }
  iree_hal_amd_gpu_command_inputs_seal(&buffer->inputs);
  if (buffer->resources) {
    iree_hal_resource_set_freeze(buffer->resources);
  }
  iree_hal_amd_gpu_recording_deinitialize(&buffer->recording);
  iree_hal_amd_gpu_timestamp_writes_deinitialize(buffer->host_allocator,
                                                 &buffer->timestamps);
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_end(
    iree_hal_command_buffer_t* base) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer, iree_hal_amd_gpu_aql_command_end(buffer));
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_barrier(
    iree_hal_command_buffer_t* base, const iree_hal_barrier_t* barrier) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  const iree_hal_amd_gpu_barrier_scopes_t scopes =
      iree_hal_amd_gpu_barrier_scopes(barrier);
  uint32_t prepared =
      iree_hal_amd_gpu_aql_barrier_encode(barrier->source_stage_mask, scopes);
  if (iree_hal_amd_gpu_timestamp_writes_overlap(&buffer->timestamps, barrier)) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_record_status(
        buffer, iree_hal_amd_gpu_aql_command_drain_timestamps(
                    buffer, prepared & IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED)));
  }
  if (iree_hal_amd_gpu_barrier_orders_grids(barrier->target_stage_mask,
                                            scopes)) {
    buffer->grid_state = IREE_HAL_AMD_GPU_AQL_GRID_AFTER_DEPENDENCY;
  }
  const uint32_t release_mask = 3u << 11;
  if (buffer->last_ordered) {
    // This is a host template, not the hardware ring. A dominating payload
    // releases all prior writes; unordered cohorts keep a standalone barrier.
    const uint32_t previous = *buffer->last_header;
    *buffer->last_header =
        (previous & ~release_mask) |
        iree_max(previous & release_mask, prepared & release_mask);
    prepared &= ~release_mask;
  }
  buffer->pending_barrier =
      iree_hal_amd_gpu_aql_barrier_join(buffer->pending_barrier, prepared);
  ++buffer->program->operation_count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_pointer(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint32_t offset,
    uint32_t value, uint64_t addend,
    iree_hal_amd_gpu_recording_fixup_flags_t flags) {
  return iree_hal_amd_gpu_recording_fixup(
      &buffer->recording, offset, value, addend, 0,
      flags | IREE_HAL_AMD_GPU_RECORDING_FIXUP_WIDE);
}

// A producer release that could not fold into a dominating payload needs its
// own barrier. Other effects become part of the next complete payload header.
static iree_status_t iree_hal_amd_gpu_aql_command_header(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint32_t* out_header) {
  uint32_t header = buffer->pending_barrier;
  if (header & (3u << 11)) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_flush_barrier(buffer));
    header = IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED;
  }
  buffer->pending_barrier = 0;
  *out_header = header;
  return iree_ok_status();
}

// The preceding span sets the ring coordinates and publishes this packet
// last in its sequence. The next span stays gated until all grids are ready.
static iree_status_t iree_hal_amd_gpu_aql_command_continue(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer, uint32_t header) {
  const bool profiling = buffer->program->profile != NULL;
  iree_hal_amd_gpu_aql_materialize_arguments_t* arguments;
  uint32_t argument_offset = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_data(
      &buffer->recording,
      profiling ? sizeof(iree_hal_amd_gpu_aql_materialize_profile_arguments_t)
                : sizeof(*arguments),
      8, &argument_offset, (void**)&arguments));
  iree_hal_amd_gpu_aql_packet_t* packet;
  uint32_t offset = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_aql_command_packets(buffer, 1, &offset, &packet));
  *packet = iree_hal_amd_gpu_aql_materialize_packet(
      profiling ? buffer->pool->materialize_profile : buffer->pool->materialize,
      0,
      IREE_HAL_AMD_GPU_AQL_TEMPLATE_CONTINUATION |
          iree_hal_amd_gpu_aql_barrier_join(
              header, IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
                          IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_AGENT));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
      buffer, offset + 40, 0, argument_offset,
      IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_DATA));
  iree_hal_amd_gpu_aql_command_end_span(buffer);
  buffer->span_count = &arguments->packet_count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_dispatch(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer,
    iree_hal_executable_t* executable, iree_hal_executable_function_t token,
    iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    iree_hal_buffer_ref_list_t bindings, iree_hal_dispatch_flags_t flags) {
  const iree_hal_amd_gpu_aql_function_t* function = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_executable_lookup_aql_for_queue(
      executable, token, 0, &function));
  iree_hal_amd_gpu_dispatch_geometry_t geometry;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_dispatch_prepare(
      function, buffer->maximum_group_segment_byte_length, config, constants,
      bindings.count, flags, &geometry));
  const bool indirect =
      iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_INDIRECT_PARAMETERS);
  const bool cooperative = (flags & IREE_HAL_DISPATCH_FLAG_COOPERATIVE) != 0;
  if (cooperative) {
    IREE_RETURN_IF_ERROR(
        iree_hal_amd_gpu_executable_validate_cooperative_dispatch(
            executable, token, &geometry, flags));
    buffer->program->required_features |=
        IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
  }
  const bool external_arguments =
      iree_hal_dispatch_uses_indirect_arguments(flags);
  if (!indirect &&
      (!geometry.workgroup_count[0] || !geometry.workgroup_count[1] ||
       !geometry.workgroup_count[2])) {
    return iree_ok_status();
  }
  if (buffer->resources) {
    IREE_RETURN_IF_ERROR(
        iree_hal_resource_set_insert(buffer->resources, 1, &executable));
  }
  uint32_t header = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_header(buffer, &header));
  const bool ordinary = indirect && !cooperative;
  // Reserve the pair together. Rollover can satisfy the dependency itself.
  const bool continuation =
      ordinary &&
      buffer->grid_state == IREE_HAL_AMD_GPU_AQL_GRID_AFTER_DEPENDENCY;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_reserve_block(
      buffer, cooperative || continuation ? 2 : 1));
  if (ordinary &&
      buffer->grid_state == IREE_HAL_AMD_GPU_AQL_GRID_AFTER_DEPENDENCY) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_continue(buffer, header));
    header = IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED;
  }
  uint32_t grid_value = 0;
  if (cooperative) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_cooperative_state(
        &buffer->inputs, &grid_value));
    header = iree_hal_amd_gpu_aql_barrier_join(
        header, IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED |
                    IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_SYSTEM);
  }
  if (ordinary && buffer->grid_state != IREE_HAL_AMD_GPU_AQL_GRID_ACQUIRED) {
    header = iree_hal_amd_gpu_aql_barrier_join(
        header, IREE_HAL_AMD_GPU_AQL_HEADER_ACQUIRE_AGENT);
    buffer->grid_state = IREE_HAL_AMD_GPU_AQL_GRID_ACQUIRED;
  }
  const iree_hal_amd_gpu_kernarg_layout_t* layout = function->base.kernarg;
  uint32_t argument_offset = 0;
  if (!external_arguments && layout->byte_length) {
    void* arguments = NULL;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_data(
        &buffer->recording, layout->byte_length, layout->alignment,
        &argument_offset, &arguments));
    iree_hal_amd_gpu_dispatch_emplace_arguments(
        &function->base, &geometry, constants, NULL, flags, arguments);
    if (cooperative && (layout->requirements &
                        IREE_HAL_AMD_GPU_KERNARG_REQUIREMENT_GRID_SYNC)) {
      IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
          buffer, argument_offset + layout->grid_sync_offset, grid_value, 0,
          IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA));
    }
  }
  uint32_t argument_value = 0;
  uint64_t argument_addend = argument_offset;
  if (external_arguments) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_binding(
        &buffer->inputs, bindings.values[0], 1, layout->byte_length,
        layout->alignment, false, &argument_value));
    argument_addend = bindings.values[0].offset;
  } else {
    const uint16_t* offsets =
        iree_hal_amd_gpu_kernarg_layout_binding_offsets(layout);
    iree_status_t status = iree_ok_status();
    for (iree_host_size_t i = 0;
         i < bindings.count && iree_status_is_ok(status); ++i) {
      uint32_t value = 0;
      status = iree_hal_amd_gpu_command_inputs_add_binding(
          &buffer->inputs, bindings.values[i], 1, 0, 1, false, &value);
      if (iree_status_is_ok(status)) {
        status = iree_hal_amd_gpu_aql_command_pointer(
            buffer, argument_offset + offsets[i], value,
            bindings.values[i].offset,
            IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA);
      }
    }
    IREE_RETURN_IF_ERROR(status);
  }
  uint32_t offset = 0;
  iree_hal_amd_gpu_aql_packet_t* packets = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_packets(
      buffer, cooperative ? 2 : 1, &offset, &packets));
  if (cooperative && !indirect) {
    const uint32_t xcc_count =
        buffer->pool->storage.context->target_info.topology.xcc_count;
    const uint32_t predicate_words = xcc_count > 1 ? 2 : 0;
    const iree_hal_amd_gpu_grid_sync_t grid =
        iree_hal_amd_gpu_dispatch_grid_sync(&geometry, flags);
    uint32_t command_offset = 0;
    uint32_t* commands = NULL;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_command_data(
        &buffer->recording, sizeof(grid) + (4 + predicate_words) * 4,
        &command_offset, (void**)&commands));
    // The ordered reset waits for the preceding user grid. Its system release
    // and the following user's acquire cover the separately owned state.
    packets[0] = iree_hal_amd_gpu_aql_grid_sync_write_packet(
        xcc_count, 0, &grid, 0, commands);
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, command_offset + (predicate_words + 2) * 4, grid_value, 0,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_COMMAND_DATA));
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, offset + 8, 0, command_offset,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_COMMAND_DATA));
    buffer->program->has_control = true;
  }
  const uint32_t target_offset = offset + cooperative * 64;
  iree_hal_amd_gpu_aql_packet_t* target = packets + cooperative;
  *target = iree_hal_amd_gpu_aql_dispatch_packet(function, &geometry, header, 0,
                                                 0, flags);
  // A batch may contain unordered launches. Only a dominating dispatch
  // header can carry the entire cohort's subsequent release.
  buffer->last_ordered =
      !buffer->last_header ||
      (target->words[0] & IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED) != 0;
  buffer->last_header = &target->words[0];
  const iree_hal_amd_gpu_recording_fixup_flags_t argument_flags =
      external_arguments ? 0 : IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_DATA;
  if (layout->byte_length) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, target_offset + 40, argument_value, argument_addend,
        argument_flags));
  }
  const uint64_t* images =
      iree_hal_amd_gpu_executable_queue_image_addresses(executable);
  if (images) {
    uint32_t value = 0;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_image(
        &buffer->inputs, images, &value));
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, target_offset + 32, value, function->kernel_object - images[0],
        0));
  }
  uint32_t counts_value = 0;
  if (indirect) {
    const uint32_t parameter_length =
        (uint32_t)iree_hal_dispatch_indirect_parameters_required_byte_length(
            flags);
    const uint32_t parameter_alignment =
        (uint32_t)iree_hal_dispatch_indirect_parameters_required_alignment(
            flags);
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_binding(
        &buffer->inputs, config.workgroup_count_ref, 1, parameter_length,
        parameter_alignment, false, &counts_value));
    buffer->requires_resident_storage = true;
  }
  if (ordinary) {
    target->words[0] |= IREE_HAL_AMD_GPU_AQL_TEMPLATE_GRID;
    iree_hal_amd_gpu_aql_indirect_count_offsets(layout, flags,
                                                &target->words[3]);
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, target_offset + 48, counts_value,
        config.workgroup_count_ref.offset, 0));
  } else if (indirect) {
    // The queue owns one cooperative state block. Only the ordered reset
    // immediately preceding this launch can update it.
    uint32_t patch_offset = 0;
    iree_hal_amd_gpu_aql_indirect_arguments_t* patch = NULL;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_data(
        &buffer->recording, sizeof(*patch), 8, &patch_offset, (void**)&patch));
    iree_hal_amd_gpu_aql_indirect_prepare(layout, &geometry, flags, 0, 0, 0, 0,
                                          target->words[0], patch);
    buffer->last_header = &patch->header;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer,
        patch_offset +
            offsetof(iree_hal_amd_gpu_aql_indirect_arguments_t, counts),
        counts_value, config.workgroup_count_ref.offset,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA));
    if (!external_arguments && layout->indirect_copy_count) {
      IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
          buffer,
          patch_offset +
              offsetof(iree_hal_amd_gpu_aql_indirect_arguments_t, arguments),
          argument_value, argument_addend,
          IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA | argument_flags));
    }
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer,
        patch_offset +
            offsetof(iree_hal_amd_gpu_aql_indirect_arguments_t, grid_sync),
        grid_value, 0, IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA));
    packets[0] =
        iree_hal_amd_gpu_aql_indirect_packet(buffer->pool->indirect, 0);
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, offset + 40, 0, patch_offset,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_DATA));
    target->words[0] = IREE_HAL_AMD_GPU_AQL_HEADER_INVALID;
  }
  iree_hal_amd_gpu_aql_program_block_t* block =
      &buffer->program->blocks[buffer->program->block_count - 1];
  if (buffer->program->profile) {
    iree_hal_amd_gpu_profile_dispatch_t capture;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_executable_profile_dispatch(
        executable, token, &geometry, flags, &capture));
    capture.event.flags |= IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
    capture.event.command_buffer_id =
        iree_hal_command_buffer_profile_id(&buffer->base);
    capture.event.command_index = buffer->program->operation_count;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_profile_commands_append(
        buffer->program->profile, capture));
    // Private template operand, replaced before a native header is published.
    target->words[14] = block->dispatches.count + 1;
  }
  ++block->dispatches.count;
  if (cooperative) {
    buffer->pending_barrier |= IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED;
  }
  ++buffer->program->dispatch_count;
  ++buffer->program->operation_count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_dispatch(
    iree_hal_command_buffer_t* base, iree_hal_executable_t* executable,
    iree_hal_executable_function_t token, iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, iree_hal_buffer_ref_list_t bindings,
    iree_hal_dispatch_flags_t flags) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer,
      iree_hal_amd_gpu_aql_command_dispatch(buffer, executable, token, config,
                                            constants, bindings, flags));
}

static iree_status_t iree_hal_amd_gpu_aql_command_blit(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer,
    iree_hal_transfer_operation_type_t type, iree_hal_buffer_ref_t source,
    iree_hal_buffer_ref_t target, uint32_t source_value, uint32_t target_value,
    uint32_t update_offset, uint32_t pattern,
    const iree_hal_amd_gpu_blit_arguments_t* prepared, bool dynamic_length,
    uint32_t header) {
  const bool copy = type == IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
  const bool update = type == IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_reserve_block(buffer, 1));
  uint32_t argument_offset = 0;
  iree_hal_amd_gpu_blit_arguments_t* arguments = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_recording_data(&buffer->recording, sizeof(*arguments), 8,
                                      &argument_offset, (void**)&arguments));
  *arguments = *prepared;
  arguments->source = 0;
  arguments->target = 0;
  arguments->pattern = pattern;
  arguments->fill = !copy && !update;
  if (copy || update) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, argument_offset, source_value,
        (update ? update_offset : source.offset) + prepared->source,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA |
            (update ? IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_DATA : 0)));
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
      buffer, argument_offset + 8, target_value,
      target.offset + prepared->target,
      IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA));
  if (dynamic_length) {
    uint32_t value = 0;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_length(
        &buffer->inputs, target.buffer_slot, &value));
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, argument_offset + 16, value, 0 - target.offset,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA));
  }
  uint32_t offset = 0;
  iree_hal_amd_gpu_aql_packet_t* packet = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_aql_command_packets(buffer, 1, &offset, &packet));
  const uint32_t workgroup_count[3] = {
      dynamic_length ? 256
                     : iree_hal_amd_gpu_blit_workgroup_count(prepared->length),
      prepared->groups_y, prepared->groups_z};
  *packet = iree_hal_amd_gpu_aql_transfer_packet(buffer->pool->blit, 0,
                                                 workgroup_count, header);
  buffer->last_ordered = !buffer->last_header ||
                         (header & IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED) != 0;
  buffer->last_header = &packet->words[0];
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
      buffer, offset + 40, 0, argument_offset,
      IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_DATA));
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_transfer(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer,
    iree_hal_transfer_operation_type_t type, iree_hal_buffer_ref_t source,
    iree_hal_buffer_ref_t target, const void* source_bytes, uint32_t pattern,
    const iree_hal_transfer_region_t* region) {
  const bool copy = type == IREE_HAL_TRANSFER_OPERATION_TYPE_COPY;
  const bool update = type == IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE;
  const bool whole = region->row_length == IREE_HAL_WHOLE_BUFFER;
  if (copy && whole) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_equal_lengths(
        &buffer->inputs, source, target));
  }
  const uint64_t length =
      whole && target.buffer
          ? iree_hal_buffer_byte_length(target.buffer) - target.offset
          : iree_hal_transfer_region_length(region);
  if (!length) {
    return iree_ok_status();
  }
  uint32_t header = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_header(buffer, &header));
  uint32_t target_value = 0, source_value = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_binding(
      &buffer->inputs, target, 1, 0, 1, whole, &target_value));
  if (copy) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_binding(
        &buffer->inputs, source, 1, 0, 1, whole, &source_value));
  }
  uint32_t update_offset = 0;
  if (update) {
    buffer->requires_resident_storage = true;
    void* bytes = NULL;
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_data(
        &buffer->recording, (uint32_t)length, 1, &update_offset, &bytes));
    iree_hal_transfer_region_t capture = *region;
    capture.target_strides.row_stride = region->row_length;
    capture.target_strides.slice_stride =
        region->row_length * region->row_count;
    iree_hal_transfer_copy_host(source_bytes, bytes, &capture);
  }
  iree_hal_transfer_region_t prepared_region = *region;
  if (update) {
    prepared_region.source_strides.row_stride = region->row_length;
    prepared_region.source_strides.slice_stride =
        region->row_length * region->row_count;
  }
  // Flatten dense rectangles so linear callers retain the smallest grid.
  if (whole || (iree_hal_transfer_range_is_linear(
                    region->row_length, region->row_count, region->slice_count,
                    &region->target_strides) &&
                (!copy || iree_hal_transfer_range_is_linear(
                              region->row_length, region->row_count,
                              region->slice_count, &region->source_strides)))) {
    prepared_region = (iree_hal_transfer_region_t){
        .row_length = length, .row_count = 1, .slice_count = 1};
  }
  iree_status_t status = iree_ok_status();
  uint64_t position = 0;
  while (position < length && iree_status_is_ok(status)) {
    iree_hal_amd_gpu_blit_arguments_t prepared;
    uint64_t part = iree_hal_amd_gpu_blit_prepare_region(
        &prepared_region, position, length - position, &prepared);
    if (length == IREE_HAL_WHOLE_BUFFER) {
      prepared.length = 0;
    }
    status = iree_hal_amd_gpu_aql_command_blit(
        buffer, type, source, target, source_value, target_value, update_offset,
        pattern, &prepared, length == IREE_HAL_WHOLE_BUFFER,
        position ? 0 : header);
    position += part;
  }
  IREE_RETURN_IF_ERROR(status);
  ++buffer->program->operation_count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_transfer(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer,
    iree_hal_transfer_operation_type_t type, iree_hal_buffer_ref_t source,
    iree_hal_buffer_ref_t target, const void* source_bytes, uint32_t pattern,
    const iree_hal_transfer_region_t* region) {
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer, iree_hal_amd_gpu_aql_command_transfer(
                  buffer, type, source, target, source_bytes, pattern, region));
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_fill_buffer(
    iree_hal_command_buffer_t* base, iree_hal_buffer_ref_t target,
    const void* pattern, iree_host_size_t pattern_length,
    const iree_hal_fill_region_t* region, iree_hal_fill_flags_t flags) {
  const iree_hal_transfer_region_t transfer = {
      .row_length = region->row_length,
      .row_count = region->row_count,
      .slice_count = region->slice_count,
      .target_strides = region->target_strides};
  uint32_t value = 0;
  memcpy(&value, pattern, pattern_length);
  if (pattern_length == 1) {
    value *= 0x01010101u;
  }
  if (pattern_length == 2) {
    value |= value << 16;
  }
  return iree_hal_amd_gpu_aql_command_buffer_transfer(
      (void*)base, IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
      (iree_hal_buffer_ref_t){0}, target, NULL, value, &transfer);
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_update_buffer(
    iree_hal_command_buffer_t* base, const void* source,
    iree_host_size_t source_offset, iree_hal_buffer_ref_t target,
    const iree_hal_transfer_region_t* region, iree_hal_update_flags_t flags) {
  return iree_hal_amd_gpu_aql_command_buffer_transfer(
      (void*)base, IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE,
      (iree_hal_buffer_ref_t){0}, target,
      (const uint8_t*)source + source_offset, 0, region);
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_copy_buffer(
    iree_hal_command_buffer_t* base, iree_hal_buffer_ref_t source,
    iree_hal_buffer_ref_t target, const iree_hal_transfer_region_t* region,
    iree_hal_copy_flags_t flags) {
  return iree_hal_amd_gpu_aql_command_buffer_transfer(
      (void*)base, IREE_HAL_TRANSFER_OPERATION_TYPE_COPY, source, target, NULL,
      0, region);
}

iree_status_t iree_hal_amd_gpu_aql_command_invocation_initialize(
    iree_hal_command_buffer_t* base, iree_hal_buffer_binding_table_t bindings,
    void* storage, iree_hal_queue_execute_flags_t flags,
    iree_hal_amd_gpu_aql_command_invocation_t* out_invocation) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  *out_invocation = (iree_hal_amd_gpu_aql_command_invocation_t){
      .command_buffer = base,
      .program = buffer->program,
      .bindings = storage,
      .borrow_bindings =
          (flags & IREE_HAL_QUEUE_EXECUTE_FLAG_BORROW_BINDING_TABLE_LIFETIME) !=
          0};
  iree_atomic_ref_count_init(&out_invocation->ref_count);
  iree_hal_command_buffer_retain(base);
  if (buffer->program->host_template &&
      buffer->program->host_template->fixup_count) {
    out_invocation->values =
        (void*)(out_invocation->bindings + base->binding_count);
  }
  if (!iree_status_is_ok(buffer->recording_status)) {
    if (base->binding_count) {
      memset(storage, 0,
             base->binding_count * sizeof(*out_invocation->bindings));
    }
    return iree_status_clone(buffer->recording_status);
  }
  return iree_hal_amd_gpu_command_inputs_capture(
      &buffer->inputs, bindings, flags, out_invocation->bindings);
}

void iree_hal_amd_gpu_aql_command_invocation_deinitialize(
    iree_hal_amd_gpu_aql_command_invocation_t* invocation) {
  if (!invocation->command_buffer) {
    return;
  }
  if (invocation->instance) {
    if (invocation->published) {
      iree_hal_amd_gpu_program_release(&invocation->program->resident,
                                       invocation->instance);
    } else {
      iree_hal_amd_gpu_program_cancel(&invocation->program->resident,
                                      invocation->instance);
    }
  }
  if (!invocation->borrow_bindings) {
    for (uint32_t i = 0; i < invocation->command_buffer->binding_count; ++i) {
      iree_hal_buffer_release(invocation->bindings[i].buffer);
    }
  }
  iree_hal_command_buffer_release(invocation->command_buffer);
  invocation->command_buffer = NULL;
}

// The exclusive publisher supplies CPU preparation storage; GPU readers only
// borrow the separately published argument and native-command allocations.
static IREE_ATTRIBUTE_NOINLINE iree_status_t
iree_hal_amd_gpu_aql_command_invocation_write_host(
    const iree_hal_amd_gpu_aql_command_invocation_t* invocation,
    uint32_t queue_ordinal, uint64_t cooperative_address,
    uint64_t upload_address, void* upload, bool stream_arguments,
    uint64_t command_address, void* commands, void* host_contents) {
  const iree_hal_amd_gpu_aql_command_buffer_t* buffer =
      (const void*)invocation->command_buffer;
  const iree_hal_amd_gpu_aql_host_template_t* host_template =
      invocation->program->host_template;
  const iree_hal_amd_gpu_aql_program_block_t block =
      invocation->program->blocks[invocation->block_ordinal];
  const uint32_t data_offset =
      iree_host_align(block.packet_count * 64, host_template->alignment);
  const uint32_t leading = block.data.offset & (host_template->alignment - 1);
  uint64_t* values = invocation->values;
  // Relocations retain the recording's combined command/data coordinates.
  // Actual ABI and native commands have independent native bases.
  values[0] = upload_address - host_template->data_offset -
              (block.data.offset - leading);
  if (host_template->command_data_offset < host_template->byte_length) {
    values[invocation->program->value_count - 1] =
        command_address - host_template->command_data_offset;
  }
  if (!invocation->block_ordinal) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_write(
        &buffer->inputs, invocation->bindings, queue_ordinal,
        cooperative_address, values + 1));
  }
  const uint8_t* contents = (const void*)(host_template + 1);
  memcpy(host_contents, contents + block.offset, block.packet_count * 64);
  memset((uint8_t*)host_contents + data_offset, 0, leading);
  memcpy((uint8_t*)host_contents + data_offset + leading,
         contents + host_template->data_offset + block.data.offset,
         block.data.length);
  if (host_template->command_data_offset < host_template->byte_length) {
    memcpy((uint8_t*)host_contents + host_template->command_data_offset,
           contents + host_template->command_data_offset,
           host_template->byte_length - host_template->command_data_offset);
  }
  const iree_hal_amd_gpu_fixup_t* fixups =
      (const void*)(contents + host_template->fixup_offset);
  iree_hal_amd_gpu_fixup_apply(fixups + block.fixups.first, block.fixups.count,
                               values, host_contents);
  const void* argument_data = (const uint8_t*)host_contents + data_offset;
  const uint32_t argument_length = leading + block.data.length;
  if (stream_arguments) {
    const uint32_t aligned_length = argument_length & ~UINT32_C(3);
    iree_memcpy_stream_dst(upload, argument_data, aligned_length);
    if (argument_length != aligned_length) {
      uint32_t tail = 0;
      memcpy(&tail, (const uint8_t*)argument_data + aligned_length,
             argument_length - aligned_length);
      iree_memcpy_stream_dst((uint8_t*)upload + aligned_length, &tail,
                             sizeof(tail));
    }
  } else {
    iree_memcpy_write_only(upload, argument_data, argument_length);
  }
  if (host_template->command_data_offset < host_template->byte_length) {
    iree_memcpy_write_only(
        commands,
        (const uint8_t*)host_contents + host_template->command_data_offset,
        host_template->byte_length - host_template->command_data_offset);
  }
  return iree_ok_status();
}

iree_status_t iree_hal_amd_gpu_aql_command_invocation_write(
    const iree_hal_amd_gpu_aql_command_invocation_t* invocation,
    uint32_t queue_ordinal, uint64_t cooperative_address,
    uint64_t upload_address, void* upload, bool stream_arguments,
    uint64_t command_address, void* commands, void* host_contents,
    uint64_t* values) {
  const iree_hal_amd_gpu_aql_command_buffer_t* buffer =
      (const void*)invocation->command_buffer;
  const iree_hal_amd_gpu_aql_command_program_t* program = invocation->program;
  const iree_hal_amd_gpu_aql_host_template_t* host_template =
      program->host_template;
  const uint64_t address =
      host_template ? command_address : invocation->instance->address;
  const uint32_t byte_length =
      host_template
          ? host_template->byte_length - host_template->command_data_offset
          : program->resident.byte_length;
  if (IREE_UNLIKELY(program->has_control) &&
      address > (UINT64_C(1) << 48) - byte_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "AQL control program exceeds 48-bit addressing");
  }
  if (host_template) {
    return iree_hal_amd_gpu_aql_command_invocation_write_host(
        invocation, queue_ordinal, cooperative_address, upload_address, upload,
        stream_arguments, command_address, commands, host_contents);
  }
  // An already repaired immutable instance needs no value table.
  if (!values) {
    return iree_ok_status();
  }
  values[0] = address;
  return iree_hal_amd_gpu_command_inputs_write(
      &buffer->inputs, invocation->bindings, queue_ordinal, cooperative_address,
      values + 1);
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_begin_debug_group(
    iree_hal_command_buffer_t* base, iree_string_view_t label,
    iree_hal_label_color_t color, const iree_hal_label_location_t* location) {
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_end_debug_group(
    iree_hal_command_buffer_t* base) {
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_control(
    iree_hal_amd_gpu_aql_command_buffer_t* buffer,
    iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage, iree_hal_buffer_ref_t target,
    iree_hal_amd_gpu_control_t command) {
  uint32_t value = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_command_inputs_add_control(
      &buffer->inputs, target, command, &value));
  if (command.flags & IREE_HAL_ATOMIC_FLAG_RELEASE) {
    IREE_RETURN_IF_ERROR(
        iree_hal_amd_gpu_aql_command_drain_timestamps(buffer, 0));
  }
  uint32_t after = 0;
  iree_hal_amd_gpu_aql_barrier_control(command.flags, source_stage,
                                       target_stage, &buffer->pending_barrier,
                                       &after);
  uint32_t header = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_header(buffer, &header));
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_reserve_block(buffer, 1));
  const bool program = command.kind != IREE_HAL_AMD_GPU_CONTROL_TIMESTAMP &&
                       !(command.flags & IREE_HAL_ATOMIC_FLAG_ZERO_COMPUTE);
  uint32_t data_offset = 0;
  uint32_t word_count = 0;
  uint32_t predicate_words = 0;
  uint32_t* words = NULL;
  if (program) {
    iree_hal_amd_gpu_control_program_arguments_t* arguments = NULL;
    IREE_RETURN_IF_ERROR(
        iree_hal_amd_gpu_recording_data(&buffer->recording, sizeof(*arguments),
                                        8, &data_offset, (void**)&arguments));
    *arguments = iree_hal_amd_gpu_control_program_arguments(0, command);
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer, data_offset, value, target.offset,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_DATA));
  } else {
    const uint32_t xcc_count =
        buffer->pool->storage.context->target_info.topology.xcc_count;
    predicate_words = xcc_count > 1 ? 2 : 0;
    const uint32_t body_words = iree_hal_amd_gpu_control_word_count(command);
    word_count = predicate_words + body_words;
    if (command.kind == IREE_HAL_AMD_GPU_CONTROL_TIMESTAMP) {
      if (!buffer->timestamps.pending) {
        void* scratch = NULL;
        IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_command_data(
            &buffer->recording, 4, &buffer->timestamp_scratch_offset,
            &scratch));
      }
      IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_timestamp_writes_append(
          buffer->host_allocator, target, &buffer->timestamps));
    }
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_recording_command_data(
        &buffer->recording, word_count * 4, &data_offset, (void**)&words));
    uint32_t* cursor =
        iree_hal_amd_gpu_aql_emit_single_executor(words, xcc_count, body_words);
    if (command.kind == IREE_HAL_AMD_GPU_CONTROL_TIMESTAMP) {
      iree_hal_amd_gpu_pm4_emit_clock(cursor, 0, false);
    } else {
      iree_hal_amd_gpu_control_emit(cursor, 0, command);
    }
    IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
        buffer,
        data_offset + 4 * (predicate_words +
                           iree_hal_amd_gpu_control_address_word(command)),
        value, target.offset,
        IREE_HAL_AMD_GPU_RECORDING_FIXUP_TARGET_COMMAND_DATA));
    buffer->program->has_control = true;
  }
  uint32_t packet_offset = 0;
  iree_hal_amd_gpu_aql_packet_t* packet = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_gpu_aql_command_packets(buffer, 1, &packet_offset, &packet));
  *packet =
      program
          ? iree_hal_amd_gpu_aql_control_program_packet(
                buffer->pool
                    ->control[iree_hal_amd_gpu_control_program_index(command)],
                0, header, 0)
          : iree_hal_amd_gpu_aql_packet_indirect_buffer(header, 0, word_count,
                                                        0);
  IREE_RETURN_IF_ERROR(iree_hal_amd_gpu_aql_command_pointer(
      buffer, packet_offset + (program ? 40 : 8), 0, data_offset,
      program ? IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_DATA
              : IREE_HAL_AMD_GPU_RECORDING_FIXUP_ADDEND_COMMAND_DATA));
  if (command.kind == IREE_HAL_AMD_GPU_CONTROL_TIMESTAMP) {
    buffer->timestamp_tail = packet;
    buffer->timestamp_predicate = predicate_words ? &words[1] : NULL;
    buffer->timestamp_command_end = buffer->recording.commands.length;
    buffer->timestamp_data_end = buffer->recording.command_data.length;
  }
  buffer->last_ordered = !buffer->last_header ||
                         (header & IREE_HAL_AMD_GPU_AQL_HEADER_ORDERED) != 0;
  buffer->last_header = &packet->words[0];
  buffer->pending_barrier = after;
  if (command.kind == IREE_HAL_AMD_GPU_CONTROL_WAIT ||
      (command.flags & IREE_HAL_ATOMIC_FLAG_ACQUIRE) ||
      (target_stage & IREE_HAL_EXECUTION_STAGE_COMMAND_PROCESS)) {
    buffer->grid_state = IREE_HAL_AMD_GPU_AQL_GRID_AFTER_DEPENDENCY;
  }
  ++buffer->program->operation_count;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_timestamp(
    iree_hal_command_buffer_t* base, iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage, iree_hal_buffer_ref_t target,
    iree_hal_timestamp_flags_t flags) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer, iree_hal_amd_gpu_aql_command_control(
                  buffer, source_stage, target_stage, target,
                  iree_hal_amd_gpu_control_timestamp()));
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_atomic_wait(
    iree_hal_command_buffer_t* base, iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage, iree_hal_buffer_ref_t target,
    iree_hal_atomic_wait_params_t params) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer, iree_hal_amd_gpu_aql_command_control(
                  buffer, source_stage, target_stage, target,
                  iree_hal_amd_gpu_control_wait(params)));
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_atomic_store(
    iree_hal_command_buffer_t* base, iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage, iree_hal_buffer_ref_t target,
    iree_hal_atomic_store_params_t params) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer, iree_hal_amd_gpu_aql_command_control(
                  buffer, source_stage, target_stage, target,
                  iree_hal_amd_gpu_control_store(params)));
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_atomic_rmw(
    iree_hal_command_buffer_t* base, iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage, iree_hal_buffer_ref_t target,
    iree_hal_atomic_rmw_params_t params) {
  iree_hal_amd_gpu_aql_command_buffer_t* buffer = (void*)base;
  IREE_RETURN_IF_ERROR(iree_status_clone(buffer->recording_status));
  return iree_hal_amd_gpu_aql_command_record_status(
      buffer, iree_hal_amd_gpu_aql_command_control(
                  buffer, source_stage, target_stage, target,
                  iree_hal_amd_gpu_control_rmw(params)));
}

static iree_status_t iree_hal_amd_gpu_aql_command_buffer_advise_buffer(
    iree_hal_command_buffer_t* base, iree_hal_buffer_ref_t reference,
    iree_hal_memory_advise_flags_t flags, uint64_t arg0, uint64_t arg1) {
  return iree_ok_status();
}

static const iree_hal_command_buffer_vtable_t
    iree_hal_amd_gpu_aql_command_buffer_vtable = {
        .destroy = iree_hal_amd_gpu_aql_command_buffer_destroy,
        .begin = iree_hal_amd_gpu_aql_command_buffer_begin,
        .end = iree_hal_amd_gpu_aql_command_buffer_end,
        .begin_debug_group =
            iree_hal_amd_gpu_aql_command_buffer_begin_debug_group,
        .end_debug_group = iree_hal_amd_gpu_aql_command_buffer_end_debug_group,
        .barrier = iree_hal_amd_gpu_aql_command_buffer_barrier,
        .timestamp = iree_hal_amd_gpu_aql_command_buffer_timestamp,
        .atomic_wait = iree_hal_amd_gpu_aql_command_buffer_atomic_wait,
        .atomic_store = iree_hal_amd_gpu_aql_command_buffer_atomic_store,
        .atomic_rmw = iree_hal_amd_gpu_aql_command_buffer_atomic_rmw,
        .advise_buffer = iree_hal_amd_gpu_aql_command_buffer_advise_buffer,
        .fill_buffer = iree_hal_amd_gpu_aql_command_buffer_fill_buffer,
        .update_buffer = iree_hal_amd_gpu_aql_command_buffer_update_buffer,
        .copy_buffer = iree_hal_amd_gpu_aql_command_buffer_copy_buffer,
        .dispatch = iree_hal_amd_gpu_aql_command_buffer_dispatch,
};
