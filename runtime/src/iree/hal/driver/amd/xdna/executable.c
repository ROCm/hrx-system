// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/executable.h"

#include "iree/base/threading/mutex.h"
#include "iree/hal/driver/amd/status.h"
#include "iree/hal/driver/amd/xdna/executable_measurement.h"
#include "iree/hal/driver/amd/xdna/image/aie2p/empty_pdi.h"

// Cold allocation plan retained in entry-relative allocation-use order.
typedef struct iree_hal_amd_xdna_allocation_plan_t {
  // Decoded storage requirement from the admitted image.
  iree_xdna_elf_allocation_record_t record;
  // True only for immutable backing whose static address closure is shared.
  bool shared;
  // Smallest range containing this allocation's dynamic address patches.
  struct {
    // First patched byte, or UINT64_MAX when there are no dynamic patches.
    uint64_t begin;
    // One past the final patched byte, or zero when there are no patches.
    uint64_t end;
  } patches;
} iree_hal_amd_xdna_allocation_plan_t;

// Cold ownership behind one executable storage row. Command rows own a range
// in the device arena; DMA rows own an independent native allocation.
typedef struct iree_hal_amd_xdna_owned_allocation_t {
  // Independent native allocation used only for a DMA-domain row.
  iree_hal_amd_xdna_memory_t memory;
  // Device command-arena range used only for a command-domain row.
  iree_hal_amd_xdna_command_allocation_t command;
} iree_hal_amd_xdna_owned_allocation_t;

// Allocated only when an exclusive invocation is first measured.
typedef struct iree_hal_amd_xdna_invocation_measurement_t {
  // Owned measured command range; ordinary command storage remains unchanged.
  iree_hal_amd_xdna_command_allocation_t allocation;
  // Native view borrowing the allocation until invocation destruction.
  amdf_xdna_kernel_command_t command;
  // True when the measured binding fields match the published ordinary command.
  bool bindings_valid;
} iree_hal_amd_xdna_invocation_measurement_t;

// A PDI-managed entry can also follow a direct array program. In that case
// the firmware must see a distinct empty PDI immediately before the program.
typedef struct iree_hal_amd_xdna_pdi_entry_t {
  // Prefixed controller in the device's command arena.
  iree_hal_amd_xdna_command_allocation_t allocation;
  // True when the prefixed controller has the ordinary form's binding tuple.
  bool bindings_valid;
} iree_hal_amd_xdna_pdi_entry_t;

struct iree_hal_amd_xdna_invocation_t {
  // Borrowed function, kept alive by the submitting operation's executable.
  iree_hal_amd_xdna_function_t* function;
  // All allocated invocations, owned until executable destruction.
  iree_hal_amd_xdna_invocation_t* next;
  // Available storage protected by the function's pool mutex.
  iree_hal_amd_xdna_invocation_t* next_available;
  // Backing ownership for each row; shared entries remain empty.
  iree_hal_amd_xdna_owned_allocation_t* allocations;
  // Complete views, including borrowed immutable backing from the prototype.
  iree_hal_amd_xdna_executable_storage_t* storage;
  // Last device addresses published into dynamic relocation fields.
  struct {
    // One address per declared function binding.
    uint64_t* device_addresses;
    // True after every patched range has been flushed successfully.
    bool valid;
  } prepared_bindings;
  // Independent invocation establishing tile state on every submission.
  amdf_xdna_kernel_command_t command;
  // Ordered native command chain for this invocation.
  amdf_xdna_kernel_command_t* commands;
  // Number of commands in |commands|.
  uint32_t command_count;
  // Optional owned command copy with fixed timer instructions, allocated cold.
  iree_hal_amd_xdna_invocation_measurement_t* measurement;
  // Alternate entry prepared at construction only for a PDI-managed function.
  iree_hal_amd_xdna_pdi_entry_t* pdi_entry;
};

struct iree_hal_amd_xdna_function_t {
  // Borrowed executable identity, dominating the function lifetime.
  iree_hal_executable_t* executable;
  // Borrowed native device owner.
  iree_hal_amd_xdna_context_t* context;
  // Host owner for cold invocation growth.
  iree_allocator_t host_allocator;
  // Borrowed device-owned instruction arena.
  iree_hal_amd_xdna_command_arena_t* command_arena;
  // Borrowed admitted image owning immutable metadata.
  iree_hal_amd_xdna_image_t* image;
  // Dense image entry ordinal.
  uint32_t ordinal;
  // Decoded immutable function contract.
  iree_xdna_elf_entry_record_t record;
  // First invocation establishing tile state, including optional timer
  // boundaries.
  iree_xdna_elf_invocation_record_t invocation;
  // True when this function belongs to an AIE2 transaction product.
  bool is_aie2_transaction;
  // First product command row used by establishing invocation zero.
  uint32_t aie2_command_offset;
  // Number of product command rows in establishing invocation zero.
  uint32_t aie2_command_count;
  // Maximum commands in one prepared invocation chain.
  uint32_t max_invocation_command_count;
  // True when the controller loads configuration from a relocated PDI address.
  bool loads_pdi;
  // Cold sharing and publication plan, with one row per allocation use.
  iree_hal_amd_xdna_allocation_plan_t* plans;
  // Protects only invocation list links; never held across allocation/native
  // IO.
  iree_slim_mutex_t pool_mutex;
  // First prepared invocation owning the shared immutable allocation closure.
  iree_hal_amd_xdna_invocation_t* prototype;
  // Owned invocations, including the prototype.
  iree_hal_amd_xdna_invocation_t* invocations;
  // Available exclusive invocation storage.
  iree_hal_amd_xdna_invocation_t* available;
};

typedef struct iree_hal_amd_xdna_executable_t {
  // HAL identity and borrowed family.
  iree_hal_executable_t base;
  // Allocator owning all host metadata.
  iree_allocator_t host_allocator;
  // Immutable image retaining its copied source bytes.
  iree_hal_amd_xdna_image_t* image;
  // Borrowed device arena owning the optional neutral PDI and command ranges.
  iree_hal_amd_xdna_command_arena_t* command_arena;
  // Empty PDI shared by all PDI-managed entries and in-flight invocations.
  iree_hal_amd_xdna_command_allocation_t entry_pdi;
  // Process-local identity used by optional profiling sessions.
  uint64_t profile_id;
  // Number of entries in the admitted image.
  uint32_t function_count;
  // Owned function array; partially initialized during construction.
  iree_hal_amd_xdna_function_t* functions;
} iree_hal_amd_xdna_executable_t;

static const iree_hal_executable_vtable_t iree_hal_amd_xdna_executable_vtable;
static iree_atomic_int64_t iree_hal_amd_xdna_next_executable_id =
    IREE_ATOMIC_VAR_INIT(1);

static iree_hal_memory_access_t iree_hal_amd_xdna_required_binding_access(
    iree_xdna_elf_binding_access_t access) {
  iree_hal_memory_access_t required_access = IREE_HAL_MEMORY_ACCESS_NONE;
  if (iree_any_bit_set(access, IREE_XDNA_ELF_BINDING_ACCESS_READ)) {
    required_access |= IREE_HAL_MEMORY_ACCESS_READ;
  }
  if (iree_any_bit_set(access, IREE_XDNA_ELF_BINDING_ACCESS_WRITE)) {
    required_access |= IREE_HAL_MEMORY_ACCESS_WRITE;
  }
  return required_access;
}

static iree_hal_buffer_usage_t iree_hal_amd_xdna_required_binding_usage(
    iree_xdna_elf_binding_access_t access) {
  iree_hal_buffer_usage_t required_usage = IREE_HAL_BUFFER_USAGE_NONE;
  if (iree_any_bit_set(access, IREE_XDNA_ELF_BINDING_ACCESS_READ)) {
    required_usage |= IREE_HAL_BUFFER_USAGE_STORAGE_READ;
  }
  if (iree_any_bit_set(access, IREE_XDNA_ELF_BINDING_ACCESS_WRITE)) {
    required_usage |= IREE_HAL_BUFFER_USAGE_STORAGE_WRITE;
  }
  return required_usage;
}

static iree_hal_memory_type_t iree_hal_amd_xdna_required_binding_memory_type(
    const iree_xdna_elf_binding_record_t* contract) {
  iree_hal_memory_type_t required_memory_type = IREE_HAL_MEMORY_TYPE_NONE;
  if (iree_any_bit_set(contract->usage,
                       IREE_XDNA_ELF_BINDING_USAGE_DEVICE_VISIBLE)) {
    required_memory_type |= IREE_HAL_MEMORY_TYPE_DEVICE_VISIBLE;
  }
  const bool requires_host_visibility =
      contract->address_space == IREE_XDNA_ELF_BINDING_ADDRESS_SPACE_HOST ||
      iree_any_bit_set(contract->usage,
                       IREE_XDNA_ELF_BINDING_USAGE_HOST_VISIBLE);
  if (requires_host_visibility) {
    required_memory_type |= IREE_HAL_MEMORY_TYPE_HOST_VISIBLE;
    if (iree_any_bit_set(contract->usage,
                         IREE_XDNA_ELF_BINDING_USAGE_COHERENT)) {
      required_memory_type |= IREE_HAL_MEMORY_TYPE_HOST_COHERENT;
    }
    if (iree_any_bit_set(contract->usage, IREE_XDNA_ELF_BINDING_USAGE_CACHED)) {
      required_memory_type |= IREE_HAL_MEMORY_TYPE_HOST_CACHED;
    }
  }
  return required_memory_type;
}

static void iree_hal_amd_xdna_invocation_free(
    iree_hal_amd_xdna_invocation_t* invocation) {
  iree_hal_amd_xdna_function_t* function = invocation->function;
  for (uint32_t i = 0; i < function->record.allocation_use_count; ++i) {
    iree_hal_amd_xdna_owned_allocation_t* allocation =
        &invocation->allocations[i];
    iree_hal_amd_xdna_command_arena_release(function->command_arena,
                                            &allocation->command);
    iree_hal_amd_xdna_memory_deinitialize(function->context,
                                          &allocation->memory);
  }
  if (invocation->measurement) {
    iree_hal_amd_xdna_command_arena_release(
        function->command_arena, &invocation->measurement->allocation);
    iree_allocator_free(function->host_allocator, invocation->measurement);
  }
  if (invocation->pdi_entry) {
    iree_hal_amd_xdna_command_arena_release(function->command_arena,
                                            &invocation->pdi_entry->allocation);
  }
  iree_allocator_free(function->host_allocator, invocation);
}

static void iree_hal_amd_xdna_executable_destroy(iree_hal_executable_t* base) {
  iree_hal_amd_xdna_executable_t* executable =
      (iree_hal_amd_xdna_executable_t*)base;
  if (executable->functions) {
    for (uint32_t i = 0; i < executable->function_count; ++i) {
      iree_hal_amd_xdna_function_t* function = &executable->functions[i];
      iree_hal_amd_xdna_invocation_t* invocation = function->invocations;
      while (invocation) {
        iree_hal_amd_xdna_invocation_t* next = invocation->next;
        iree_hal_amd_xdna_invocation_free(invocation);
        invocation = next;
      }
      iree_slim_mutex_deinitialize(&function->pool_mutex);
      iree_allocator_free(executable->host_allocator, function->plans);
    }
  }
  iree_allocator_free(executable->host_allocator, executable->functions);
  iree_hal_amd_xdna_command_arena_release(executable->command_arena,
                                          &executable->entry_pdi);
  iree_hal_amd_xdna_image_free(executable->image);
  iree_allocator_free(executable->host_allocator, executable);
}

enum {
  IREE_HAL_AMD_XDNA_TRANSACTION_HEADER_SIZE = 16,
  IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE = 16,
};

// Executable loading is single-threaded. Publish the neutral PDI before any
// invocation can refer to it, including on a second export of the same image.
static iree_status_t iree_hal_amd_xdna_executable_initialize_entry_pdi(
    iree_hal_amd_xdna_executable_t* executable,
    iree_hal_amd_xdna_context_t* context) {
  const iree_file_toc_t* pdi = iree_hal_amd_xdna_aie2p_empty_pdi_create();
  iree_hal_amd_xdna_command_allocation_t* allocation = &executable->entry_pdi;
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_command_arena_allocate_range(
      executable->command_arena, pdi->size,
      context->target.instruction_alignment, allocation));
  memcpy(allocation->contents.data, pdi->data, pdi->size);
  return IREE_HAL_AMD_STATUS_FROM_AMDF(
      context->api->host_mapping_cache_control(
          allocation->mapping, AMDF_HOST_CACHE_OPERATION_FLUSH,
          allocation->memory_byte_offset, pdi->size),
      "host_mapping_cache_control(empty PDI)");
}

// Materializes the alternate entry once, after static addresses are resolved.
// A distinct PDI address makes the following application LOAD_PDI a miss even
// when direct commands have left array state outside firmware PDI tracking.
static iree_status_t iree_hal_amd_xdna_invocation_initialize_pdi_entry(
    iree_hal_amd_xdna_invocation_t* invocation) {
  iree_hal_amd_xdna_function_t* function = invocation->function;
  const iree_xdna_elf_invocation_record_t* range = &function->invocation;
  const uint64_t alignment =
      function->plans[range->allocation_use].record.alignment;
  const uint64_t byte_length =
      (uint64_t)range->byte_length + IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE;
  const iree_hal_amd_xdna_executable_t* executable =
      (const iree_hal_amd_xdna_executable_t*)function->executable;
  iree_hal_amd_xdna_command_allocation_t* allocation =
      &invocation->pdi_entry->allocation;
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_command_arena_allocate_range(
      function->command_arena, byte_length, alignment, allocation));
  const uint8_t* original =
      invocation->storage[range->allocation_use].mapping.data +
      range->byte_offset;
  uint8_t* target = allocation->contents.data;
  memcpy(target, original, IREE_HAL_AMD_XDNA_TRANSACTION_HEADER_SIZE);
  iree_unaligned_store_le_u32(target + 8,
                              iree_unaligned_load_le_u32(original + 8) + 1);
  iree_unaligned_store_le_u32(target + 12, (uint32_t)byte_length);
  uint8_t* load = target + IREE_HAL_AMD_XDNA_TRANSACTION_HEADER_SIZE;
  iree_unaligned_store_le_u32(load, 8);  // XAIE_IO_LOAD_PDI.
  iree_unaligned_store_le_u32(
      load + 4, (uint32_t)executable->entry_pdi.contents.data_length);
  iree_unaligned_store_le_u64(load + 8, executable->entry_pdi.device_address);
  memcpy(load + IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE,
         original + IREE_HAL_AMD_XDNA_TRANSACTION_HEADER_SIZE,
         range->byte_length - IREE_HAL_AMD_XDNA_TRANSACTION_HEADER_SIZE);
  invocation->pdi_entry->bindings_valid = true;
  return IREE_HAL_AMD_STATUS_FROM_AMDF(
      function->context->api->host_mapping_cache_control(
          allocation->mapping, AMDF_HOST_CACHE_OPERATION_FLUSH,
          allocation->memory_byte_offset, allocation->contents.data_length),
      "host_mapping_cache_control(PDI entry)");
}

// DMA allocations own one native buffer. When CREATE cannot directly align the
// shim address, reserve the worst-case prefix and load into the aligned range.
static iree_status_t iree_hal_amd_xdna_executable_allocate_dma_storage(
    iree_hal_amd_xdna_context_t* context,
    const iree_xdna_elf_allocation_record_t* record,
    iree_hal_amd_xdna_memory_t* out_memory,
    iree_hal_amd_xdna_executable_storage_t* out_storage) {
  const iree_hal_amd_xdna_memory_source_t* source = &context->data_source;
  const uint64_t native_alignment =
      iree_min(record->alignment, source->profile.allocation.maximum_alignment);
  uint64_t backing_length = 0;
  if (!iree_checked_add_u64(record->byte_length,
                            record->alignment - native_alignment,
                            &backing_length)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "aligned XDNA DMA allocation extent overflows");
  }
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_memory_allocate(
      context, source, backing_length, native_alignment, out_memory));
  const uint64_t device_address =
      iree_align_uint64(out_memory->device_address, record->alignment);
  const uint64_t offset = device_address - out_memory->device_address;
  *out_storage = (iree_hal_amd_xdna_executable_storage_t){
      .mapping = iree_make_byte_span(out_memory->storage.contents.data + offset,
                                     (iree_host_size_t)record->byte_length),
      .memory = out_memory->storage.handle,
      .memory_byte_offset = offset,
      .device_address = device_address,
  };
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_aie2_prepare_commands(
    iree_hal_amd_xdna_invocation_t* invocation) {
  iree_hal_amd_xdna_function_t* function = invocation->function;
  const iree_xdna_transaction_image_t* product =
      iree_hal_amd_xdna_image_aie2_transaction(function->image);
  if (product == NULL || function->aie2_command_count == 0 ||
      function->aie2_command_count > function->max_invocation_command_count) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "AIE2 function has no establishing command chain");
  }
  for (uint32_t i = 0; i < function->aie2_command_count; ++i) {
    const iree_xdna_transaction_command_record_t command =
        iree_xdna_transaction_image_command(product,
                                            function->aie2_command_offset + i);
    if (command.allocation_use >= function->record.allocation_use_count) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 command %u has an invalid allocation use",
                              i);
    }
    const iree_hal_amd_xdna_executable_storage_t* backing =
        &invocation->storage[command.allocation_use];
    if (backing->memory == NULL || backing->mapping.data == NULL ||
        command.byte_offset > backing->mapping.data_length ||
        command.byte_length >
            backing->mapping.data_length - command.byte_offset) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 command %u exceeds its backing allocation",
                              i);
    }
    invocation->commands[i] = (amdf_xdna_kernel_command_t){
        .memory = backing->memory,
        .access_ordinal = backing->access_ordinal,
        .controller_mask = 0,
        .byte_offset = backing->memory_byte_offset + command.byte_offset,
        .byte_length = command.byte_length,
    };
  }
  invocation->command_count = function->aie2_command_count;
  invocation->command = invocation->commands[0];
  return iree_ok_status();
}

// Creates storage only when the observed in-flight working set grows. Shared
// views are already published and loading never writes them, even while another
// invocation is reading them on the device.
static iree_status_t iree_hal_amd_xdna_invocation_allocate(
    iree_hal_amd_xdna_function_t* function,
    iree_hal_amd_xdna_invocation_t** out_invocation) {
  IREE_TRACE_ZONE_BEGIN(z0);
  *out_invocation = NULL;
  const uint32_t count = function->record.allocation_use_count;
  iree_host_size_t size = 0, allocations_offset = 0, storage_offset = 0;
  iree_host_size_t binding_addresses_offset = 0, commands_offset = 0;
  iree_host_size_t pdi_entry_offset = 0;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      IREE_STRUCT_LAYOUT(
          sizeof(iree_hal_amd_xdna_invocation_t), &size,
          IREE_STRUCT_FIELD_ALIGNED(
              count, iree_hal_amd_xdna_owned_allocation_t,
              iree_alignof(iree_hal_amd_xdna_owned_allocation_t),
              &allocations_offset),
          IREE_STRUCT_FIELD_ALIGNED(
              count, iree_hal_amd_xdna_executable_storage_t,
              iree_alignof(iree_hal_amd_xdna_executable_storage_t),
              &storage_offset),
          IREE_STRUCT_FIELD_ALIGNED(function->record.binding_count, uint64_t,
                                    iree_alignof(uint64_t),
                                    &binding_addresses_offset),
          IREE_STRUCT_FIELD_ALIGNED(function->max_invocation_command_count,
                                    amdf_xdna_kernel_command_t,
                                    iree_alignof(amdf_xdna_kernel_command_t),
                                    &commands_offset),
          IREE_STRUCT_FIELD_ALIGNED(
              function->loads_pdi, iree_hal_amd_xdna_pdi_entry_t,
              iree_alignof(iree_hal_amd_xdna_pdi_entry_t), &pdi_entry_offset)));
  iree_hal_amd_xdna_invocation_t* invocation = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0, iree_allocator_malloc(function->host_allocator, size,
                                (void**)&invocation));
  invocation->function = function;
  invocation->allocations =
      (iree_hal_amd_xdna_owned_allocation_t*)((uint8_t*)invocation +
                                              allocations_offset);
  invocation->storage =
      (iree_hal_amd_xdna_executable_storage_t*)((uint8_t*)invocation +
                                                storage_offset);
  invocation->commands =
      (amdf_xdna_kernel_command_t*)((uint8_t*)invocation + commands_offset);
  invocation->command_count = 0;
  invocation->prepared_bindings.device_addresses =
      (uint64_t*)((uint8_t*)invocation + binding_addresses_offset);
  invocation->prepared_bindings.valid = false;
  if (function->loads_pdi) {
    invocation->pdi_entry =
        (iree_hal_amd_xdna_pdi_entry_t*)((uint8_t*)invocation +
                                         pdi_entry_offset);
  }
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const iree_hal_amd_xdna_allocation_plan_t* plan = &function->plans[i];
    if (function->prototype && plan->shared) {
      invocation->storage[i] = function->prototype->storage[i];
      invocation->storage[i].flags =
          IREE_HAL_AMD_XDNA_EXECUTABLE_STORAGE_FLAG_SHARED;
      continue;
    }
    iree_hal_amd_xdna_owned_allocation_t* allocation =
        &invocation->allocations[i];
    if (plan->record.domain == IREE_XDNA_ELF_ALLOCATION_DOMAIN_COMMAND) {
      status = iree_hal_amd_xdna_command_arena_allocate_range(
          function->command_arena, plan->record.byte_length,
          plan->record.alignment, &allocation->command);
      if (iree_status_is_ok(status)) {
        invocation->storage[i] = (iree_hal_amd_xdna_executable_storage_t){
            .mapping = allocation->command.contents,
            .memory = allocation->command.memory,
            .memory_byte_offset = allocation->command.memory_byte_offset,
            .device_address = allocation->command.device_address,
        };
      }
    } else {
      status = iree_hal_amd_xdna_executable_allocate_dma_storage(
          function->context, &plan->record, &allocation->memory,
          &invocation->storage[i]);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_xdna_executable_storage_load(
        function->image, function->ordinal, count, invocation->storage);
  }
  for (uint32_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    const iree_hal_amd_xdna_owned_allocation_t* allocation =
        &invocation->allocations[i];
    amdf_host_mapping_t* mapping = allocation->command.mapping
                                       ? allocation->command.mapping
                                       : allocation->memory.storage.mapping;
    if (mapping) {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          function->context->api->host_mapping_cache_control(
              mapping, AMDF_HOST_CACHE_OPERATION_FLUSH,
              invocation->storage[i].memory_byte_offset,
              invocation->storage[i].mapping.data_length),
          "host_mapping_cache_control(load)");
    }
  }
  if (iree_status_is_ok(status) && function->is_aie2_transaction) {
    status = iree_hal_amd_xdna_aie2_prepare_commands(invocation);
  } else if (iree_status_is_ok(status)) {
    status = iree_hal_amd_xdna_executable_storage_query_invocation(
        function->image, function->ordinal, count, invocation->storage,
        &invocation->commands[0]);
    if (iree_status_is_ok(status)) {
      invocation->command = invocation->commands[0];
      invocation->command_count = 1;
    }
  }
  if (iree_status_is_ok(status) && invocation->pdi_entry) {
    status = iree_hal_amd_xdna_invocation_initialize_pdi_entry(invocation);
  }
  if (iree_status_is_ok(status)) {
    *out_invocation = invocation;
  } else {
    iree_hal_amd_xdna_invocation_free(invocation);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

static iree_status_t iree_hal_amd_xdna_function_initialize(
    iree_hal_amd_xdna_executable_t* executable,
    iree_hal_amd_xdna_context_t* context,
    iree_hal_amd_xdna_command_arena_t* command_arena, uint32_t ordinal) {
  const iree_hal_amd_xdna_image_tables_t* tables =
      iree_hal_amd_xdna_image_tables(executable->image);
  iree_hal_amd_xdna_function_t* function = &executable->functions[ordinal];
  function->executable = &executable->base;
  function->context = context;
  function->host_allocator = executable->host_allocator;
  function->command_arena = command_arena;
  function->image = executable->image;
  function->ordinal = ordinal;
  function->record = iree_hal_amd_xdna_image_tables_entry(tables, ordinal);
  function->invocation = iree_hal_amd_xdna_image_tables_invocation(
      tables, function->record.first_invocation);
  function->is_aie2_transaction =
      iree_hal_amd_xdna_image_is_aie2_transaction(executable->image);
  function->max_invocation_command_count = 1;
  if (function->is_aie2_transaction) {
    const iree_xdna_transaction_image_t* product =
        iree_hal_amd_xdna_image_aie2_transaction(executable->image);
    if (product == NULL) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 transaction image view is missing");
    }
    const iree_xdna_transaction_entry_record_t product_entry =
        iree_xdna_transaction_image_entry(product, ordinal);
    if (product_entry.command_count == 0 ||
        product_entry.invocation_count == 0) {
      return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "AIE2 entry has no commands or invocations");
    }
    const iree_xdna_transaction_invocation_record_t invocation =
        iree_xdna_transaction_image_invocation(product,
                                               product_entry.first_invocation);
    const uint64_t command_end = (uint64_t)product_entry.first_command +
                                 invocation.first_command +
                                 invocation.command_count;
    if (invocation.command_count == 0 ||
        invocation.command_count > IREE_XDNA_TRANSACTION_MAX_CHAIN_COMMANDS ||
        command_end > product->header.command_count) {
      return iree_make_status(
          IREE_STATUS_FAILED_PRECONDITION,
          "AIE2 establishing invocation chain is outside the product limits");
    }
    function->aie2_command_offset =
        product_entry.first_command + invocation.first_command;
    function->aie2_command_count = invocation.command_count;
    function->max_invocation_command_count = invocation.command_count;
  }
  if (function->record.binding_count > UINT16_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "XDNA entry exceeds HAL binding count limit");
  }
  const uint32_t count = function->record.allocation_use_count;
  iree_host_size_t plans_size = 0;
  IREE_RETURN_IF_ERROR(IREE_STRUCT_LAYOUT(
      0, &plans_size,
      IREE_STRUCT_FIELD_FAM(count, iree_hal_amd_xdna_allocation_plan_t)));
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      executable->host_allocator, plans_size, (void**)&function->plans));
  for (uint32_t i = 0; i < count; ++i) {
    iree_hal_amd_xdna_allocation_plan_t* plan = &function->plans[i];
    const uint32_t allocation_ordinal =
        iree_hal_amd_xdna_image_tables_allocation_use(
            tables, function->record.first_allocation_use + i);
    plan->record =
        iree_hal_amd_xdna_image_tables_allocation(tables, allocation_ordinal);
    plan->shared = iree_any_bit_set(plan->record.flags,
                                    IREE_XDNA_ELF_ALLOCATION_FLAG_IMMUTABLE);
    plan->patches.begin = UINT64_MAX;
  }
  // Immutable bytes containing a private allocation's address are themselves
  // private. Compute this transitive closure once, before any storage exists.
  bool changed = true;
  while (changed) {
    changed = false;
    for (uint32_t i = 0; i < function->record.static_relocation_count; ++i) {
      const iree_xdna_elf_relocation_record_t relocation =
          iree_hal_amd_xdna_image_tables_relocation(
              tables, function->record.first_static_relocation + i);
      iree_hal_amd_xdna_allocation_plan_t* destination =
          &function->plans[relocation.destination_use];
      if (relocation.kind == IREE_HAL_AMD_XDNA_RELOCATION_PDI_ADDRESS_64) {
        function->loads_pdi = true;
      }
      if (destination->shared &&
          !function->plans[relocation.source_ordinal].shared) {
        destination->shared = false;
        changed = true;
      }
    }
  }
  for (uint32_t i = 0; i < function->record.dynamic_relocation_count; ++i) {
    const iree_xdna_elf_relocation_record_t relocation =
        iree_hal_amd_xdna_image_tables_relocation(
            tables, function->record.first_dynamic_relocation + i);
    iree_hal_amd_xdna_allocation_plan_t* plan =
        &function->plans[relocation.destination_use];
    plan->patches.begin = iree_min(plan->patches.begin, relocation.byte_offset);
    plan->patches.end = iree_max(plan->patches.end, relocation.byte_offset + 8);
  }
  if (function->loads_pdi) {
    const uint64_t entry_length = (uint64_t)function->invocation.byte_length +
                                  IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE;
    if (entry_length > UINT32_MAX ||
        entry_length > context->device_info.instruction.maximum_byte_length) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "AIE entry exceeds the instruction length limit");
    }
    if (!executable->entry_pdi.memory) {
      IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_executable_initialize_entry_pdi(
          executable, context));
    }
  }
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_xdna_invocation_allocate(function, &function->prototype));
  function->invocations = function->prototype;
  function->available = function->prototype;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_xdna_executable_create(
    const iree_hal_queue_family_t* family, iree_hal_amd_xdna_context_t* context,
    iree_hal_amd_xdna_command_arena_t* command_arena,
    const iree_hal_executable_load_params_t* params,
    iree_allocator_t host_allocator, iree_hal_executable_t** out_executable) {
  *out_executable = NULL;
  if (params->constant_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "XDNA images have no load-time constants");
  }
  iree_hal_amd_xdna_executable_t* executable = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*executable), (void**)&executable));
  iree_hal_executable_initialize(family, &iree_hal_amd_xdna_executable_vtable,
                                 &executable->base);
  executable->host_allocator = host_allocator;
  executable->command_arena = command_arena;
  executable->profile_id = iree_atomic_fetch_add(
      &iree_hal_amd_xdna_next_executable_id, 1, iree_memory_order_relaxed);
  iree_byte_span_t source = {NULL, params->executable_data.data_length};
  iree_status_t status = iree_allocator_clone(
      host_allocator, params->executable_data, (void**)&source.data);
  iree_byte_sequence_t* sequence = NULL;
  if (iree_status_is_ok(status)) {
    status = iree_byte_sequence_create_from_span_move(&source, host_allocator,
                                                      &sequence);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_xdna_image_allocate(
        sequence, &context->target, host_allocator, &executable->image);
  }
  iree_byte_sequence_release(sequence);
  iree_allocator_free(host_allocator, source.data);
  if (iree_status_is_ok(status)) {
    executable->function_count =
        iree_hal_amd_xdna_image_tables(executable->image)->header.entry_count;
    iree_host_size_t functions_size = 0;
    status =
        IREE_STRUCT_LAYOUT(0, &functions_size,
                           IREE_STRUCT_FIELD_FAM(executable->function_count,
                                                 iree_hal_amd_xdna_function_t));
    if (iree_status_is_ok(status)) {
      status = iree_allocator_malloc(host_allocator, functions_size,
                                     (void**)&executable->functions);
    }
  }
  if (iree_status_is_ok(status)) {
    for (uint32_t i = 0; i < executable->function_count; ++i) {
      iree_slim_mutex_initialize(&executable->functions[i].pool_mutex);
    }
  }
  for (uint32_t i = 0;
       i < executable->function_count && iree_status_is_ok(status); ++i) {
    status = iree_hal_amd_xdna_function_initialize(executable, context,
                                                   command_arena, i);
  }
  if (iree_status_is_ok(status)) {
    *out_executable = &executable->base;
  } else {
    iree_hal_executable_release(&executable->base);
  }
  return status;
}

iree_status_t iree_hal_amd_xdna_executable_lookup(
    iree_hal_executable_t* base, iree_hal_executable_function_t token,
    iree_hal_amd_xdna_function_t** out_function) {
  iree_hal_amd_xdna_executable_t* executable =
      (iree_hal_amd_xdna_executable_t*)base;
  if (!iree_hal_executable_function_is_index_in_range(
          token, executable->function_count)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "XDNA function token is out of range");
  }
  *out_function =
      &executable->functions[iree_hal_executable_function_index(token)];
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_executable_capture_binding(
    const iree_hal_queue_family_t* family, uint32_t binding_ordinal,
    const iree_xdna_elf_binding_record_t* contract,
    iree_hal_buffer_ref_t buffer_ref,
    iree_hal_amd_xdna_executable_binding_t* out_binding) {
  *out_binding = (iree_hal_amd_xdna_executable_binding_t){0};
  if (buffer_ref.reserved != 0 || buffer_ref.buffer_slot != 0 ||
      !buffer_ref.buffer) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "XDNA binding %u must be a direct non-null buffer reference",
        binding_ordinal);
  }

  iree_device_size_t resource_byte_offset = 0;
  iree_device_size_t resource_byte_length = 0;
  IREE_RETURN_IF_ERROR(iree_hal_buffer_calculate_range(
      /*base_offset=*/0, iree_hal_buffer_byte_length(buffer_ref.buffer),
      buffer_ref.offset, buffer_ref.length, &resource_byte_offset,
      &resource_byte_length));
  const iree_hal_buffer_usage_t required_usage =
      iree_hal_amd_xdna_required_binding_usage(contract->access);
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_family_usage(
      buffer_ref.buffer, family, required_usage));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_access(
      iree_hal_buffer_allowed_access(buffer_ref.buffer),
      iree_hal_amd_xdna_required_binding_access(contract->access)));
  IREE_RETURN_IF_ERROR(iree_hal_buffer_validate_memory_type(
      iree_hal_buffer_memory_type(buffer_ref.buffer),
      iree_hal_amd_xdna_required_binding_memory_type(contract)));

  if (resource_byte_offset < contract->minimum_byte_offset ||
      resource_byte_offset > contract->maximum_byte_offset) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "XDNA binding %u offset %" PRIu64
                            " is outside [%" PRIu64 ", %" PRIu64 "]",
                            binding_ordinal, (uint64_t)resource_byte_offset,
                            contract->minimum_byte_offset,
                            contract->maximum_byte_offset);
  }
  if (resource_byte_length < contract->minimum_byte_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "XDNA binding %u length %" PRIu64
                            " is smaller than required %" PRIu64,
                            binding_ordinal, (uint64_t)resource_byte_length,
                            contract->minimum_byte_length);
  }

  iree_hal_buffer_native_binding_slot_t slot;
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_buffer_resolve_binding_slot(
      family, buffer_ref.buffer, &slot));
  buffer_ref.offset = resource_byte_offset;
  buffer_ref.length = resource_byte_length;
  *out_binding = (iree_hal_amd_xdna_executable_binding_t){
      .buffer_ref = buffer_ref,
      .slot = slot,
      .byte_length = resource_byte_length,
  };
  return iree_ok_status();
}

iree_host_size_t iree_hal_amd_xdna_function_binding_count(
    const iree_hal_amd_xdna_function_t* function) {
  return function->record.binding_count;
}

bool iree_hal_amd_xdna_function_is_aie2_transaction(
    const iree_hal_amd_xdna_function_t* function) {
  return function->is_aie2_transaction;
}

uint32_t iree_hal_amd_xdna_function_maximum_command_count(
    const iree_hal_amd_xdna_function_t* function) {
  return function->max_invocation_command_count;
}

bool iree_hal_amd_xdna_invocation_has_pdi_entry(
    const iree_hal_amd_xdna_invocation_t* invocation) {
  return invocation->pdi_entry != NULL;
}

uint32_t iree_hal_amd_xdna_invocation_command_count(
    const iree_hal_amd_xdna_invocation_t* invocation) {
  return invocation->command_count;
}

const amdf_xdna_kernel_command_t* iree_hal_amd_xdna_invocation_commands(
    const iree_hal_amd_xdna_invocation_t* invocation) {
  return invocation->commands;
}

uint32_t iree_hal_amd_xdna_function_controller_mask(
    const iree_hal_amd_xdna_function_t* function) {
  return function->prototype->command.controller_mask;
}

bool iree_hal_amd_xdna_function_uses_binding(
    const iree_hal_amd_xdna_function_t* function, uint32_t ordinal) {
  return iree_hal_amd_xdna_image_tables_binding(
             iree_hal_amd_xdna_image_tables(function->image),
             function->record.first_binding + ordinal)
             .kind != IREE_XDNA_ELF_BINDING_KIND_NONE;
}

iree_status_t iree_hal_amd_xdna_function_capture_binding(
    iree_hal_amd_xdna_function_t* function,
    const iree_hal_queue_family_t* family, uint32_t ordinal,
    iree_hal_buffer_ref_t reference,
    iree_hal_amd_xdna_executable_binding_t* out_binding) {
  const iree_xdna_elf_binding_record_t contract =
      iree_hal_amd_xdna_image_tables_binding(
          iree_hal_amd_xdna_image_tables(function->image),
          function->record.first_binding + ordinal);
  return iree_hal_amd_xdna_executable_capture_binding(
      family, ordinal, &contract, reference, out_binding);
}

iree_status_t iree_hal_amd_xdna_executable_resolve(
    iree_hal_executable_t* executable, iree_hal_executable_function_t token,
    iree_hal_buffer_ref_list_t bindings,
    iree_hal_amd_xdna_executable_binding_t* out_bindings,
    iree_hal_amd_xdna_function_t** out_function) {
  iree_hal_amd_xdna_function_t* function = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_xdna_executable_lookup(executable, token, &function));
  if (bindings.count != function->record.binding_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "XDNA function requires %u bindings",
                            function->record.binding_count);
  }
  const iree_hal_amd_xdna_image_tables_t* tables =
      iree_hal_amd_xdna_image_tables(function->image);
  for (uint32_t i = 0; i < bindings.count; ++i) {
    const iree_xdna_elf_binding_record_t contract =
        iree_hal_amd_xdna_image_tables_binding(
            tables, function->record.first_binding + i);
    out_bindings[i] = (iree_hal_amd_xdna_executable_binding_t){0};
    if (contract.kind == IREE_XDNA_ELF_BINDING_KIND_NONE) {
      continue;
    }
    IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_executable_capture_binding(
        iree_hal_executable_queue_family(executable), i, &contract,
        bindings.values[i], &out_bindings[i]));
  }
  *out_function = function;
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_function_resolve_binding_addresses(
    iree_hal_amd_xdna_function_t* function,
    iree_hal_amd_xdna_executable_binding_t* bindings) {
  const iree_hal_amd_xdna_image_tables_t* tables =
      iree_hal_amd_xdna_image_tables(function->image);
  for (uint32_t i = 0; i < function->record.binding_count; ++i) {
    const iree_xdna_elf_binding_record_t contract =
        iree_hal_amd_xdna_image_tables_binding(
            tables, function->record.first_binding + i);
    if (contract.kind == IREE_XDNA_ELF_BINDING_KIND_NONE) {
      continue;
    }
    iree_hal_amd_xdna_executable_binding_t* binding = &bindings[i];
    IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_buffer_load_device_address(
        binding->buffer_ref, binding->slot, &binding->device_address));
    if ((binding->device_address & (contract.minimum_alignment - 1)) != 0) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "XDNA binding %u device address 0x%" PRIx64
                              " does not satisfy %" PRIu64 "-byte alignment",
                              i, binding->device_address,
                              contract.minimum_alignment);
    }
    if (binding->byte_length != 0 &&
        binding->device_address > UINT64_MAX - (binding->byte_length - 1)) {
      return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                              "XDNA binding %u native range overflows", i);
    }
  }
  for (uint32_t i = 0; i < function->record.dynamic_relocation_count; ++i) {
    const iree_xdna_elf_relocation_record_t relocation =
        iree_hal_amd_xdna_image_tables_relocation(
            tables, function->record.first_dynamic_relocation + i);
    IREE_RETURN_IF_ERROR(
        iree_hal_amd_xdna_executable_storage_validate_relocation(
            &relocation, bindings[relocation.source_ordinal].device_address));
  }
  return iree_ok_status();
}

void iree_hal_amd_xdna_invocation_release(
    iree_hal_amd_xdna_invocation_t* invocation) {
  if (!invocation) {
    return;
  }
  iree_hal_amd_xdna_function_t* function = invocation->function;
  iree_slim_mutex_lock(&function->pool_mutex);
  invocation->next_available = function->available;
  function->available = invocation;
  iree_slim_mutex_unlock(&function->pool_mutex);
}

// Returns true when |invocation| already contains the exact dynamic addresses
// required by |bindings|. Available manifestations are inspected under the
// function pool mutex; an acquired manifestation is exclusively caller-owned.
static bool iree_hal_amd_xdna_invocation_bindings_match(
    const iree_hal_amd_xdna_invocation_t* invocation,
    const iree_hal_amd_xdna_executable_binding_t* bindings) {
  const iree_hal_amd_xdna_function_t* function = invocation->function;
  if (!invocation->prepared_bindings.valid) {
    return false;
  }
  for (uint32_t i = 0; i < function->record.binding_count; ++i) {
    if (invocation->prepared_bindings.device_addresses[i] !=
        bindings[i].device_address) {
      return false;
    }
  }
  return true;
}

// Acquires an available manifestation, favoring an exact prepared binding
// match. Stable workloads hit the list head; a mismatch scans only the bounded
// set of retired manifestations before falling back to repatching the head.
static iree_hal_amd_xdna_invocation_t*
iree_hal_amd_xdna_function_acquire_invocation(
    iree_hal_amd_xdna_function_t* function,
    const iree_hal_amd_xdna_executable_binding_t* bindings) {
  iree_slim_mutex_lock(&function->pool_mutex);
  iree_hal_amd_xdna_invocation_t* invocation = function->available;
  iree_hal_amd_xdna_invocation_t* previous = NULL;
  if (function->record.dynamic_relocation_count && invocation &&
      !iree_hal_amd_xdna_invocation_bindings_match(invocation, bindings)) {
    iree_hal_amd_xdna_invocation_t* candidate = invocation->next_available;
    iree_hal_amd_xdna_invocation_t* candidate_previous = invocation;
    while (candidate &&
           !iree_hal_amd_xdna_invocation_bindings_match(candidate, bindings)) {
      candidate_previous = candidate;
      candidate = candidate->next_available;
    }
    if (candidate) {
      invocation = candidate;
      previous = candidate_previous;
    }
  }
  if (invocation) {
    if (previous) {
      previous->next_available = invocation->next_available;
    } else {
      function->available = invocation->next_available;
    }
    invocation->next_available = NULL;
  }
  iree_slim_mutex_unlock(&function->pool_mutex);
  return invocation;
}

iree_status_t iree_hal_amd_xdna_function_prepare(
    iree_hal_amd_xdna_function_t* function,
    iree_hal_amd_xdna_executable_binding_t* bindings,
    iree_hal_amd_xdna_invocation_t** out_invocation,
    amdf_xdna_kernel_command_t* out_command) {
  IREE_TRACE_ZONE_BEGIN(z0);
  IREE_TRACE({
    const iree_string_view_t name = iree_hal_amd_xdna_image_tables_entry_name(
        iree_hal_amd_xdna_image_tables(function->image), &function->record);
    IREE_TRACE_ZONE_APPEND_TEXT(z0, name.data, name.size);
  });
  IREE_TRACE_ZONE_APPEND_VALUE_I64(
      z0, ((iree_hal_amd_xdna_executable_t*)function->executable)->profile_id);
  *out_invocation = NULL;
  IREE_RETURN_AND_END_ZONE_IF_ERROR(
      z0,
      iree_hal_amd_xdna_function_resolve_binding_addresses(function, bindings));
  iree_hal_amd_xdna_invocation_t* invocation =
      iree_hal_amd_xdna_function_acquire_invocation(function, bindings);
  if (!invocation) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_hal_amd_xdna_invocation_allocate(function, &invocation));
    iree_slim_mutex_lock(&function->pool_mutex);
    invocation->next = function->invocations;
    function->invocations = invocation;
    iree_slim_mutex_unlock(&function->pool_mutex);
  }
  iree_status_t status = iree_ok_status();
  const bool requires_patch =
      function->record.dynamic_relocation_count &&
      !iree_hal_amd_xdna_invocation_bindings_match(invocation, bindings);
  if (requires_patch) {
    IREE_TRACE_ZONE_BEGIN_NAMED(z1, "iree_hal_amd_xdna_patch_bindings");
    IREE_TRACE_ZONE_APPEND_VALUE_I64(z1,
                                     function->record.dynamic_relocation_count);
    // The bytes cease to represent the prior tuple as soon as patching begins.
    // Leave the manifestation invalid unless all cache publication succeeds.
    invocation->prepared_bindings.valid = false;
    if (invocation->measurement) {
      invocation->measurement->bindings_valid = false;
    }
    if (invocation->pdi_entry) {
      invocation->pdi_entry->bindings_valid = false;
    }
    iree_hal_amd_xdna_executable_storage_patch(
        function->image, function->ordinal, invocation->storage, bindings);
    for (uint32_t i = 0;
         i < function->record.allocation_use_count && iree_status_is_ok(status);
         ++i) {
      const iree_hal_amd_xdna_allocation_plan_t* plan = &function->plans[i];
      if (plan->patches.end) {
        const iree_hal_amd_xdna_owned_allocation_t* allocation =
            &invocation->allocations[i];
        amdf_host_mapping_t* mapping = allocation->command.mapping
                                           ? allocation->command.mapping
                                           : allocation->memory.storage.mapping;
        status = IREE_HAL_AMD_STATUS_FROM_AMDF(
            function->context->api->host_mapping_cache_control(
                mapping, AMDF_HOST_CACHE_OPERATION_FLUSH,
                invocation->storage[i].memory_byte_offset + plan->patches.begin,
                plan->patches.end - plan->patches.begin),
            "host_mapping_cache_control(bind)");
      }
    }
    if (iree_status_is_ok(status)) {
      for (uint32_t i = 0; i < function->record.binding_count; ++i) {
        invocation->prepared_bindings.device_addresses[i] =
            bindings[i].device_address;
      }
      invocation->prepared_bindings.valid = true;
    }
    IREE_TRACE_ZONE_END(z1);
  } else {
    IREE_TRACE_ZONE_APPEND_TEXT(z0, "bindings unchanged");
  }
  if (iree_status_is_ok(status)) {
    *out_invocation = invocation;
    *out_command = invocation->command;
  } else {
    iree_hal_amd_xdna_invocation_release(invocation);
  }
  IREE_TRACE_ZONE_END(z0);
  return status;
}

// Copies only the dynamic address fields when this form's binding tuple has
// changed. The executable's PDI and all static controller bytes stay immutable.
static iree_status_t iree_hal_amd_xdna_invocation_bind_pdi_entry(
    iree_hal_amd_xdna_invocation_t* invocation) {
  iree_hal_amd_xdna_function_t* function = invocation->function;
  const iree_hal_amd_xdna_image_tables_t* tables =
      iree_hal_amd_xdna_image_tables(function->image);
  const uint32_t use = function->invocation.allocation_use;
  const uint8_t* original = invocation->storage[use].mapping.data;
  iree_hal_amd_xdna_command_allocation_t* allocation =
      &invocation->pdi_entry->allocation;
  // A standalone group owns a complete controller transaction. Its binding
  // offsets are relative to that transaction, all in the same allocation.
  uint8_t* shifted =
      allocation->contents.data + IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE;
  for (uint32_t i = 0; i < function->record.dynamic_relocation_count; ++i) {
    const iree_xdna_elf_relocation_record_t patch =
        iree_hal_amd_xdna_image_tables_relocation(
            tables, function->record.first_dynamic_relocation + i);
    memcpy(shifted + patch.byte_offset, original + patch.byte_offset,
           sizeof(uint64_t));
  }
  const iree_hal_amd_xdna_allocation_plan_t* plan = &function->plans[use];
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      function->context->api->host_mapping_cache_control(
          allocation->mapping, AMDF_HOST_CACHE_OPERATION_FLUSH,
          allocation->memory_byte_offset + IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE +
              plan->patches.begin,
          plan->patches.end - plan->patches.begin),
      "host_mapping_cache_control(PDI entry bindings)"));
  invocation->pdi_entry->bindings_valid = true;
  return iree_ok_status();
}

iree_status_t iree_hal_amd_xdna_invocations_prepare_entry(
    uint32_t count, iree_hal_amd_xdna_invocation_t* const* invocations,
    amdf_xdna_kernel_command_t* commands, bool* needs_pdi_entry) {
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0; i < count && iree_status_is_ok(status); ++i) {
    iree_hal_amd_xdna_invocation_t* invocation = invocations[i];
    iree_hal_amd_xdna_pdi_entry_t* entry = invocation->pdi_entry;
    if (entry) {
      if (*needs_pdi_entry) {
        if (!entry->bindings_valid) {
          status = iree_hal_amd_xdna_invocation_bind_pdi_entry(invocation);
        }
        commands[i] = (amdf_xdna_kernel_command_t){
            .memory = entry->allocation.memory,
            .byte_offset = entry->allocation.memory_byte_offset,
            .byte_length = invocation->command.byte_length +
                           IREE_HAL_AMD_XDNA_LOAD_PDI_SIZE,
        };
      } else {
        commands[i] = invocation->command;
      }
    }
    *needs_pdi_entry = !entry;
  }
  return status;
}

iree_status_t iree_hal_amd_xdna_invocation_prepare_measurement(
    iree_hal_amd_xdna_invocation_t* invocation,
    amdf_xdna_kernel_command_t* out_command) {
  iree_hal_amd_xdna_function_t* function = invocation->function;
  const iree_xdna_elf_invocation_record_t* range = &function->invocation;
  if (!range->measurement.begin) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "XDNA function has no declared timer interval");
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  const uint8_t* command =
      invocation->storage[range->allocation_use].mapping.data +
      range->byte_offset;
  iree_hal_amd_xdna_invocation_measurement_t* measurement =
      invocation->measurement;
  iree_byte_span_t changed = iree_byte_span_empty();
  if (!measurement) {
    IREE_TRACE_ZONE_APPEND_TEXT(z0, "grow measurement storage");
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, iree_allocator_malloc(function->host_allocator,
                                  sizeof(*measurement), (void**)&measurement));
    iree_status_t status = iree_hal_amd_xdna_command_arena_allocate_range(
        function->command_arena,
        range->byte_length + IREE_HAL_AMD_XDNA_MEASUREMENT_EXTRA_BYTES,
        function->plans[range->allocation_use].record.alignment,
        &measurement->allocation);
    if (iree_status_is_ok(status)) {
      status = iree_hal_amd_xdna_executable_measurement_initialize(
          range, command, measurement->allocation.contents.data);
    }
    if (iree_status_is_ok(status)) {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          function->context->api->host_mapping_cache_control(
              measurement->allocation.mapping, AMDF_HOST_CACHE_OPERATION_FLUSH,
              measurement->allocation.memory_byte_offset,
              measurement->allocation.contents.data_length),
          "host_mapping_cache_control(measurement)");
    }
    if (!iree_status_is_ok(status)) {
      iree_hal_amd_xdna_command_arena_release(function->command_arena,
                                              &measurement->allocation);
      iree_allocator_free(function->host_allocator, measurement);
      IREE_TRACE_ZONE_END(z0);
      return status;
    }
    measurement->command = (amdf_xdna_kernel_command_t){
        .memory = measurement->allocation.memory,
        .byte_offset = measurement->allocation.memory_byte_offset,
        .byte_length = measurement->allocation.contents.data_length,
    };
    invocation->measurement = measurement;
  } else if (!measurement->bindings_valid) {
    IREE_TRACE_ZONE_APPEND_TEXT(z0, "patch measured bindings");
    changed = iree_hal_amd_xdna_executable_measurement_patch(
        iree_hal_amd_xdna_image_tables(function->image), &function->record,
        range, command, measurement->allocation.contents.data);
  }
  if (changed.data_length) {
    IREE_RETURN_AND_END_ZONE_IF_ERROR(
        z0, IREE_HAL_AMD_STATUS_FROM_AMDF(
                function->context->api->host_mapping_cache_control(
                    measurement->allocation.mapping,
                    AMDF_HOST_CACHE_OPERATION_FLUSH,
                    measurement->allocation.memory_byte_offset +
                        (changed.data - measurement->allocation.contents.data),
                    changed.data_length),
                "host_mapping_cache_control(measurement)"));
  }
  measurement->bindings_valid = true;
  *out_command = measurement->command;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_host_size_t iree_hal_amd_xdna_executable_function_count(
    iree_hal_executable_t* executable) {
  return ((iree_hal_amd_xdna_executable_t*)executable)->function_count;
}

static iree_status_t iree_hal_amd_xdna_executable_function_info(
    iree_hal_executable_t* executable, iree_hal_executable_function_t token,
    iree_hal_executable_function_info_t* out_info) {
  iree_hal_amd_xdna_function_t* function = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_xdna_executable_lookup(executable, token, &function));
  *out_info = (iree_hal_executable_function_info_t){
      .name = iree_hal_amd_xdna_image_tables_entry_name(
          iree_hal_amd_xdna_image_tables(function->image), &function->record),
      .binding_count = function->record.binding_count,
      .parameter_count = function->record.binding_count,
      .maximum_workgroup_invocations = 1,
      .workgroup_size = {1, 1, 1},
  };
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_executable_function_parameters(
    iree_hal_executable_t* executable, iree_hal_executable_function_t token,
    iree_host_size_t capacity,
    iree_hal_executable_function_parameter_t* out_parameters) {
  iree_hal_amd_xdna_function_t* function = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_xdna_executable_lookup(executable, token, &function));
  if (capacity < function->record.binding_count) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE);
  }
  for (uint32_t i = 0; i < function->record.binding_count; ++i) {
    out_parameters[i] = (iree_hal_executable_function_parameter_t){
        .type = IREE_HAL_EXECUTABLE_FUNCTION_PARAMETER_TYPE_BINDING,
        .offset = i,
    };
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_executable_lookup_function_by_name(
    iree_hal_executable_t* base, iree_string_view_t name,
    iree_hal_executable_function_t* out_function) {
  iree_hal_amd_xdna_executable_t* executable =
      (iree_hal_amd_xdna_executable_t*)base;
  uint32_t ordinal = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_amd_xdna_image_find_entry(executable->image, name, &ordinal));
  *out_function = iree_hal_executable_function_from_index(ordinal);
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_executable_try_lookup_global_by_name(
    iree_hal_executable_t* executable, iree_string_view_t name, bool* out_found,
    iree_hal_executable_global_t* out_global) {
  *out_found = false;
  *out_global = iree_hal_executable_global_invalid();
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_executable_global_info(
    iree_hal_executable_t* executable, iree_hal_executable_global_t global,
    iree_hal_executable_global_info_t* out_info) {
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "XDNA image has no HAL globals");
}

static iree_status_t iree_hal_amd_xdna_executable_global_buffer(
    iree_hal_executable_t* executable, iree_hal_executable_global_t global,
    iree_hal_buffer_t** out_buffer) {
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "XDNA image has no HAL globals");
}

static const iree_hal_executable_vtable_t iree_hal_amd_xdna_executable_vtable =
    {
        .destroy = iree_hal_amd_xdna_executable_destroy,
        .function_count = iree_hal_amd_xdna_executable_function_count,
        .function_info = iree_hal_amd_xdna_executable_function_info,
        .function_parameters = iree_hal_amd_xdna_executable_function_parameters,
        .lookup_function_by_name =
            iree_hal_amd_xdna_executable_lookup_function_by_name,
        .try_lookup_global_by_name =
            iree_hal_amd_xdna_executable_try_lookup_global_by_name,
        .global_info = iree_hal_amd_xdna_executable_global_info,
        .global_buffer = iree_hal_amd_xdna_executable_global_buffer,
};

iree_hal_amd_xdna_invocation_info_t iree_hal_amd_xdna_invocation_info(
    const iree_hal_amd_xdna_invocation_t* invocation) {
  const iree_hal_amd_xdna_function_t* function = invocation->function;
  const iree_hal_amd_xdna_executable_t* executable =
      (const iree_hal_amd_xdna_executable_t*)function->executable;
  return (iree_hal_amd_xdna_invocation_info_t){
      .executable = function->executable,
      .executable_id = executable->profile_id,
      .function_ordinal = function->ordinal,
      .name = iree_hal_amd_xdna_image_tables_entry_name(
          iree_hal_amd_xdna_image_tables(function->image), &function->record),
  };
}

bool iree_hal_amd_xdna_invocation_is_measured(
    const iree_hal_amd_xdna_invocation_t* invocation,
    const amdf_xdna_kernel_command_t* command) {
  return invocation->measurement &&
         command->memory == invocation->measurement->command.memory &&
         command->byte_offset == invocation->measurement->command.byte_offset;
}
