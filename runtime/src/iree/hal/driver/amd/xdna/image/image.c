// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/xdna/image/image.h"

#include <string.h>

#include "iree/hal/driver/amd/xdna/image/aie_full_elf.h"
#include "iree/hal/driver/amd/xdna/image/directory.h"
#include "iree/hal/driver/amd/xdna/image/validation.h"

struct iree_hal_amd_xdna_image_t {
  // Allocator owning the image and its execution tables.
  iree_allocator_t host_allocator;
  // Retained source of the payload ranges described by the tables.
  iree_byte_sequence_t* source;
  // Admitted execution metadata.
  iree_hal_amd_xdna_image_tables_t tables;
  // True for a non-ELF AIE2 transaction product.
  bool is_aie2_transaction;
  // Borrowed validated transaction product view.
  iree_xdna_transaction_image_t aie2;
  // Contiguous copy of a non-contiguous source sequence, when needed.
  uint8_t* aie2_storage_copy;
};

static iree_xdna_transaction_target_t
iree_hal_amd_xdna_image_transaction_target(
    const iree_hal_amd_xdna_image_target_t* target) {
  return (iree_xdna_transaction_target_t){
      .target_generation = target->identity.target_generation,
      .device_profile_revision = target->identity.device_profile_revision,
      .device_profile_id = target->identity.device_profile_id,
      .firmware_abi_id = target->identity.firmware_abi_id,
      .column_count = target->context.column_count,
      .row_count = target->context.row_count,
      .instruction_alignment = target->instruction_alignment,
      .instruction_byte_length_granularity = target->instruction_granularity,
      .dma_address_bias = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIAS,
      .dma_address_bit_count = IREE_XDNA_TRANSACTION_DMA_ADDRESS_BIT_COUNT,
  };
}

// Populates the ELF-shaped execution tables used by shared storage and
// binding code from a validated AIE2 transaction product. The original
// product view is retained separately for chain command resolution.
static iree_status_t iree_hal_amd_xdna_image_bridge_aie2_product(
    const iree_xdna_transaction_image_t* product, iree_allocator_t allocator,
    iree_hal_amd_xdna_image_tables_t* out_tables) {
  const iree_xdna_transaction_header_t* product_header = &product->header;
  const iree_xdna_elf_header_record_t header = {
      .magic = IREE_XDNA_ELF_METADATA_MAGIC,
      .version = IREE_XDNA_ELF_METADATA_VERSION,
      .native_encoding = IREE_XDNA_ELF_NATIVE_TRANSACTION_0_1,
      .target_generation = product_header->target_generation,
      .device_profile_revision = product_header->device_profile_revision,
      .device_profile_id = product_header->device_profile_id,
      .firmware_abi_id = product_header->firmware_abi_id,
      .column_count = product_header->required_column_count,
      .row_count = product_header->required_row_count,
      .allocation_count = product_header->allocation_count,
      .allocation_use_count = product_header->allocation_use_count,
      .entry_count = product_header->entry_count,
      .binding_count = product_header->binding_count,
      .relocation_count = product_header->relocation_count,
      .invocation_count = product_header->invocation_count,
      .string_byte_length = product_header->string_byte_length,
  };
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_image_tables_initialize(
      &header, product_header->load_count, allocator, out_tables));
  for (uint32_t i = 0; i < product_header->allocation_count; ++i) {
    const iree_xdna_transaction_allocation_record_t source =
        iree_xdna_transaction_image_allocation(product, i);
    out_tables->allocations[i] = (iree_xdna_elf_allocation_record_t){
        .domain = source.domain,
        .flags = source.flags,
        .byte_length = source.byte_length,
        .alignment = source.alignment,
        .first_load = source.first_load,
        .load_count = source.load_count,
    };
  }
  for (uint32_t i = 0; i < product_header->allocation_use_count; ++i) {
    out_tables->allocation_uses[i] =
        iree_xdna_transaction_image_allocation_use(product, i);
  }
  for (uint32_t i = 0; i < product_header->load_count; ++i) {
    const iree_xdna_transaction_load_record_t source =
        iree_xdna_transaction_image_load(product, i);
    out_tables->loads[i] = (iree_hal_amd_xdna_image_load_t){
        .source_offset = (uint32_t)(product->payload - product->storage) +
                         source.source_offset,
        .destination_offset = source.destination_offset,
        .file_size = source.file_size,
        .memory_size = source.memory_size,
    };
  }
  for (uint32_t i = 0; i < product_header->entry_count; ++i) {
    const iree_xdna_transaction_entry_record_t source =
        iree_xdna_transaction_image_entry(product, i);
    out_tables->entries[i] = (iree_xdna_elf_entry_record_t){
        .name_offset = source.name_offset,
        .name_length = source.name_length,
        .first_allocation_use = source.first_allocation_use,
        .allocation_use_count = source.allocation_use_count,
        .first_binding = source.first_binding,
        .binding_count = source.binding_count,
        .first_static_relocation = source.first_static_relocation,
        .static_relocation_count = source.static_relocation_count,
        .first_dynamic_relocation = source.first_dynamic_relocation,
        .dynamic_relocation_count = source.dynamic_relocation_count,
        .first_invocation = source.first_invocation,
        .invocation_count = source.invocation_count,
    };
    // The ELF-shaped invocation table stores the first command of each AIE2
    // invocation chain for compatibility with shared storage/measurement code.
    for (uint32_t j = 0; j < source.invocation_count; ++j) {
      const iree_xdna_transaction_invocation_record_t invocation =
          iree_xdna_transaction_image_invocation(product,
                                                 source.first_invocation + j);
      const iree_xdna_transaction_command_record_t command =
          iree_xdna_transaction_image_command(
              product, source.first_command + invocation.first_command);
      out_tables->invocations[source.first_invocation + j] =
          (iree_xdna_elf_invocation_record_t){
              .allocation_use = command.allocation_use,
              .byte_offset = command.byte_offset,
              .byte_length = command.byte_length,
              .next_invocation = invocation.next_invocation,
      };
    }
  }
  for (uint32_t i = 0; i < product_header->binding_count; ++i) {
    const iree_xdna_transaction_binding_record_t source =
        iree_xdna_transaction_image_binding(product, i);
    out_tables->bindings[i] = (iree_xdna_elf_binding_record_t){
        .kind = source.kind,
        .address_space = source.address_space,
        .access = source.access,
        .usage = source.usage,
        .minimum_byte_length = source.minimum_byte_length,
        .minimum_alignment = source.minimum_alignment,
        .minimum_byte_offset = source.minimum_byte_offset,
        .maximum_byte_offset = source.maximum_byte_offset,
    };
  }
  for (uint32_t i = 0; i < product_header->relocation_count; ++i) {
    const iree_xdna_transaction_relocation_record_t source =
        iree_xdna_transaction_image_relocation(product, i);
    out_tables->relocations[i] = (iree_xdna_elf_relocation_record_t){
        .destination_use = source.destination_use,
        .source_ordinal = source.source_ordinal,
        .byte_offset = source.byte_offset,
        .kind =
            source.kind == IREE_XDNA_TRANSACTION_RELOCATION_KIND_DMA_ADDRESS_48
                ? IREE_XDNA_ELF_RELOCATION_KIND_SHIM_ADDRESS
                : source.kind,
        .addend = source.addend,
        .minimum_value = source.minimum_value,
        .maximum_value = source.maximum_value,
        .alignment = source.alignment,
    };
  }
  memcpy(out_tables->strings, product->names,
         product_header->string_byte_length);
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_xdna_image_read_transaction_product(
    iree_byte_sequence_t* source,
    const iree_hal_amd_xdna_image_target_t* target, iree_allocator_t allocator,
    iree_hal_amd_xdna_image_t* image) {
  const uint64_t source_length = iree_byte_sequence_length(source);
  if (source_length > SIZE_MAX) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "XDNA transaction image is too large");
  }
  iree_const_byte_span_t source_span = iree_const_byte_span_empty();
  if (!iree_byte_sequence_try_get_contiguous_span(source, &source_span)) {
    uint8_t* copy = NULL;
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_uninitialized(
        allocator, (iree_host_size_t)source_length, (void**)&copy));
    image->aie2_storage_copy = copy;
    iree_status_t status = iree_byte_sequence_read(
        source, 0, iree_make_byte_span(copy, (iree_host_size_t)source_length));
    if (!iree_status_is_ok(status)) {
      return status;
    }
    source_span =
        iree_make_const_byte_span(copy, (iree_host_size_t)source_length);
  }
  const iree_xdna_transaction_target_t transaction_target =
      iree_hal_amd_xdna_image_transaction_target(target);
  iree_xdna_transaction_issue_t issue = {};
  IREE_RETURN_IF_ERROR(iree_xdna_transaction_image_parse(
      source_span, &transaction_target, &image->aie2, &issue));
  image->is_aie2_transaction = true;
  return iree_hal_amd_xdna_image_bridge_aie2_product(&image->aie2, allocator,
                                                     &image->tables);
}

static iree_status_t iree_hal_amd_xdna_image_read_native(
    iree_byte_sequence_t* source,
    const iree_hal_amd_xdna_image_target_t* target, iree_allocator_t allocator,
    iree_hal_amd_xdna_image_tables_t* out_tables) {
  iree_hal_amd_xdna_image_directory_t* directory = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_amd_xdna_image_directory_allocate(
      source, allocator, &directory));
  const iree_hal_amd_xdna_image_program_header_t* metadata =
      iree_hal_amd_xdna_image_directory_program_header(directory, 0);
  iree_status_t status = iree_ok_status();
  if (metadata == NULL ||
      metadata->type != IREE_XDNA_ELF_PROGRAM_TYPE_METADATA ||
      metadata->flags != IREE_XDNA_ELF_PROGRAM_FLAG_READ ||
      metadata->virtual_address != 0 || metadata->physical_address != 0 ||
      metadata->memory_size != metadata->file_range.length ||
      metadata->file_range.length < IREE_XDNA_ELF_HEADER_RECORD_SIZE ||
      metadata->file_range.length > IREE_XDNA_ELF_MAX_METADATA_TABLE_SIZE) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "XDNA header zero must contain bounded metadata");
  }
  const uint32_t load_count =
      (uint32_t)iree_hal_amd_xdna_image_directory_program_header_count(
          directory);
  uint8_t* copy = NULL;
  if (iree_status_is_ok(status)) {
    iree_const_byte_span_t contents;
    if (iree_byte_sequence_try_get_contiguous_span(source, &contents)) {
      contents =
          iree_make_const_byte_span(contents.data + metadata->file_range.offset,
                                    metadata->file_range.length);
    } else {
      status = iree_allocator_malloc_uninitialized(
          allocator, metadata->file_range.length, (void**)&copy);
      if (iree_status_is_ok(status)) {
        status = iree_byte_sequence_read(
            source, metadata->file_range.offset,
            iree_make_byte_span(copy, metadata->file_range.length));
      }
      contents = iree_make_const_byte_span(copy, metadata->file_range.length);
    }
    if (iree_status_is_ok(status)) {
      status = iree_hal_amd_xdna_image_tables_decode(contents, load_count,
                                                     allocator, out_tables);
    }
  }
  iree_allocator_free(allocator, copy);
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_xdna_image_validate(out_tables, directory, target);
  }
  if (iree_status_is_ok(status)) {
    for (uint32_t i = 1; i < load_count; ++i) {
      const iree_hal_amd_xdna_image_program_header_t* load =
          iree_hal_amd_xdna_image_directory_program_header(directory, i);
      out_tables->loads[i] = (iree_hal_amd_xdna_image_load_t){
          .source_offset = (uint32_t)load->file_range.offset,
          .destination_offset = load->virtual_address,
          .file_size = (uint32_t)load->file_range.length,
          .memory_size = load->memory_size,
      };
    }
  }
  iree_hal_amd_xdna_image_directory_free(directory);
  return status;
}

iree_status_t iree_hal_amd_xdna_image_allocate(
    iree_byte_sequence_t* source_sequence,
    const iree_hal_amd_xdna_image_target_t* target,
    iree_allocator_t host_allocator, iree_hal_amd_xdna_image_t** out_image) {
  IREE_ASSERT_ARGUMENT(out_image);
  *out_image = NULL;
  if (target == NULL || target->context.column_count == 0 ||
      target->context.row_count == 0 || target->instruction_granularity == 0 ||
      !iree_is_power_of_two_uint64(target->instruction_alignment)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid XDNA target contract");
  }
  if (!source_sequence) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "XDNA image source sequence is required");
  }
  uint8_t magic[4] = {0, 0, 0, 0};
  IREE_RETURN_IF_ERROR(iree_byte_sequence_read(
      source_sequence, 0, iree_make_byte_span(magic, sizeof(magic))));
  iree_hal_amd_xdna_image_t* image = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*image), (void**)&image));
  image->host_allocator = host_allocator;
  image->source = source_sequence;
  image->tables = (iree_hal_amd_xdna_image_tables_t){0};
  image->is_aie2_transaction = false;
  image->aie2 = (iree_xdna_transaction_image_t){0};
  image->aie2_storage_copy = NULL;
  iree_byte_sequence_retain(source_sequence);
  iree_status_t status = iree_ok_status();
  if (iree_unaligned_load_le_u32(magic) == IREE_XDNA_TRANSACTION_MAGIC) {
    status = iree_hal_amd_xdna_image_read_transaction_product(
        source_sequence, target, host_allocator, image);
  } else {
    uint8_t os_abi = 0;
    status = iree_byte_sequence_read(source_sequence, 7 /* EI_OSABI */,
                                     iree_make_byte_span(&os_abi, 1));
    if (iree_status_is_ok(status)) {
      status =
          os_abi == IREE_HAL_AMD_AIE_OS_ABI
              ? iree_hal_amd_xdna_image_read_aie_full_elf(
                    source_sequence, target, host_allocator, &image->tables)
              : iree_hal_amd_xdna_image_read_native(
                    source_sequence, target, host_allocator, &image->tables);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_image = image;
  } else {
    iree_hal_amd_xdna_image_free(image);
  }
  return status;
}

void iree_hal_amd_xdna_image_free(iree_hal_amd_xdna_image_t* image) {
  if (image == NULL) {
    return;
  }
  iree_hal_amd_xdna_image_tables_deinitialize(&image->tables,
                                              image->host_allocator);
  iree_allocator_free(image->host_allocator, image->aie2_storage_copy);
  iree_byte_sequence_release(image->source);
  iree_allocator_free(image->host_allocator, image);
}

const iree_hal_amd_xdna_image_tables_t* iree_hal_amd_xdna_image_tables(
    const iree_hal_amd_xdna_image_t* image) {
  return &image->tables;
}

bool iree_hal_amd_xdna_image_is_aie2_transaction(
    const iree_hal_amd_xdna_image_t* image) {
  return image->is_aie2_transaction;
}

const iree_xdna_transaction_image_t* iree_hal_amd_xdna_image_aie2_transaction(
    const iree_hal_amd_xdna_image_t* image) {
  return image->is_aie2_transaction ? &image->aie2 : NULL;
}

iree_status_t iree_hal_amd_xdna_image_load_allocation(
    const iree_hal_amd_xdna_image_t* image, uint32_t allocation_ordinal,
    uint8_t* target) {
  const iree_xdna_elf_allocation_record_t allocation =
      iree_hal_amd_xdna_image_tables_allocation(&image->tables,
                                                allocation_ordinal);
  for (uint32_t i = 0; i < allocation.load_count; ++i) {
    const iree_hal_amd_xdna_image_load_t* load =
        &image->tables.loads[allocation.first_load + i];
    uint8_t* destination = target + load->destination_offset;
    IREE_RETURN_IF_ERROR(iree_byte_sequence_read(
        image->source, load->source_offset,
        iree_make_byte_span(destination, load->file_size)));
    memset(destination + load->file_size, 0,
           load->memory_size - load->file_size);
  }
  return iree_ok_status();
}

iree_status_t iree_hal_amd_xdna_image_find_entry(
    const iree_hal_amd_xdna_image_t* image, iree_string_view_t name,
    uint32_t* out_ordinal) {
  for (uint32_t i = 0; i < image->tables.header.entry_count; ++i) {
    const iree_xdna_elf_entry_record_t entry =
        iree_hal_amd_xdna_image_tables_entry(&image->tables, i);
    if (iree_string_view_equal(name, iree_hal_amd_xdna_image_tables_entry_name(
                                         &image->tables, &entry))) {
      *out_ordinal = i;
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_NOT_FOUND,
                          "XDNA entry '%.*s' was not found", (int)name.size,
                          name.data);
}
