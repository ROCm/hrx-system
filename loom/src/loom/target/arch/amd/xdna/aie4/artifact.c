// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/artifact.h"

#include "iree/io/vec_stream.h"
#include "loom/error/parameter.h"
#include "loom/target/arch/amd/xdna/aie4/controller.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/profile.h"
#include "loom/target/arch/amd/xdna/array/directory.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/target/emit/native/elf.h"
#include "loom/target/reporting/report.h"

static iree_status_t loom_aie4_limit(const loom_target_emit_request_t* request,
                                     const loom_op_t* op,
                                     iree_string_view_t quantity,
                                     uint64_t actual, uint64_t maximum) {
  const loom_diagnostic_param_t params[] = {loom_param_string(quantity),
                                            loom_param_u64(actual),
                                            loom_param_u64(maximum)};
  const loom_diagnostic_emission_t emission = {
      .op = op,
      .error = LOOM_ERR_XDNA_056,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params)};
  return iree_diagnostic_emit(request->diagnostic_emitter, &emission);
}

static const loom_xdna_deployment_t* loom_aie4_entry_deployment(
    const loom_target_facts_t* facts) {
  return ((const loom_aie4_target_facts_t*)facts)->deployment;
}

// Each entry owns one mutable command allocation and one self-repeating
// invocation. Each load contributes the useful bytes of one page. The ELF
// zero-filled tail covers page alignment and any unused controller slot space.
static iree_status_t loom_aie4_write_elf(
    const loom_target_emit_request_t* request,
    const loom_xdna_sources_t* sources, const loom_aie4_program_t* programs,
    const iree_xdna_elf_header_record_t* header, uint32_t page_count,
    bool* out_emitted, iree_byte_sequence_t** out_contents) {
  const loom_xdna_directory_t directory = loom_xdna_directory(header);
  if (directory.metadata_byte_length > IREE_XDNA_ELF_MAX_METADATA_TABLE_SIZE) {
    return loom_aie4_limit(
        request, sources->entries[0].function_op, IREE_SV("metadata bytes"),
        directory.metadata_byte_length, IREE_XDNA_ELF_MAX_METADATA_TABLE_SIZE);
  }
  iree_arena_allocator_t* arena = request->scratch_arena;
  uint8_t* metadata;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      arena, directory.metadata_byte_length, (void**)&metadata));
  iree_xdna_elf_encode_header(header, metadata);
  const uint32_t count = 1 + page_count;
  loom_native_elf_section_t* sections;
  loom_native_elf_segment_t* segments;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*sections), (void**)&sections));
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      arena, count, sizeof(*segments), (void**)&segments));
  sections[0] = (loom_native_elf_section_t){
      .name = IREE_SV(".xdna.metadata"),
      .type = LOOM_NATIVE_ELF_SECTION_TYPE_PROGBITS,
      .alignment = 4,
      .contents =
          iree_make_const_byte_span(metadata, directory.metadata_byte_length)};
  segments[0] =
      (loom_native_elf_segment_t){.type = IREE_XDNA_ELF_PROGRAM_TYPE_METADATA,
                                  .flags = IREE_XDNA_ELF_PROGRAM_FLAG_READ,
                                  .first_section = 0,
                                  .section_count = 1,
                                  .alignment = 1};
  uint32_t load = 1, binding = 0, relocation = 0, name = 0;
  for (uint32_t i = 0; i < header->entry_count; ++i) {
    const loom_xdna_entry_t* source = &sources->entries[i];
    const loom_aie4_program_t* program = &programs[i];
    const uint32_t stride =
        program->stride_pages * IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
    const uint32_t byte_length = stride * program->controller_count;
    const iree_xdna_elf_allocation_record_t allocation = {
        .domain = IREE_XDNA_ELF_ALLOCATION_DOMAIN_COMMAND,
        .flags = program->controller_count > 1
                     ? IREE_XDNA_ELF_ALLOCATION_FLAG_COLUMN_PROGRAMS
                     : 0,
        .byte_length = byte_length,
        .alignment = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE,
        .first_load = load,
        .load_count = program->page_count};
    iree_xdna_elf_encode_allocation(
        &allocation, metadata + directory.allocation_offset +
                         i * IREE_XDNA_ELF_ALLOCATION_RECORD_SIZE);
    iree_unaligned_store_le_u32(metadata + directory.use_offset + i * 4, i);
    const iree_xdna_elf_entry_record_t entry = {
        .name_offset = name,
        .name_length = (uint32_t)source->name.size,
        .first_allocation_use = i,
        .allocation_use_count = 1,
        .first_binding = binding,
        .binding_count = program->binding_count,
        .first_static_relocation = relocation,
        .first_dynamic_relocation = relocation,
        .dynamic_relocation_count = program->relocation_count,
        .first_invocation = i,
        .invocation_count = 1};
    iree_xdna_elf_encode_entry(&entry, metadata + directory.entry_offset +
                                           i * IREE_XDNA_ELF_ENTRY_RECORD_SIZE);
    const iree_xdna_elf_invocation_record_t invocation = {.byte_length =
                                                              byte_length};
    iree_xdna_elf_encode_invocation(
        &invocation, metadata + directory.invocation_offset +
                         i * IREE_XDNA_ELF_INVOCATION_RECORD_SIZE);
    memcpy(metadata + directory.string_offset + name, source->name.data,
           source->name.size);
    name += entry.name_length;
    for (uint32_t j = 0; j < program->binding_count; ++j, ++binding) {
      iree_xdna_elf_encode_binding(
          &program->bindings[j],
          metadata + directory.binding_offset +
              binding * IREE_XDNA_ELF_BINDING_RECORD_SIZE);
    }
    for (uint32_t c = 0; c < program->controller_count; ++c) {
      const loom_aie4_controller_program_t* controller =
          &program->controllers[c];
      const uint32_t base = c * stride;
      for (uint32_t j = 0; j < controller->relocation_count;
           ++j, ++relocation) {
        iree_xdna_elf_relocation_record_t patch = controller->relocations[j];
        patch.byte_offset += base;
        iree_xdna_elf_encode_relocation(
            &patch, metadata + directory.relocation_offset +
                        relocation * IREE_XDNA_ELF_RELOCATION_RECORD_SIZE);
      }
      uint32_t offset = 0;
      for (const loom_aie4_page_t* page = controller->pages; page;
           page = page->next, ++load) {
        sections[load] = (loom_native_elf_section_t){
            .name = IREE_SV(".xdna.command"),
            .type = LOOM_NATIVE_ELF_SECTION_TYPE_PROGBITS,
            .alignment = 16,
            .contents = iree_make_const_byte_span(page->payload.data,
                                                  page->payload.data_length)};
        segments[load] = (loom_native_elf_segment_t){
            .type = IREE_XDNA_ELF_PROGRAM_TYPE_LOAD,
            .flags = IREE_XDNA_ELF_PROGRAM_FLAG_READ,
            .memory_size = page->next ? IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE
                                      : stride - offset,
            .first_section = load,
            .section_count = 1,
            .virtual_address = base + offset,
            .physical_address = i,
            .alignment = 1};
        offset += IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE;
      }
    }
  }
  const loom_native_elf32le_file_t file = {
      .type = LOOM_NATIVE_ELF_FILE_TYPE_EXEC,
      .machine = LOOM_NATIVE_ELF_MACHINE_AIE,
      .flags = IREE_XDNA_ELF_AIE4_FLAGS,
      .sections = sections,
      .section_count = count,
      .segments = segments,
      .segment_count = count};
  loom_native_elf_layout_t layout;
  IREE_RETURN_IF_ERROR(loom_native_elf32le_build_layout(&file, arena, &layout));
  iree_io_stream_t* stream = NULL;
  IREE_RETURN_IF_ERROR(iree_io_vec_stream_create(
      IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_WRITABLE |
          IREE_IO_STREAM_MODE_SEEKABLE,
      4096, request->allocator, &stream));
  iree_status_t status = loom_native_elf32le_write_file(&file, &layout, stream);
  if (iree_status_is_ok(status)) {
    status = iree_io_vec_stream_move_contents(stream, out_contents);
  }
  iree_io_stream_release(stream);
  *out_emitted = iree_status_is_ok(status);
  return status;
}

static iree_status_t loom_aie4_compile_entries(
    const loom_target_emit_request_t* request, loom_xdna_sources_t* sources,
    bool* out_emitted, iree_byte_sequence_t** out_contents) {
  const loom_xdna_deployment_t* deployment = sources->deployment;
  if (request->compile_report) {
    loom_target_compile_report_initialize_if_empty(request->compile_report,
                                                   request->allocator);
    request->compile_report->artifact_kind =
        LOOM_TARGET_COMPILE_ARTIFACT_KIND_HAL_EXECUTABLE;
    request->compile_report->target_family_name =
        loom_aie4_target_profile_type.name;
    request->compile_report->target_key = deployment->key;
  }
  const loom_xdna_array_family_t* family = deployment->partition;
  const uint32_t count = (uint32_t)sources->count;
  iree_xdna_elf_header_record_t header = {
      .magic = IREE_XDNA_ELF_METADATA_MAGIC,
      .version = IREE_XDNA_ELF_METADATA_VERSION,
      .native_encoding = IREE_XDNA_ELF_NATIVE_CONTROLLER_1,
      .target_generation = IREE_XDNA_TARGET_GENERATION_AIE4,
      .device_profile_revision = family->revision,
      .device_profile_id = IREE_XDNA_ELF_PROFILE_AIE4,
      .firmware_abi_id = IREE_XDNA_ELF_ABI_CONTROLLER_1,
      .column_count = family->column_count,
      .row_count = family->row_count,
      .allocation_count = count,
      .allocation_use_count = count,
      .entry_count = count,
      .invocation_count = count};
  loom_aie4_program_t* programs = NULL;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
      request->scratch_arena, count, sizeof(*programs), (void**)&programs));
  loom_aie4_workers_t workers = {.sources = sources};
  uint32_t page_count = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const loom_xdna_entry_t* entry = &sources->entries[i];
    if (entry->name.size > IREE_XDNA_ELF_MAX_ENTRY_NAME_LENGTH) {
      return loom_aie4_limit(request, entry->function_op,
                             IREE_SV("entry name bytes"), entry->name.size,
                             IREE_XDNA_ELF_MAX_ENTRY_NAME_LENGTH);
    }
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_build_controller(
        request, family, deployment->column_programs ? family->column_count : 1,
        &workers, entry, &programs[i], &valid));
    if (!valid) {
      return iree_ok_status();
    }
    page_count += programs[i].page_count;
    // ELF adds a null section and the section-name table to our directory.
    const uint32_t limit = iree_min(IREE_XDNA_ELF_MAX_SECTION_HEADER_COUNT - 3,
                                    IREE_XDNA_ELF_MAX_PROGRAM_HEADER_COUNT - 1);
    if (page_count > limit) {
      return loom_aie4_limit(request, entry->function_op,
                             IREE_SV("controller pages"), page_count, limit);
    }
    header.binding_count += programs[i].binding_count;
    if (header.binding_count > IREE_XDNA_ELF_MAX_TABLE_RECORD_COUNT) {
      return loom_aie4_limit(request, entry->function_op,
                             IREE_SV("binding records"), header.binding_count,
                             IREE_XDNA_ELF_MAX_TABLE_RECORD_COUNT);
    }
    header.relocation_count += programs[i].relocation_count;
    if (header.relocation_count > IREE_XDNA_ELF_MAX_TABLE_RECORD_COUNT) {
      return loom_aie4_limit(
          request, entry->function_op, IREE_SV("relocation records"),
          header.relocation_count, IREE_XDNA_ELF_MAX_TABLE_RECORD_COUNT);
    }
    header.string_byte_length += (uint32_t)entry->name.size;
  }
  return loom_aie4_write_elf(request, sources, programs, &header, page_count,
                             out_emitted, out_contents);
}

static const loom_target_bundle_t* const kContracts[] = {
    &loom_aie4_array_target_bundle,
};
const loom_xdna_artifact_backend_t loom_aie4_artifact_backend = {
    .contracts = kContracts,
    .contract_count = IREE_ARRAYSIZE(kContracts),
    .deployment = loom_aie4_entry_deployment,
    .compile = loom_aie4_compile_entries,
};
