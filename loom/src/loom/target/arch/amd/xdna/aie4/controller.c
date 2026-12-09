// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/controller.h"

#include "loom/error/parameter.h"
#include "loom/ops/low/ops.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/array/abi_layout.h"
#include "loom/target/arch/amd/xdna/array/route.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"

// Primary controller command pages. START_JOB and its size follow the page
// header. END_JOB contributes to that size and EOF begins the data trailer.
enum {
  AIE4_PAGE_BYTES = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE,
  AIE4_HEADER_BYTES = 16,
  AIE4_PREFIX_BYTES = AIE4_HEADER_BYTES + 8,
  AIE4_TRAILER_BYTES = 8,
  AIE4_MASK_WRITE32 = 0x03,
  AIE4_WRITE32 = 0x05,
  AIE4_END_JOB = 0x07,
  AIE4_UC_DMA_WRITE_DES_SYNC = 0x09,
  AIE4_MASK_POLL32 = 0x14,
  AIE4_EOF = 0xff,
  AIE4_CORE_CONTROL = 0xa3000,
  AIE4_CORE_STATUS = 0xa3004,
  AIE4_CORE_ENABLE = 1u,
  AIE4_CORE_RESET = 2u,
  AIE4_CORE_DONE = 1u << 20,
};

typedef struct loom_aie4_controller_t {
  // Invocation-local storage for output and route planning.
  iree_arena_allocator_t* arena;
  // Product receiving pages, bindings, and relocations.
  loom_aie4_program_t* program;
  // Last sealed page, linked when the next page length is known.
  loom_aie4_page_t* tail;
  // Circuit planner reused after each group of transfers drains.
  loom_xdna_array_route_builder_t routes;
  // Capacity of the dynamic relocation array.
  iree_host_size_t relocation_capacity;
  // First relocation relative to this page's inline data.
  uint32_t first_relocation;
  // Header and commands written at the beginning of the page.
  uint32_t text_size;
  // Descriptors and inline blocks growing into the page from the end.
  uint32_t data_size;
  // One reusable staging page. Sealed pages retain only their useful bytes.
  uint8_t* bytes;
} loom_aie4_controller_t;

static void loom_aie4_word(loom_aie4_controller_t* job, uint32_t word) {
  iree_unaligned_store_le_u32(job->bytes + job->text_size, word);
  job->text_size += 4;
}

static void loom_aie4_write(loom_aie4_controller_t* job, uint32_t address,
                            uint32_t value) {
  loom_aie4_word(job, AIE4_WRITE32);
  loom_aie4_word(job, address);
  loom_aie4_word(job, value);
}

static void loom_aie4_masked(loom_aie4_controller_t* job, uint32_t opcode,
                             uint32_t address, uint32_t mask, uint32_t value) {
  loom_aie4_word(job, opcode);
  loom_aie4_word(job, address);
  loom_aie4_word(job, mask);
  loom_aie4_word(job, value);
}

// Save the referencing instruction alongside each block until the text length
// is known. At seal, the block becomes a 16-byte UC_DMA_BD and its source.
static uint8_t* loom_aie4_inline(loom_aie4_controller_t* job, uint32_t address,
                                 uint32_t length) {
  const uint32_t size = 16 + (uint32_t)iree_host_align(length, 16);
  job->data_size += size;
  uint8_t* block = job->bytes + AIE4_PAGE_BYTES - job->data_size;
  memset(block, 0, size);
  iree_unaligned_store_le_u32(block, 0x40000u | (length / 4));
  iree_unaligned_store_le_u32(block + 4, 16);
  iree_unaligned_store_le_u32(block + 8, address);
  iree_unaligned_store_le_u32(block + 12, job->text_size);
  loom_aie4_word(job, AIE4_UC_DMA_WRITE_DES_SYNC);
  return block + 16;
}

static iree_status_t loom_aie4_seal(loom_aie4_controller_t* job) {
  loom_aie4_program_t* program = job->program;
  if (program->page_count >= IREE_XDNA_ELF_MAX_PROGRAM_HEADER_COUNT - 1) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "controller page count exceeds XDNA load table");
  }
  loom_aie4_word(job, AIE4_END_JOB);
  const uint32_t job_size = job->text_size - AIE4_HEADER_BYTES;
  loom_aie4_word(job, AIE4_EOF);
  const uint32_t data_offset = (uint32_t)iree_host_align(job->text_size, 16);
  const uint32_t length = data_offset + job->data_size;
  IREE_ASSERT_LE(length, AIE4_PAGE_BYTES);
  loom_aie4_page_t* page;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(job->arena, sizeof(*page) + length, (void**)&page));
  uint8_t* bytes = (uint8_t*)(page + 1);
  *page = (loom_aie4_page_t){.payload = iree_make_byte_span(bytes, length)};
  memset(bytes, 0, AIE4_PREFIX_BYTES);
  iree_unaligned_store_le_u32(bytes, 0xffffu | (program->page_count << 16));
  iree_unaligned_store_le_u32(bytes + 8, length);
  iree_unaligned_store_le_u32(bytes + 20, job_size);
  memcpy(bytes + AIE4_PREFIX_BYTES, job->bytes + AIE4_PREFIX_BYTES,
         job->text_size - AIE4_PREFIX_BYTES);
  memset(bytes + job->text_size, 0, data_offset - job->text_size);

  // Blocks grew backwards. Restore issue order while resolving job-relative
  // DMA references so the relocation directory also stays in address order.
  uint32_t destination = length;
  for (uint32_t source = AIE4_PAGE_BYTES - job->data_size;
       source < AIE4_PAGE_BYTES;) {
    const uint8_t* block = job->bytes + source;
    const uint32_t words = iree_unaligned_load_le_u32(block) & 0xffffu;
    const uint32_t size = 16 + (uint32_t)iree_host_align(4 * words, 16);
    destination -= size;
    const uint32_t site = iree_unaligned_load_le_u32(block + 12);
    memcpy(bytes + destination, block, size);
    iree_unaligned_store_le_u32(bytes + destination + 12, 0);
    iree_unaligned_store_le_u32(
        bytes + site,
        AIE4_UC_DMA_WRITE_DES_SYNC | ((destination - AIE4_HEADER_BYTES) << 16));
    source += size;
  }
  const uint32_t base = program->page_count * AIE4_PAGE_BYTES + data_offset;
  for (uint32_t i = job->first_relocation; i < program->relocation_count; ++i) {
    program->relocations[i].byte_offset += base;
  }
  if (job->tail) {
    // The previous header names the useful byte length of its successor.
    iree_unaligned_store_le_u16(job->tail->payload.data + 10, (uint16_t)length);
    job->tail->next = page;
  } else {
    program->pages = page;
  }
  job->tail = page;
  ++program->page_count;
  job->text_size = AIE4_PREFIX_BYTES;
  job->data_size = 0;
  job->first_relocation = program->relocation_count;
  return iree_ok_status();
}

static iree_status_t loom_aie4_reserve(loom_aie4_controller_t* job,
                                       uint32_t text, uint32_t data) {
  const uint32_t bytes = (uint32_t)iree_host_align(
                             job->text_size + text + AIE4_TRAILER_BYTES, 16) +
                         job->data_size + data;
  if (bytes <= AIE4_PAGE_BYTES) {
    return iree_ok_status();
  }
  return loom_aie4_seal(job);
}

typedef struct loom_aie4_endpoint_t {
  // Physical DMA engine owner.
  loom_xdna_tile_coordinate_t tile;
  // External byte addend or tile-relative SRAM offset.
  uint64_t offset;
  // Native descriptor, queue and status registers.
  loom_aie4_dma_engine_t engine;
} loom_aie4_endpoint_t;

static bool loom_aie4_connect(loom_aie4_controller_t* job,
                              loom_aie4_endpoint_t endpoints[2]) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* src =
      loom_xdna_array_tile_facts(family, endpoints[0].tile);
  const loom_xdna_tile_facts_t* dst =
      loom_xdna_array_tile_facts(family, endpoints[1].tile);
  loom_xdna_array_route_builder_reset(&job->routes);
  for (uint8_t i = 0; i < src->dma.channel_counts[0]; ++i) {
    for (uint8_t j = 0; j < dst->dma.channel_counts[1]; ++j) {
      loom_xdna_array_route_tree_t tree = {0};
      if (!loom_xdna_array_route_dma(&job->routes, 0, &tree, endpoints[0].tile,
                                     i, endpoints[1].tile, j, false)) {
        continue;
      }
      endpoints[0].engine = loom_aie4_dma_engine(
          src->kind, LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM, i);
      endpoints[1].engine = loom_aie4_dma_engine(
          dst->kind, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, j);
      return true;
    }
  }
  return false;
}

static void loom_aie4_circuits(loom_aie4_controller_t* job, bool enable) {
  const loom_xdna_array_family_t* family = job->routes.family;
  for (iree_host_size_t i = 0; i < job->routes.route_count; ++i) {
    const loom_xdna_array_route_plan_t* edge = &job->routes.routes[i];
    const loom_xdna_tile_kind_t kind =
        loom_xdna_array_tile_facts(family, edge->coordinate)->kind;
    const uint32_t base =
        loom_xdna_array_tile_address(family, edge->coordinate, 0);
    const loom_aie4_switch_port_t dst = loom_aie4_switch_port(
        loom_xdna_array_stream_port_range(family, kind,
                                          LOOM_XDNA_STREAM_DIRECTION_MASTER,
                                          edge->destination_port),
        edge->destination_channel);
    if (!enable) {
      // A stale master would multicast later traffic to an idle receiver.
      loom_aie4_write(job, base + dst.offset, 0);
      continue;
    }
    const loom_aie4_switch_port_t src = loom_aie4_switch_port(
        loom_xdna_array_stream_port_range(
            family, kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE, edge->source_port),
        edge->source_channel);
    loom_aie4_write(job, base + dst.offset, 0x80000000u | src.selector);
    loom_aie4_write(job, base + src.offset, 0x80000000u);
  }
}

// A complete transfer owns one descriptor in each previously drained pool.
static void loom_aie4_descriptor(loom_aie4_controller_t* job,
                                 const loom_aie4_endpoint_t* endpoint,
                                 uint32_t binding, uint32_t length) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, endpoint->tile);
  const uint32_t base = loom_xdna_array_tile_address(family, endpoint->tile, 0);
  const uint32_t destination = base + endpoint->engine.pool_base;
  loom_aie4_write(job, base + endpoint->engine.control, 0);
  const uint32_t words = length / 4;
  switch (tile->kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC: {
      const uint32_t offset = job->data_size + 16;
      uint8_t* bd = loom_aie4_inline(job, destination, 9 * 4);
      iree_unaligned_store_le_u32(bd + 8, words);
      iree_unaligned_store_le_u32(bd + 12, 3u << 24);
      loom_aie4_program_t* program = job->program;
      program->relocations[program->relocation_count++] =
          (iree_xdna_elf_relocation_record_t){
              .source_ordinal = binding,
              .byte_offset = offset,
              .kind = IREE_XDNA_ELF_RELOCATION_KIND_SHIM_ADDRESS_57,
              .addend = (int64_t)endpoint->offset,
              .maximum_value = tile->dma.address_maximum - (length - 1),
              .alignment = 4};
      break;
    }
    case LOOM_XDNA_TILE_KIND_MEMORY: {
      uint8_t* bd = loom_aie4_inline(job, destination, 11 * 4);
      iree_unaligned_store_le_u32(
          bd, (tile->memory.local_load_base + (uint32_t)endpoint->offset) / 4);
      iree_unaligned_store_le_u32(bd + 4, words);
      // Both inert lock fields address this tile's own lock window.
      iree_unaligned_store_le_u32(bd + 8, (448u << 20) | (448u << 1));
      break;
    }
    case LOOM_XDNA_TILE_KIND_COMPUTE: {
      uint8_t* bd = loom_aie4_inline(job, destination, 6 * 4);
      iree_unaligned_store_le_u32(
          bd, (((uint32_t)endpoint->offset / 4) << 16) | words);
      break;
    }
  }
}

static iree_status_t loom_aie4_transfer(loom_aie4_controller_t* job,
                                        loom_aie4_endpoint_t endpoints[2],
                                        uint32_t binding, uint32_t length) {
  // Two descriptor loads, two control writes, two queue writes and two
  // drains. Each edge enables two ports and disables its master on exit.
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(job, 88 + 36 * (uint32_t)job->routes.route_count, 128));
  loom_aie4_program_t* program = job->program;
  IREE_RETURN_IF_ERROR(iree_arena_grow_array(
      job->arena, program->relocation_count, program->relocation_count + 1,
      sizeof(*program->relocations), &job->relocation_capacity,
      (void**)&program->relocations));
  loom_aie4_circuits(job, true);
  uint32_t bases[2];
  for (uint32_t i = 0; i < 2; ++i) {
    bases[i] =
        loom_xdna_array_tile_address(job->routes.family, endpoints[i].tile, 0);
    loom_aie4_descriptor(job, &endpoints[i], binding, length);
  }
  // The receiver is armed before the sender. Both must retire before
  // descriptor storage, SRAM or any of the selected lanes can be reused.
  for (int i = 1; i >= 0; --i) {
    loom_aie4_write(job, bases[i] + endpoints[i].engine.control + 4, 0);
  }
  for (int i = 1; i >= 0; --i) {
    loom_aie4_masked(job, AIE4_MASK_POLL32,
                     bases[i] + endpoints[i].engine.status, 0x01f8003c, 0);
  }
  loom_aie4_circuits(job, false);
  return iree_ok_status();
}

static iree_status_t loom_aie4_reject(const loom_target_emit_request_t* request,
                                      const loom_op_t* op,
                                      iree_string_view_t requirement) {
  const loom_diagnostic_param_t params[] = {loom_param_string(requirement)};
  const loom_diagnostic_emission_t error = {
      .op = op,
      .error = LOOM_ERR_XDNA_051,
      .params = params,
      .param_count = IREE_ARRAYSIZE(params)};
  return iree_diagnostic_emit(request->diagnostic_emitter, &error);
}

static void loom_aie4_reset_core(loom_aie4_controller_t* job, uint32_t base) {
  loom_aie4_masked(job, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_ENABLE | AIE4_CORE_RESET, AIE4_CORE_RESET);
  loom_aie4_masked(job, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_RESET, 0);
}

// Each synchronous descriptor addresses data on its own page. Continue a
// large image at the corresponding program-memory offset on the next page.
static iree_status_t loom_aie4_load_core(loom_aie4_controller_t* job,
                                         uint32_t address,
                                         iree_const_byte_span_t image) {
  for (uint32_t offset = 0; offset < image.data_length;) {
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, 4, 16 + 32));
    const uint32_t start =
        (uint32_t)iree_host_align(job->text_size + 4 + AIE4_TRAILER_BYTES, 16);
    const uint32_t available =
        (AIE4_PAGE_BYTES - start - job->data_size - 16) & ~31u;
    const uint32_t length =
        iree_min(available, (uint32_t)image.data_length - offset);
    memcpy(loom_aie4_inline(job, address + offset, length), image.data + offset,
           length);
    offset += length;
  }
  return iree_ok_status();
}

static iree_status_t loom_aie4_prepare_worker(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    loom_aie4_workers_t* workers, const loom_op_t* op, uint64_t* occupied,
    uint32_t* out_base, bool* out_prepared) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  const uint32_t column =
      (uint32_t)loom_aie4_array_array_program_run_column(attributes).i64;
  const uint32_t row =
      (uint32_t)loom_aie4_array_array_program_run_row(attributes).i64;
  const loom_xdna_tile_coordinate_t coord = {(uint16_t)column, (uint16_t)row};
  const loom_xdna_tile_facts_t* tile =
      column < family->column_count && row < family->row_count
          ? loom_xdna_array_tile_facts(family, coord)
          : NULL;
  if (!tile || tile->kind != LOOM_XDNA_TILE_KIND_COMPUTE) {
    return loom_aie4_reject(
        request, op, IREE_SV("a compute tile in the selected partition"));
  }
  const uint64_t bit = loom_aie4_tile_bit(family, coord);
  if (*occupied & bit) {
    return loom_aie4_reject(
        request, op, IREE_SV("distinct compute tiles in a program group"));
  }
  const loom_attribute_t entry =
      loom_aie4_array_array_program_run_entry(attributes);
  if (entry.kind != LOOM_ATTR_SYMBOL) {
    return loom_aie4_reject(request, op,
                            IREE_SV("a symbolic core worker reference"));
  }
  iree_const_byte_span_t image;
  IREE_RETURN_IF_ERROR(
      loom_aie4_worker_image(request, workers, op, loom_attr_as_symbol(entry),
                             tile->memory.program_capacity, &image));
  if (!image.data_length) {
    return iree_ok_status();
  }
  const uint32_t base = loom_xdna_array_tile_address(family, coord, 0);
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, 32, 0));
  loom_aie4_reset_core(job, base);
  IREE_RETURN_IF_ERROR(loom_aie4_load_core(
      job, base + tile->memory.program_configuration_offset, image));
  *occupied |= bit;
  *out_base = base;
  *out_prepared = true;
  return iree_ok_status();
}

// A standalone run is a group of one. Prepare every program before
// enabling any core. The enables and DONE polls fit on one page so page
// loading never interrupts the launch of a group.
static iree_status_t loom_aie4_run_workers(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    loom_aie4_workers_t* workers, const loom_op_t** command, bool* out_valid) {
  const loom_op_t* op = *command;
  uint32_t count = 1;
  uint64_t occupied = 0;
  uint32_t bases[sizeof(occupied) * 8];
  if (loom_low_op_descriptor(op) ==
      AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP) {
    count = (uint32_t)loom_aie4_array_array_program_group_count(
                loom_low_op_attrs(op))
                .i64;
    if (!count ||
        count > loom_xdna_array_physical_tile_count(job->routes.family)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a nonempty group within the partition"));
    }
    op = op->next_op;
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (!op || !loom_low_op_isa(op) ||
        loom_low_op_descriptor(op) !=
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN) {
      return loom_aie4_reject(request, *command,
                              IREE_SV("one program.run per group member"));
    }
    bool prepared = false;
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_worker(
        request, job, workers, op, &occupied, &bases[i], &prepared));
    if (!prepared) {
      return iree_ok_status();
    }
    *command = op;
    op = op->next_op;
  }
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, 64 * count, 0));
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_masked(job, AIE4_MASK_WRITE32, bases[i] + AIE4_CORE_CONTROL,
                     AIE4_CORE_ENABLE, AIE4_CORE_ENABLE);
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_masked(job, AIE4_MASK_POLL32, bases[i] + AIE4_CORE_STATUS,
                     AIE4_CORE_DONE, AIE4_CORE_DONE);
    loom_aie4_reset_core(job, bases[i]);
  }
  *out_valid = true;
  return iree_ok_status();
}

iree_status_t loom_aie4_build_controller(
    const loom_target_emit_request_t* request,
    const loom_xdna_array_family_t* family, loom_aie4_workers_t* workers,
    const loom_xdna_entry_t* entry, loom_aie4_program_t* program,
    bool* out_valid) {
  *out_valid = false;
  *program = (loom_aie4_program_t){0};
  iree_arena_allocator_t* arena = request->scratch_arena;
  const loom_op_t* function = entry->function_op;
  const loom_xdna_array_abi_layout_t layout =
      loom_xdna_array_abi_layout_from_verified(function);
  program->binding_count = layout.binding_slot_count;
  iree_host_size_t binding_capacity = program->binding_count;
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, program->binding_count,
                                                 sizeof(*program->bindings),
                                                 (void**)&program->bindings));
  if (program->binding_count) {
    memset(program->bindings, 0,
           program->binding_count * sizeof(*program->bindings));
  }
  loom_aie4_controller_t job = {
      .arena = arena, .program = program, .text_size = AIE4_PREFIX_BYTES};
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, AIE4_PAGE_BYTES, (void**)&job.bytes));
  IREE_RETURN_IF_ERROR(loom_xdna_array_route_builder_initialize(
      family, family->column_count + 2 * family->row_count, arena,
      &job.routes));
  const loom_region_t* region = loom_low_func_def_body(function);
  const loom_block_t* block = loom_region_const_entry_block(region);
  if (region->block_count != 1) {
    return loom_aie4_reject(request, function,
                            IREE_SV("a straight-line AIE4 array program"));
  }
  for (const loom_op_t* op = block->first_op; op; op = op->next_op) {
    if (loom_low_return_isa(op)) {
      continue;
    }
    if (!loom_low_op_isa(op)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a finite AIE4 controller instruction"));
    }
    if (loom_low_op_descriptor(op) ==
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN ||
        loom_low_op_descriptor(op) ==
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP) {
      bool valid = false;
      IREE_RETURN_IF_ERROR(
          loom_aie4_run_workers(request, &job, workers, &op, &valid));
      if (!valid) {
        return iree_ok_status();
      }
      continue;
    }
    const bool ingress =
        loom_low_op_descriptor(op) == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
    const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
#define FIELD(name) \
  ((uint64_t)loom_aie4_array_array_dma_load_##name(attributes).i64)
    const uint32_t binding = (uint32_t)FIELD(binding);
    const uint64_t external = FIELD(binding_offset);
    const uint32_t column = (uint32_t)FIELD(column);
    const uint32_t row = (uint32_t)FIELD(row);
    const uint32_t local = (uint32_t)FIELD(tile_offset);
    uint32_t length = (uint32_t)FIELD(length);
#undef FIELD
    if (binding >= (layout.has_binding_slot_count
                        ? layout.binding_slot_count
                        : LOOM_XDNA_ARRAY_MAX_BINDING_SLOT_COUNT) ||
        column >= family->column_count || !row || row >= family->row_count ||
        ((external | local | length) & 3) ||
        external + length > UINT64_C(1) << 57) {
      return loom_aie4_reject(request, op,
                              IREE_SV("an admitted SRAM coordinate, declared "
                                      "binding and word-aligned DMA span"));
    }
    const loom_xdna_tile_coordinate_t coordinate = {(uint16_t)column,
                                                    (uint16_t)row};
    const loom_xdna_tile_facts_t* tile =
        loom_xdna_array_tile_facts(family, coordinate);
    if ((uint64_t)local + length > tile->memory.local_capacity) {
      return loom_aie4_reject(request, op,
                              IREE_SV("an in-bounds SRAM transfer"));
    }
    if (!length) {
      continue;
    }
    // An omitted ABI layout infers the minimal dense binding table. Holes
    // have kind NONE and consume no address during invocation.
    if (binding >= program->binding_count) {
      IREE_RETURN_IF_ERROR(
          iree_arena_grow_array(arena, program->binding_count, binding + 1,
                                sizeof(*program->bindings), &binding_capacity,
                                (void**)&program->bindings));
      memset(
          &program->bindings[program->binding_count], 0,
          (binding + 1 - program->binding_count) * sizeof(*program->bindings));
      program->binding_count = binding + 1;
    }
    iree_xdna_elf_binding_record_t* argument = &program->bindings[binding];
    argument->kind = IREE_XDNA_ELF_BINDING_KIND_BUFFER;
    argument->address_space = IREE_XDNA_ELF_BINDING_ADDRESS_SPACE_GLOBAL;
    argument->usage = IREE_XDNA_ELF_BINDING_USAGE_DEVICE_VISIBLE;
    argument->access |= ingress ? IREE_XDNA_ELF_BINDING_ACCESS_READ
                                : IREE_XDNA_ELF_BINDING_ACCESS_WRITE;
    argument->minimum_byte_length =
        iree_max(argument->minimum_byte_length, external + length);
    argument->minimum_alignment = 4;
    argument->maximum_byte_offset = UINT64_MAX;
    loom_aie4_endpoint_t endpoints[2];
    endpoints[ingress ? 0 : 1] = (loom_aie4_endpoint_t){
        .tile = {(uint16_t)column, 0}, .offset = external};
    endpoints[ingress ? 1 : 0] =
        (loom_aie4_endpoint_t){.tile = coordinate, .offset = local};
    if (!loom_aie4_connect(&job, endpoints)) {
      return loom_aie4_reject(
          request, op, IREE_SV("a legal circuit between the shim and SRAM"));
    }
    // A full compute tile exceeds one encoded length by a single word.
    const uint32_t maximum = tile->dma.maximum_encoded_transfer_length * 4;
    while (length) {
      const uint32_t part = iree_min(length, maximum);
      IREE_RETURN_IF_ERROR(loom_aie4_transfer(&job, endpoints, binding, part));
      endpoints[0].offset += part;
      endpoints[1].offset += part;
      length -= part;
    }
  }
  IREE_RETURN_IF_ERROR(loom_aie4_seal(&job));
  *out_valid = true;
  return iree_ok_status();
}
