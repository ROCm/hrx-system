// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/controller_page.h"

iree_status_t loom_aie4_seal(loom_aie4_page_builder_t* builder) {
  loom_aie4_controller_program_t* program = builder->program;
  if (program->page_count >= IREE_XDNA_ELF_MAX_PROGRAM_HEADER_COUNT - 1) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "controller page count exceeds XDNA load table");
  }
  loom_aie4_word(builder, AIE4_END_JOB);
  const uint32_t job_size = builder->text_size - AIE4_HEADER_BYTES;
  loom_aie4_word(builder, AIE4_EOF);
  const uint32_t data_offset =
      (uint32_t)iree_host_align(builder->text_size, 16);
  const uint32_t length = data_offset + builder->data_size;
  IREE_ASSERT_LE(length, AIE4_PAGE_BYTES);
  loom_aie4_page_t* page;
  IREE_RETURN_IF_ERROR(iree_arena_allocate(
      builder->arena, sizeof(*page) + length, (void**)&page));
  uint8_t* bytes = (uint8_t*)(page + 1);
  *page = (loom_aie4_page_t){.payload = iree_make_byte_span(bytes, length)};
  memset(bytes, 0, AIE4_PREFIX_BYTES);
  iree_unaligned_store_le_u32(bytes, 0xffffu | (program->page_count << 16));
  iree_unaligned_store_le_u32(bytes + 8, length);
  iree_unaligned_store_le_u32(bytes + 20, job_size);
  memcpy(bytes + AIE4_PREFIX_BYTES, builder->bytes + AIE4_PREFIX_BYTES,
         builder->text_size - AIE4_PREFIX_BYTES);
  memset(bytes + builder->text_size, 0, data_offset - builder->text_size);

  // Blocks grew backwards. Restore issue order while resolving job-relative
  // DMA references so the relocation directory also stays in address order.
  uint32_t destination = length;
  for (uint32_t source = AIE4_PAGE_BYTES - builder->data_size;
       source < AIE4_PAGE_BYTES;) {
    const uint8_t* block = builder->bytes + source;
    const uint32_t site = iree_unaligned_load_le_u16(block + 12);
    const uint32_t size = iree_unaligned_load_le_u16(block + 14);
    destination -= size;
    memcpy(bytes + destination, block, size);
    iree_unaligned_store_le_u32(bytes + destination + 12, 0);
    iree_unaligned_store_le_u16(bytes + site,
                                (uint16_t)(destination - AIE4_HEADER_BYTES));
    source += size;
  }
  // Each pending offset instruction holds its predecessor and the location
  // of its own shim image, even when many images share one DMA command.
  while (builder->last_apply) {
    uint8_t* command = bytes + builder->last_apply;
    builder->last_apply = iree_unaligned_load_le_u16(command);
    const uint32_t image =
        data_offset + iree_unaligned_load_le_u16(command + 2);
    iree_unaligned_store_le_u32(
        command, AIE4_APPLY_OFFSET_SRAM | ((image - AIE4_HEADER_BYTES) << 16));
  }
  const uint32_t base = program->page_count * AIE4_PAGE_BYTES + data_offset;
  for (uint32_t i = builder->first_relocation; i < program->relocation_count;
       ++i) {
    program->relocations[i].byte_offset += base;
  }
  if (builder->tail) {
    // The previous header names the useful byte length of its successor.
    iree_unaligned_store_le_u16(builder->tail->payload.data + 10,
                                (uint16_t)length);
    builder->tail->next = page;
  } else {
    program->pages = page;
  }
  builder->tail = page;
  ++program->page_count;
  builder->text_size = AIE4_PREFIX_BYTES;
  builder->data_size = 0;
  builder->first_relocation = program->relocation_count;
  return iree_ok_status();
}

// Every destination in the chain points at the same inline payload.
static loom_aie4_chain_t loom_aie4_broadcast(loom_aie4_page_builder_t* builder,
                                             uint32_t count,
                                             const uint32_t* addresses,
                                             uint32_t offset,
                                             const uint8_t* contents,
                                             uint32_t length) {
  const uint32_t padded = (uint32_t)iree_host_align(length, 16);
  loom_aie4_chain_t chain = loom_aie4_begin_chain(builder, count, padded);
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_destination(&chain, addresses[i] + offset,
                          (uint32_t)iree_host_align(length, 4));
  }
  memcpy(chain.image, contents, length);
  memset(chain.image + length, 0, padded - length);
  return chain;
}

void loom_aie4_start_install(loom_aie4_page_builder_t* builder, uint32_t count,
                             const uint32_t* addresses, uint32_t offset,
                             const uint8_t* contents, uint32_t length) {
  const loom_aie4_chain_t chain =
      loom_aie4_broadcast(builder, count, addresses, offset, contents, length);
  loom_aie4_word(builder,
                 AIE4_UC_DMA_WRITE_DES | (AIE4_INSTALL_REGISTER << 16));
  loom_aie4_chain_reference(builder, &chain, builder->text_size);
  loom_aie4_word(builder, 0);
}

iree_status_t loom_aie4_install_bytes(loom_aie4_page_builder_t* builder,
                                      uint32_t count, const uint32_t* addresses,
                                      uint32_t base,
                                      iree_const_byte_span_t contents) {
  const uint32_t prefix = count * AIE4_UC_DMA_BD_BYTES;
  const uint32_t total = (uint32_t)contents.data_length;
  for (uint32_t offset = 0; offset < total;) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_reserve(builder, 4, prefix + LOOM_AIE4_FETCH_BYTES));
    const uint32_t start = (uint32_t)iree_host_align(
        builder->text_size + 4 + AIE4_TRAILER_BYTES, 16);
    const uint32_t available =
        (AIE4_PAGE_BYTES - start - builder->data_size - prefix) &
        ~(LOOM_AIE4_FETCH_BYTES - 1u);
    const uint32_t length = iree_min(available, total - offset);
    const loom_aie4_chain_t chain =
        loom_aie4_broadcast(builder, count, addresses, base + offset,
                            contents.data + offset, length);
    loom_aie4_issue_chain(builder, &chain);
    offset += length;
  }
  return iree_ok_status();
}
