// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_PAGE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_PAGE_H_

#include "loom/target/arch/amd/xdna/aie4/controller.h"

#ifdef __cplusplus
extern "C" {
#endif

// Controller command pages. START_JOB and its size follow the page
// header. END_JOB contributes to that size and EOF begins the data trailer.
enum {
  AIE4_PAGE_BYTES = IREE_XDNA_ELF_CONTROLLER_PAGE_SIZE,
  AIE4_HEADER_BYTES = 16,
  AIE4_PREFIX_BYTES = AIE4_HEADER_BYTES + 8,
  AIE4_TRAILER_BYTES = 8,
  AIE4_UC_DMA_WRITE_DES = 0x01,
  AIE4_WAIT_UC_DMA = 0x02,
  // Keep the wait handle live across SRAM reads through register 0.
  AIE4_INSTALL_REGISTER = 1,
  AIE4_MASK_WRITE32 = 0x03,
  AIE4_WRITE32 = 0x05,
  AIE4_END_JOB = 0x07,
  AIE4_UC_DMA_WRITE_DES_SYNC = 0x09,
  AIE4_UC_DMA_BD_BYTES = 16,
  AIE4_UC_DMA_BD_NEXT = 1u << 16,
  AIE4_UC_DMA_BD_LOCAL = 1u << 18,
  AIE4_WRITE32_D = 0x0b | (2u << 16),
  AIE4_READ32 = 0x0c,
  AIE4_REMOTE_BARRIER = 0x12,
  AIE4_MASK_POLL32 = 0x14,
  AIE4_APPLY_OFFSET_SRAM = 0x24,
  AIE4_EOF = 0xff,
};

// One open page. Reserve an entire issue group before appending instructions,
// descriptor chains, or relocation sites. No operand outlives its page.
typedef struct loom_aie4_page_builder_t {
  // Invocation-local storage for controller output.
  iree_arena_allocator_t* arena;
  // Program receiving pages and relocations in issue order.
  loom_aie4_controller_program_t* program;
  // Last sealed page, linked when the next page length is known.
  loom_aie4_page_t* tail;
  // First relocation relative to this page's inline data.
  uint32_t first_relocation;
  // Last APPLY_OFFSET_SRAM command to resolve when this page is sealed.
  uint32_t last_apply;
  // Header and commands written at the beginning of the page.
  uint32_t text_size;
  // Descriptors and inline blocks growing into the page from the end.
  uint32_t data_size;
  // One reusable staging page. Sealed pages retain only their useful bytes.
  uint8_t* bytes;
} loom_aie4_page_builder_t;

// Resolves all job-relative references and links the page into the program.
iree_status_t loom_aie4_seal(loom_aie4_page_builder_t* builder);

static inline iree_status_t loom_aie4_reserve(loom_aie4_page_builder_t* builder,
                                              uint32_t text, uint32_t data) {
  const uint32_t bytes =
      (uint32_t)iree_host_align(builder->text_size + text + AIE4_TRAILER_BYTES,
                                16) +
      builder->data_size + data;
  if (bytes <= AIE4_PAGE_BYTES) {
    return iree_ok_status();
  }
  return loom_aie4_seal(builder);
}

static inline void loom_aie4_word(loom_aie4_page_builder_t* builder,
                                  uint32_t word) {
  iree_unaligned_store_le_u32(builder->bytes + builder->text_size, word);
  builder->text_size += 4;
}

static inline void loom_aie4_write(loom_aie4_page_builder_t* builder,
                                   uint32_t address, uint32_t value) {
  loom_aie4_word(builder, AIE4_WRITE32);
  loom_aie4_word(builder, address);
  loom_aie4_word(builder, value);
}

static inline void loom_aie4_masked(loom_aie4_page_builder_t* builder,
                                    uint32_t opcode, uint32_t address,
                                    uint32_t mask, uint32_t value) {
  loom_aie4_word(builder, opcode);
  loom_aie4_word(builder, address);
  loom_aie4_word(builder, mask);
  loom_aie4_word(builder, value);
}

// A controller DMA command addresses a contiguous list of destinations.
// Each points forward to an aligned payload relative to its own descriptor.
typedef struct loom_aie4_chain_t {
  // Next destination in the controller's descriptor list.
  uint8_t* destination;
  // First byte of the next image.
  uint8_t* image;
  // Offset of the image in the sealed page's data, for binding relocations.
  uint32_t offset;
  // Number of destinations left to encode.
  uint32_t remaining;
  // Total bytes for the list and all of its padded payloads.
  uint32_t size;
} loom_aie4_chain_t;

static inline loom_aie4_chain_t loom_aie4_begin_chain(
    loom_aie4_page_builder_t* builder, uint32_t count, uint32_t image_bytes) {
  const uint32_t prefix = count * AIE4_UC_DMA_BD_BYTES;
  const uint32_t offset = builder->data_size + prefix;
  const uint32_t size = prefix + image_bytes;
  builder->data_size += size;
  uint8_t* block = builder->bytes + AIE4_PAGE_BYTES - builder->data_size;
  return (loom_aie4_chain_t){.destination = block,
                             .image = block + prefix,
                             .offset = offset,
                             .remaining = count,
                             .size = size};
}

static inline void loom_aie4_destination(loom_aie4_chain_t* chain,
                                         uint32_t address, uint32_t length) {
  uint8_t* bd = chain->destination;
  const uint32_t next = --chain->remaining ? AIE4_UC_DMA_BD_NEXT : 0;
  iree_unaligned_store_le_u32(bd, AIE4_UC_DMA_BD_LOCAL | next | (length / 4));
  iree_unaligned_store_le_u32(bd + 4, (uint32_t)(chain->image - bd));
  iree_unaligned_store_le_u32(bd + 8, address);
  iree_unaligned_store_le_u32(bd + 12, 0);
  chain->destination += AIE4_UC_DMA_BD_BYTES;
}

// Register images have reserved fields and alignment padding.
static inline uint8_t* loom_aie4_next_image(loom_aie4_chain_t* chain,
                                            uint32_t address, uint32_t length) {
  loom_aie4_destination(chain, address, length);
  const uint32_t size = (uint32_t)iree_host_align(length, 16);
  uint8_t* image = chain->image;
  memset(image, 0, size);
  chain->image += size;
  chain->offset += size;
  return image;
}

// Until seal, the high address word of the first destination holds the
// instruction's 16-bit pointer site and the size of the complete block.
static inline void loom_aie4_chain_reference(loom_aie4_page_builder_t* builder,
                                             const loom_aie4_chain_t* chain,
                                             uint32_t site) {
  uint8_t* block = builder->bytes + AIE4_PAGE_BYTES - builder->data_size;
  iree_unaligned_store_le_u32(block + 12, site | (chain->size << 16));
}

static inline void loom_aie4_issue_chain(loom_aie4_page_builder_t* builder,
                                         const loom_aie4_chain_t* chain) {
  loom_aie4_chain_reference(builder, chain, builder->text_size + 2);
  loom_aie4_word(builder, AIE4_UC_DMA_WRITE_DES_SYNC);
}

// Adds a resident SRAM word to one relocated shim image before installation.
static inline void loom_aie4_apply_offset(loom_aie4_page_builder_t* builder,
                                          uint32_t offset, uint32_t address) {
  const uint32_t site = builder->text_size;
  loom_aie4_word(builder, builder->last_apply | (offset << 16));
  builder->last_apply = site;
  loom_aie4_word(builder, 1);
  loom_aie4_word(builder, address);
}

// Starts one reserved, fetch-aligned program copy to stopped cores. Join it
// on the same page, before issuing another DMA or enabling a destination.
void loom_aie4_start_install(loom_aie4_page_builder_t* builder, uint32_t count,
                             const uint32_t* addresses, uint32_t offset,
                             const uint8_t* contents, uint32_t length);

static inline void loom_aie4_join_install(loom_aie4_page_builder_t* builder) {
  loom_aie4_word(builder, AIE4_WAIT_UC_DMA | (AIE4_INSTALL_REGISTER << 16));
}

// Install one copy of each chunk on every destination. Full pages split on
// a fetch boundary. A final data word and its page padding can be partial.
iree_status_t loom_aie4_install_bytes(loom_aie4_page_builder_t* builder,
                                      uint32_t count, const uint32_t* addresses,
                                      uint32_t base,
                                      iree_const_byte_span_t contents);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_PAGE_H_
