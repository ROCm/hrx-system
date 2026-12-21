// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie4/controller_dma.h"

#include "loom/target/arch/amd/xdna/aie4/controller_list.h"
#include "loom/target/arch/amd/xdna/aie4/task_list.h"

enum {
  // Descriptor bank strides also include the controller's payload padding.
  AIE4_COMPUTE_BD_BYTES = 32,
  AIE4_COMPUTE_LOCK_BASE = 0xae000,
};

// The receive side exchanges free credits for ready credits. The send
// side returns those credits only after transferring the corresponding bytes.
static void loom_aie4_memory_credits(uint8_t* bd, uint32_t words, uint32_t lock,
                                     bool sending, uint32_t credits) {
  const uint32_t take = lock + sending;
  const uint32_t give = lock + !sending;
  iree_unaligned_store_le_u32(bd + 4, ((128u - credits) << 25) | words);
  iree_unaligned_store_le_u32(bd + 8,
                              (take << 20) | (credits << 11) | (give << 1) | 1);
}

// The zero step beyond the innermost packed rows revisits the panel.
// A finite iterator then advances to the next preloaded panel, if any.
static void loom_aie4_panel_dimensions(uint8_t* bd,
                                       const loom_aie4_panel_t* panel) {
  iree_unaligned_store_le_u32(bd + 12, panel->rows ? panel->columns : 0);
  iree_unaligned_store_le_u32(bd + 24, panel->step);
  iree_unaligned_store_le_u32(
      bd + 36, ((uint32_t)panel->rows << 19) | ((uint32_t)panel->columns << 5));
}

static void loom_aie4_relay_descriptors(loom_aie4_chain_t* chain,
                                        uint32_t destination, uint32_t address,
                                        const loom_aie4_fifo_t* fifo,
                                        bool sending) {
  const uint32_t words = fifo->transfer.remaining / 4;
  const loom_aie4_relay_t* relay = fifo->relay;
  const uint32_t first_lock = AIE4_MEMORY_LOCK_WINDOW + relay->free_lock;
  if (fifo->list) {
    const uint32_t bands = fifo->transfer.memory_records;
    uint8_t* bd = loom_aie4_next_image(chain, destination, 11 * 4);
    iree_unaligned_store_le_u32(bd, address / 4);
    loom_aie4_memory_credits(bd, bands * words, first_lock, sending, 1);
    if (sending) {
      // Each visit restores readiness. The producer writes the panel
      // only once and the group joins its last reader before reuse.
      const uint32_t ready = first_lock + 1;
      iree_unaligned_store_le_u32(
          bd + 8, (ready << 20) | (1u << 11) | (ready << 1) | 1u);
    }
    if (sending != fifo->ingress && bands > 1) {
      // The shim transmits one selector at a time. Transpose that
      // circuit so the core circuit walks contiguous bands.
      const uint32_t piece = relay->transfer.remaining / 4;
      iree_unaligned_store_le_u32(bd + 12, words);
      iree_unaligned_store_le_u32(bd + 16, piece);
      iree_unaligned_store_le_u32(bd + 36, (piece << 5) | (bands << 19));
    }
    return;
  }
  if (fifo->ingress) {
    // The writer takes all credits. A read returns one only after its
    // last visit to the panel. The step beyond the last wrap is zero.
    uint8_t* bd = loom_aie4_next_image(chain, destination, 11 * 4);
    iree_unaligned_store_le_u32(bd, address / 4);
    const uint32_t count = sending ? fifo->panel.read_words
                                   : words * fifo->transfer.memory_records;
    loom_aie4_memory_credits(bd, count, first_lock, sending,
                             sending ? 1u : relay->credits);
    if (sending) {
      loom_aie4_panel_dimensions(bd, &fifo->panel);
    }
    iree_unaligned_store_le_u32(bd + 40, fifo->cyclic ? 1u << 26 : 0);
    return;
  }
  // Each output producer has a two-record ring. The column sender
  // visits one slot from each ring in binding order. Both BDs keep
  // independent iterators. Only the last one ends the posted task.
  for (uint32_t slot = 0; slot < (sending ? 2u : 1u); ++slot) {
    const uint32_t part = sending ? slot : fifo->part;
    uint8_t* bd = loom_aie4_next_image(
        chain, destination + AIE4_COLUMN_BD_BYTES * slot, 11 * 4);
    iree_unaligned_store_le_u32(bd, address / 4 + 2 * part * words);
    loom_aie4_memory_credits(bd, words, first_lock + 2 * part, sending, 1);
    iree_unaligned_store_le_u32(bd + 24, words);
    const uint32_t next = sending && !slot;
    const uint32_t link = next || fifo->cyclic ? (1u << 26) | (next << 27) : 0;
    iree_unaligned_store_le_u32(bd + 40, 1u | link);
  }
}

static uint32_t loom_aie4_slot_stride(const loom_aie4_endpoint_t* endpoint) {
  return endpoint->facts->kind == LOOM_XDNA_TILE_KIND_COMPUTE
             ? AIE4_COMPUTE_BD_BYTES
             : AIE4_COLUMN_BD_BYTES;
}

// The task selector is relative to this engine's own descriptor bank.
static uint32_t loom_aie4_slot_address(const loom_aie4_endpoint_t* endpoint) {
  return endpoint->base + endpoint->engine.pool_base +
         endpoint->slot * loom_aie4_slot_stride(endpoint);
}

enum {
  // A dynamic wrap adds a register write and a masked burst write.
  AIE4_WRITE_WRAP_BYTES = 12 + 16,
};

void loom_aie4_shim_dimensions(uint8_t* bd, const loom_aie4_shim_task_t* shim,
                               uint32_t next) {
  iree_unaligned_store_le_u32(
      bd + 12, AIE4_SHIM_BURST | (shim->wraps[1] << LOOM_AIE4_SHIM_WRAP_BITS) |
                   shim->wraps[2]);
  iree_unaligned_store_le_u32(bd + 16, shim->wraps[0] << 19);
  iree_unaligned_store_le_u32(bd + 20, shim->steps[0] | next);
  iree_unaligned_store_le_u32(bd + 24, shim->steps[1]);
  iree_unaligned_store_le_u32(bd + 28, shim->iteration);
  iree_unaligned_store_le_u32(bd + 32, shim->steps[2] << 10);
}

void loom_aie4_bind_origin(loom_aie4_controller_t* job, uint32_t offset,
                           const loom_aie4_shim_piece_t* origin,
                           const loom_xdna_dma_facts_t* shim) {
  loom_aie4_controller_program_t* program = job->page.program;
  program->relocations[program->relocation_count++] =
      (iree_xdna_elf_relocation_record_t){
          .source_ordinal = origin->binding,
          .byte_offset = offset,
          .kind = IREE_XDNA_ELF_RELOCATION_KIND_SHIM_ADDRESS_57,
          .addend = (int64_t)origin->offset,
          .maximum_value = shim->address_maximum - origin->shim.span,
          .alignment = 4};
}

static void loom_aie4_descriptor(loom_aie4_controller_t* job,
                                 loom_aie4_chain_t* chain,
                                 const loom_aie4_transfer_t* transfer,
                                 uint32_t side, uint32_t length,
                                 const loom_aie4_fifo_t* fifo) {
  const loom_aie4_endpoint_t* endpoint = &transfer->endpoints[side];
  const loom_xdna_tile_facts_t* tile = endpoint->facts;
  const uint32_t destination = loom_aie4_slot_address(endpoint);
  // Draining a finite task leaves the channel enabled. Stopping a cyclic
  // endpoint also releases reset before the idle poll.
  const uint64_t channel = UINT64_C(1) << endpoint->ordinal;
  if (!(job->enabled_channels[side] & channel)) {
    loom_aie4_write(&job->page, endpoint->base + endpoint->engine.control, 0);
    job->enabled_channels[side] |= channel;
  }
  const uint32_t words = length / 4;
  switch (tile->kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC: {
      const loom_aie4_shim_index_t* selection =
          fifo ? &fifo->index : transfer->selection;
      const uint32_t count = selection && selection->segments
                                 ? selection->segments
                                 : 1u + transfer->followers;
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t address = destination + AIE4_COLUMN_BD_BYTES * i;
        const uint32_t offset = chain->offset;
        if (selection && selection->offset_address) {
          loom_aie4_apply_offset(
              &job->page, offset,
              selection->offset_address + i * selection->offset_stride);
        }
        uint8_t* bd = loom_aie4_next_image(chain, address, 9 * 4);
        // An indexed stream repeats the same traversal with offsets
        // supplied by the device. A chained record instead visits its
        // distinct bindings once under each local credit.
        const loom_aie4_shim_piece_t* piece = &transfer->origin;
        uint32_t piece_words = words;
        if (transfer->followers) {
          piece = &transfer[i].origin;
          piece_words = transfer[i].remaining / 4;
        } else if (fifo && fifo->pieces) {
          if (i) {
            piece = &fifo->pieces[i - 1];
          }
          piece_words = piece->length / 4;
        }
        const loom_aie4_shim_task_t* shim = &piece->shim;
        iree_unaligned_store_le_u32(bd + 8,
                                    piece_words * shim->records_per_issue);
        const uint32_t next =
            i + 1 < count ? (1u << 26) | ((endpoint->slot + i + 1) << 27) : 0;
        loom_aie4_shim_dimensions(bd, shim, next);
        loom_aie4_bind_origin(job, offset, piece, &tile->dma);
      }
      break;
    }
    case LOOM_XDNA_TILE_KIND_MEMORY: {
      const uint32_t address = tile->memory.local_load_base + endpoint->offset;
      if (fifo && fifo->relay) {
        loom_aie4_relay_descriptors(chain, destination, address, fifo, !side);
        break;
      }
      uint8_t* bd = loom_aie4_next_image(chain, destination, 11 * 4);
      iree_unaligned_store_le_u32(bd, address / 4);
      if (fifo && fifo->panel.step) {
        iree_unaligned_store_le_u32(bd + 4, fifo->panel.read_words);
        loom_aie4_panel_dimensions(bd, &fifo->panel);
        iree_unaligned_store_le_u32(bd + 40, fifo->panel.last_window);
      } else {
        iree_unaligned_store_le_u32(bd + 4, words * transfer->memory_records);
      }
      // Both inert lock fields address this tile's own lock window.
      iree_unaligned_store_le_u32(bd + 8, (AIE4_MEMORY_LOCK_WINDOW << 20) |
                                              (AIE4_MEMORY_LOCK_WINDOW << 1));
      break;
    }
    case LOOM_XDNA_TILE_KIND_COMPUTE: {
      uint8_t* bd = loom_aie4_next_image(chain, destination, 6 * 4);
      iree_unaligned_store_le_u32(bd, ((endpoint->offset / 4) << 16) | words);
      if (fifo) {
        // Ingress takes a free credit and publishes a ready credit.
        // Egress does the reverse. Acquire -1 consumes one available credit.
        const bool ingress = side == 1;
        const loom_aie4_core_ring_t* ring = &fifo->rings[side];
        const uint32_t take = ring->free_lock + !ingress;
        const uint32_t give = ring->free_lock + ingress;
        iree_unaligned_store_le_u32(bd + 16, ring->iteration);
        const uint32_t link =
            fifo->cyclic ? (1u << 26) | ((uint32_t)endpoint->slot << 27) : 0;
        iree_unaligned_store_le_u32(bd + 20, take | (127u << 5) | (1u << 12) |
                                                 (give << 13) | (1u << 18) |
                                                 link);
      }
      break;
    }
  }
}

iree_status_t loom_aie4_reserve_addresses(loom_aie4_controller_t* job,
                                          uint32_t count) {
  loom_aie4_controller_program_t* program = job->page.program;
  return iree_arena_grow_array(
      job->page.arena, program->relocation_count,
      program->relocation_count + count, sizeof(*program->relocations),
      &job->relocation_capacity, (void**)&program->relocations);
}

iree_status_t loom_aie4_install_address(loom_aie4_controller_t* controller,
                                        uint32_t destination, uint32_t binding,
                                        uint64_t maximum) {
  loom_aie4_page_builder_t* page = &controller->page;
  IREE_RETURN_IF_ERROR(loom_aie4_reserve_addresses(controller, 1));
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 4, AIE4_UC_DMA_BD_BYTES + 16));
  loom_aie4_chain_t chain = loom_aie4_begin_chain(page, 1, 16);
  loom_aie4_controller_program_t* program = page->program;
  program->relocations[program->relocation_count++] =
      (iree_xdna_elf_relocation_record_t){
          .source_ordinal = binding,
          .byte_offset = chain.offset,
          .kind = IREE_XDNA_ELF_RELOCATION_KIND_CONTROLLER_ADDRESS_64,
          .maximum_value = maximum,
          .alignment = 4};
  loom_aie4_next_image(&chain, destination, 8);
  loom_aie4_issue_chain(page, &chain);
  return iree_ok_status();
}

static uint32_t loom_aie4_task_bytes(const loom_aie4_endpoint_t* endpoint) {
  return 12u * (1u + endpoint->repeats / LOOM_AIE4_TASK_REPEAT_LIMIT);
}

// The iterator belongs to the BD. Queueing it again preserves the next
// slot even when a task ends partway through a ring rotation.
static void loom_aie4_queue_tasks(loom_aie4_controller_t* job,
                                  const loom_aie4_endpoint_t* endpoint) {
  const uint32_t queue = endpoint->base + endpoint->engine.control + 4;
  uint32_t remaining = (uint32_t)endpoint->repeats + 1;
  do {
    const uint32_t count = iree_min(remaining, LOOM_AIE4_TASK_REPEAT_LIMIT);
    loom_aie4_write(&job->page, queue, endpoint->slot | ((count - 1) << 16));
    remaining -= count;
  } while (remaining);
}

static void loom_aie4_wait_idle(loom_aie4_controller_t* job,
                                const loom_aie4_endpoint_t* endpoint) {
  loom_aie4_join_engine(&job->page, endpoint->base, endpoint->engine);
}

// Read a word count into controller register zero and forward it to
// installed descriptors. The length follows a 32-bit column address or
// a 57-bit external address.
static void loom_aie4_read_length(loom_aie4_controller_t* job,
                                  uint32_t address) {
  loom_aie4_word(&job->page, AIE4_READ32);
  loom_aie4_word(&job->page, address);
}

static void loom_aie4_write_count(loom_aie4_controller_t* job,
                                  uint32_t address) {
  loom_aie4_word(&job->page, AIE4_WRITE32_D);
  loom_aie4_word(&job->page, address);
  loom_aie4_word(&job->page, 0);
}

static void loom_aie4_write_length(loom_aie4_controller_t* job,
                                   const loom_aie4_endpoint_t* endpoint,
                                   uint32_t slot, bool live_wrap) {
  const uint32_t base =
      loom_aie4_slot_address(endpoint) + slot * AIE4_COLUMN_BD_BYTES;
  const uint32_t offset =
      endpoint->facts->kind == LOOM_XDNA_TILE_KIND_MEMORY ? 4 : 8;
  loom_aie4_write_count(job, base + offset);
  if (live_wrap && endpoint->facts->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC) {
    // The count encodes the two wrap fields. Restore the burst setting
    // that shares their word before queuing the installed descriptor.
    loom_aie4_write_count(job, base + 12);
    loom_aie4_masked(&job->page, AIE4_MASK_WRITE32, base + 12, AIE4_SHIM_BURST,
                     AIE4_SHIM_BURST);
  }
}

void loom_aie4_add_transfer(loom_aie4_transfer_batch_t* batch, uint32_t index,
                            const loom_aie4_transfer_t* transfer) {
  batch->members |= UINT32_C(1) << index;
  batch->followers += transfer->followers;
  if (transfer->selection) {
    // Relocate one displacement, then shorten both ends of the transfer.
    batch->task_bytes += 12;
    if (transfer->selection->words_address) {
      batch->task_bytes +=
          8 + 2 * 12 +
          (transfer->selection->live_wrap ? AIE4_WRITE_WRAP_BYTES : 0);
    }
  }
  for (uint32_t side = 0; side < 2; ++side) {
    batch->task_bytes += loom_aie4_task_bytes(&transfer->endpoints[side]);
    batch->image_bytes += loom_aie4_slot_stride(&transfer->endpoints[side]);
  }
}

iree_status_t loom_aie4_issue_transfers(loom_aie4_controller_t* job,
                                        const loom_aie4_transfer_batch_t* batch,
                                        loom_aie4_transfer_t* window) {
  const uint32_t count = iree_math_count_ones_u32(batch->members);
  const uint32_t followers = batch->followers;
  IREE_RETURN_IF_ERROR(loom_aie4_reserve_addresses(job, count + followers));
  const uint32_t descriptors = 2 * count + followers;
  const uint32_t image_bytes =
      batch->image_bytes + followers * AIE4_COLUMN_BD_BYTES;
  // Standalone transfers use one task per endpoint. Only the shim may
  // repeat during a column gather or scatter, in a single direction.
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(&job->page, 4 + 56 * count + batch->task_bytes,
                        descriptors * AIE4_UC_DMA_BD_BYTES + image_bytes));
  loom_aie4_chain_t chain =
      loom_aie4_begin_chain(&job->page, descriptors, image_bytes);
  for (uint32_t mask = batch->members; mask; mask &= mask - 1) {
    loom_aie4_transfer_t* transfer =
        &window[iree_math_count_trailing_zeros_u32(mask)];
    const uint32_t length = transfer->issue_length;
    for (uint32_t i = 0; i < 2; ++i) {
      loom_aie4_descriptor(job, &chain, transfer, i, length, NULL);
    }
    if (transfer->remaining > length) {
      // A full compute SRAM transfer spills exactly the final word. All
      // steps are positive, so that word ends the binding envelope.
      const bool ingress = !transfer->endpoints[0].tile.row;
      transfer->endpoints[ingress].offset += length;
      transfer->remaining = transfer->issue_length = 4;
      transfer->origin.offset += transfer->origin.shim.span - 4;
      transfer->origin.shim =
          (loom_aie4_shim_task_t){.span = 4, .records_per_issue = 1};
    }
  }
  // Install all idle endpoints before arming each receiver and its sender.
  loom_aie4_issue_chain(&job->page, &chain);
  for (uint32_t mask = batch->members; mask; mask &= mask - 1) {
    const loom_aie4_transfer_t* transfer =
        &window[iree_math_count_trailing_zeros_u32(mask)];
    if (transfer->selection && transfer->selection->words_address) {
      loom_aie4_read_length(job, transfer->selection->words_address);
      for (uint32_t side = 0; side < 2; ++side) {
        loom_aie4_write_length(job, &transfer->endpoints[side], 0,
                               transfer->selection->live_wrap);
      }
    }
    loom_aie4_queue_tasks(job, &transfer->endpoints[1]);
    loom_aie4_queue_tasks(job, &transfer->endpoints[0]);
  }
  for (uint32_t mask = batch->members; mask; mask &= mask - 1) {
    const loom_aie4_transfer_t* transfer =
        &window[iree_math_count_trailing_zeros_u32(mask)];
    loom_aie4_wait_idle(job, &transfer->endpoints[1]);
    loom_aie4_wait_idle(job, &transfer->endpoints[0]);
  }
  return iree_ok_status();
}

static void loom_aie4_ring_locks(loom_aie4_page_builder_t* page,
                                 uint32_t address, uint32_t capacity) {
  loom_aie4_write(page, address, capacity);
  loom_aie4_write(page, address + AIE4_LOCK_STRIDE, 0);
}

iree_status_t loom_aie4_prepare_list_panel(loom_aie4_controller_t* job,
                                           const loom_aie4_fifo_t* fifo,
                                           uint32_t shape) {
  const loom_aie4_transfer_t* inner = &fifo->transfer;
  const loom_aie4_transfer_t* outer = &fifo->relay->transfer;
  const uint32_t side = fifo->ingress;
  const loom_aie4_endpoint_t* local = &inner->endpoints[side];
  const loom_aie4_endpoint_t* column = &outer->endpoints[side];
  const loom_aie4_core_ring_t* ring = &fifo->rings[side];
  const uint32_t images = 2 * AIE4_COLUMN_BD_BYTES + AIE4_COMPUTE_BD_BYTES;
  loom_aie4_page_builder_t* page = &job->page;
  const uint32_t patches = shape ? 3 * 8 + 4 * 12 : 0;
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(page, 7 * 12 + 4 + patches,
                                         3 * AIE4_UC_DMA_BD_BYTES + images));
  loom_aie4_ring_locks(page,
                       column->base + AIE4_MEMORY_LOCK_BASE +
                           AIE4_LOCK_STRIDE * fifo->relay->free_lock,
                       1);
  loom_aie4_ring_locks(
      page,
      local->base + AIE4_COMPUTE_LOCK_BASE + AIE4_LOCK_STRIDE * ring->free_lock,
      ring->capacity);
  loom_aie4_chain_t chain = loom_aie4_begin_chain(page, 3, images);
  loom_aie4_descriptor(job, &chain, outer, side, outer->remaining, fifo);
  loom_aie4_descriptor(job, &chain, inner, !side, inner->remaining, fifo);
  loom_aie4_descriptor(job, &chain, inner, side, inner->remaining, fifo);
  loom_aie4_issue_chain(page, &chain);
  if (shape) {
    // Consume the writer's result before another writer or the payload
    // program claims this SRAM. Only lengths vary, never the ring pitch.
    const uint32_t address = loom_aie4_slot_address(column);
    loom_aie4_read_length(job, shape + 4 * AIE4_PANEL_CORE_LENGTH);
    loom_aie4_write_count(job, loom_aie4_slot_address(local));
    loom_aie4_read_length(job, shape + 4 * AIE4_PANEL_COLUMN_LENGTH);
    loom_aie4_write_count(job, address + 4);
    loom_aie4_write_count(job,
                          loom_aie4_slot_address(&inner->endpoints[!side]) + 4);
    if (inner->memory_records > 1) {
      loom_aie4_read_length(job, shape + 4 * AIE4_PANEL_COLUMN_STRIDE);
      loom_aie4_write_count(job, address + 12);
    }
  }
  return iree_ok_status();
}

// Each ready count starts empty. A new input can begin arriving while
// the core circuits are being set up. Outputs wait for the first producer.
static iree_status_t loom_aie4_start_relay(loom_aie4_controller_t* job,
                                           const loom_aie4_fifo_t* fifo) {
  const loom_aie4_transfer_t* transfer = &fifo->relay->transfer;
  if (fifo->list) {
    const loom_aie4_endpoint_t* panel = &transfer->endpoints[fifo->ingress];
    IREE_RETURN_IF_ERROR(
        loom_aie4_reserve(&job->page, loom_aie4_task_bytes(panel), 0));
    loom_aie4_queue_tasks(job, panel);
    return iree_ok_status();
  }
  const uint32_t tasks = loom_aie4_task_bytes(&transfer->endpoints[0]) +
                         loom_aie4_task_bytes(&transfer->endpoints[1]);
  const uint32_t locks = fifo->ingress ? 2 : 4;
  const uint32_t descriptors = fifo->ingress ? 2 : 3;
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(
      &job->page, 12 * locks + 24 + 4 * descriptors + tasks, 64 * descriptors));
  const uint32_t lock = transfer->endpoints[fifo->ingress].base +
                        AIE4_MEMORY_LOCK_BASE +
                        AIE4_LOCK_STRIDE * fifo->relay->free_lock;
  for (uint32_t i = 0; i < locks; ++i) {
    loom_aie4_write(&job->page, lock + i * AIE4_LOCK_STRIDE,
                    i & 1 ? 0 : fifo->relay->credits);
  }
  loom_aie4_chain_t chain = loom_aie4_begin_chain(
      &job->page, descriptors, descriptors * AIE4_COLUMN_BD_BYTES);
  for (int i = 1; i >= 0; --i) {
    loom_aie4_descriptor(job, &chain, transfer, i, transfer->remaining, fifo);
  }
  loom_aie4_issue_chain(&job->page, &chain);
  for (int i = 1; i >= 0; --i) {
    // A record limit gives the task writer sole ownership of the shim kick.
    if (!fifo->limit || transfer->endpoints[i].tile.row) {
      loom_aie4_queue_tasks(job, &transfer->endpoints[i]);
    }
  }
  return iree_ok_status();
}

// The controller patches external addresses before installing a chain.
// Live counts update the installed descriptors before their heads run.
static void loom_aie4_apply_lengths(loom_aie4_controller_t* job,
                                    const loom_aie4_fifos_t* fifos,
                                    uint32_t index) {
  const loom_aie4_fifo_t* fifo = &fifos->members[index];
  if (index != fifo->source) {
    // The task writer's SRAM can already belong to another program.
    // Its inactive receiver BD preserves the live length. Only the
    // upper half of that word (the SRAM origin) can differ across peers.
    const loom_aie4_endpoint_t* source =
        &fifos->members[fifo->source].transfer.endpoints[1];
    const loom_aie4_endpoint_t* local = &fifo->transfer.endpoints[1];
    const uint32_t address = loom_aie4_slot_address(local);
    loom_aie4_read_length(job, loom_aie4_slot_address(source));
    loom_aie4_write_count(job, address);
    if (source->offset != local->offset) {
      loom_aie4_masked(&job->page, AIE4_MASK_WRITE32, address, 0xffff0000u,
                       ((uint32_t)local->offset / 4) << 16);
    }
    return;
  }
  for (uint32_t i = 0; i < fifo->index.segments; ++i) {
    loom_aie4_read_length(
        job, fifo->index.words_address + i * fifo->index.words_stride);
    loom_aie4_write_length(job, &fifo->transfer.endpoints[!fifo->ingress], i,
                           fifo->index.live_wrap);
  }
}

// The finite shim always drains. A local ring or relay can remain
// armed after the last credit and must then be reset.
static bool loom_aie4_endpoint_is_cyclic(const loom_aie4_fifo_t* fifo,
                                         uint32_t side) {
  return fifo->cyclic &&
         (fifo->rings[side].capacity || (fifo->relay && !fifo->list));
}

static uint32_t loom_aie4_finish_bytes(bool cyclic) {
  // One idle poll, preceded by two control writes for a reset.
  return 16 + (cyclic ? 24 : 0);
}

void loom_aie4_add_fifo_endpoint(loom_aie4_fifo_plan_t* plan, uint32_t index,
                                 const loom_aie4_fifo_t* fifo, uint32_t side) {
  if (fifo->list && !fifo->relay && side != fifo->ingress) {
    plan->lists |= UINT64_C(1) << index;
    plan->finish_bytes += 32;  // Marker and engine idle polls.
    return;
  }
  const loom_aie4_endpoint_t* endpoint = &fifo->transfer.endpoints[side];
  plan->endpoints[side] |= UINT64_C(1) << index;
  plan->task_bytes[side] += loom_aie4_task_bytes(endpoint);
  if (endpoint->facts->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC) {
    plan->shims += iree_max(1u, fifo->index.segments);
  }
  plan->finish_bytes +=
      loom_aie4_finish_bytes(loom_aie4_endpoint_is_cyclic(fifo, side));
}

void loom_aie4_add_relay(loom_aie4_fifo_plan_t* plan, uint32_t index,
                         const loom_aie4_fifo_t* fifo) {
  plan->relays |= UINT64_C(1) << index;
  if (fifo->list) {
    plan->lists |= UINT64_C(1) << index;
    plan->finish_bytes += 32 + loom_aie4_finish_bytes(false);
    return;
  }
  ++plan->shims;
  plan->finish_bytes +=
      loom_aie4_finish_bytes(false) + loom_aie4_finish_bytes(fifo->cyclic);
}

// A whole shim descriptor list and all its runtime patches share a page.
// A batch can combine disjoint lists up to the size of one hardware pool.
typedef struct loom_aie4_fifo_batch_t {
  // Local FIFO indices, in source order.
  uint64_t members;
  // FIFO indices with live lengths to install before queueing.
  uint64_t variable;
  // Descriptors for the local core rings.
  uint32_t core_slots;
  // Shim and memory descriptors, including segmented tails.
  uint32_t column_slots;
  // Resident displacements applied before installation.
  uint32_t patches;
  // Controller bytes to read and install live lengths and wraps.
  uint32_t length_bytes;
} loom_aie4_fifo_batch_t;

static uint32_t loom_aie4_batch_fifos(const loom_aie4_fifos_t* fifos,
                                      const loom_aie4_fifo_plan_t* plan,
                                      loom_aie4_fifo_batch_t* batches) {
  uint32_t count = 0;
  loom_aie4_fifo_batch_t batch = {0};
  const uint64_t prepared = plan->lists & plan->relays;
  for (uint64_t mask = (plan->endpoints[0] | plan->endpoints[1]) & ~prepared;
       mask; mask &= mask - 1) {
    const uint32_t index = iree_math_count_trailing_zeros_u64(mask);
    const uint64_t bit = UINT64_C(1) << index;
    const loom_aie4_fifo_t* fifo = &fifos->members[index];
    const bool link = fifo->rings[0].capacity && fifo->rings[1].capacity;
    const uint32_t slots = !link && (plan->endpoints[!fifo->ingress] & bit)
                               ? iree_max(1u, fifo->index.segments)
                               : 0;
    if (fifos->segmented && batch.column_slots &&
        (link || batch.column_slots + slots > LOOM_AIE4_SHIM_POOL_SLOTS)) {
      batches[count++] = batch;
      batch = (loom_aie4_fifo_batch_t){0};
    }
    batch.members |= bit;
    batch.core_slots +=
        ((plan->endpoints[0] & bit) && fifo->rings[0].capacity) +
        ((plan->endpoints[1] & bit) && fifo->rings[1].capacity);
    batch.column_slots += slots;
    if (slots && fifo->index.offset_address &&
        fifo->transfer.endpoints[!fifo->ingress].facts->kind ==
            LOOM_XDNA_TILE_KIND_SHIM_NOC) {
      batch.patches += slots;
    }
    if (slots && fifo->index.words_address) {
      batch.variable |= bit;
      const bool wrap = fifo->index.live_wrap &&
                        fifo->transfer.endpoints[!fifo->ingress].facts->kind ==
                            LOOM_XDNA_TILE_KIND_SHIM_NOC;
      batch.length_bytes +=
          slots * (8 + 12 + (wrap ? AIE4_WRITE_WRAP_BYTES : 0));
    } else if (fifo->source != index) {
      const loom_aie4_fifo_t* source = &fifos->members[fifo->source];
      if (source->relay && source->list && source->list->bound) {
        batch.variable |= bit;
        batch.length_bytes += 8 + 12 + 16;  // Read, write, optional origin.
      }
    }
  }
  if (batch.members) {
    batches[count++] = batch;
  }
  return count;
}

// Spread program DMA over the remaining descriptor batches. Each copy,
// its join and the independent descriptor setup share one controller page.
static uint32_t loom_aie4_program_slice(uint32_t remaining, uint32_t batches,
                                        uint32_t text, uint32_t data) {
  const uint32_t prefix = (uint32_t)iree_host_align(
      AIE4_PREFIX_BYTES + text + AIE4_TRAILER_BYTES, 16);
  // One shim pool, all local rings, and one install descriptor per
  // destination still leave room for at least one instruction fetch.
  IREE_ASSERT_LE(prefix + data + LOOM_AIE4_FETCH_BYTES, AIE4_PAGE_BYTES);
  const uint32_t capacity =
      (AIE4_PAGE_BYTES - prefix - data) & ~(LOOM_AIE4_FETCH_BYTES - 1u);
  const uint32_t length = (uint32_t)iree_host_align(
      (remaining + batches - 1) / batches, LOOM_AIE4_FETCH_BYTES);
  return iree_min(remaining, iree_min(length, capacity));
}

iree_status_t loom_aie4_prepare_fifos(
    loom_aie4_controller_t* job, const loom_aie4_fifos_t* fifos,
    const loom_aie4_fifo_plan_t* plan,
    const loom_aie4_pending_program_t* pending) {
  IREE_RETURN_IF_ERROR(loom_aie4_reserve_addresses(job, plan->shims));
  for (uint64_t mask = plan->relays; mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* fifo =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    IREE_RETURN_IF_ERROR(loom_aie4_start_relay(job, fifo));
  }
  loom_aie4_fifo_batch_t batches[LOOM_AIE4_FIFO_LIMIT];
  const uint32_t batch_count = loom_aie4_batch_fifos(fifos, plan, batches);
  const uint32_t program_bytes = (uint32_t)pending->contents.data_length;
  uint32_t offset = 0;
  for (uint32_t b = 0; b < batch_count; ++b) {
    const bool last = b + 1 == batch_count;
    const loom_aie4_fifo_batch_t* batch = &batches[b];
    const uint32_t core_slots = batch->core_slots;
    const uint32_t column_slots = batch->column_slots;
    const uint32_t patches = batch->patches;
    const uint32_t count = core_slots + column_slots;
    const uint32_t images = core_slots * AIE4_COMPUTE_BD_BYTES +
                            column_slots * AIE4_COLUMN_BD_BYTES;
    // One synchronous chain, two locks per ring, up to one channel
    // enable per descriptor and one APPLY_OFFSET_SRAM per patch.
    uint32_t text = 4 + 24 * core_slots + 12 * (count + patches);
    uint32_t data = count * AIE4_UC_DMA_BD_BYTES + images;
    // Update lengths during the next copy, before enabling any queue.
    if (b) {
      text += batches[b - 1].length_bytes;
    }
    if (last) {
      text += batch->length_bytes;
    }
    const bool install = offset < program_bytes;
    uint32_t length = 0;
    if (install) {
      text += 8 + 4;  // UC_DMA_WRITE_DES and WAIT_UC_DMA.
      data += pending->count * AIE4_UC_DMA_BD_BYTES;
      length = loom_aie4_program_slice(program_bytes - offset, batch_count - b,
                                       text, data);
      data += (uint32_t)iree_host_align(length, 16);
    }
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(&job->page, text, data));
    if (install) {
      loom_aie4_start_install(&job->page, pending->count, pending->bases,
                              offset, pending->contents.data + offset, length);
      offset += length;
    }
    for (uint64_t mask = b ? batches[b - 1].variable : 0; mask;
         mask &= mask - 1) {
      loom_aie4_apply_lengths(job, fifos,
                              iree_math_count_trailing_zeros_u64(mask));
    }
    loom_aie4_chain_t chain = loom_aie4_begin_chain(&job->page, count, images);
    for (uint64_t mask = batch->members; mask; mask &= mask - 1) {
      const uint32_t f = iree_math_count_trailing_zeros_u64(mask);
      const loom_aie4_fifo_t* fifo = &fifos->members[f];
      const loom_aie4_transfer_t* transfer = &fifo->transfer;
      for (uint32_t i = 0; i < 2; ++i) {
        if (!(plan->endpoints[i] & (UINT64_C(1) << f))) {
          continue;
        }
        const loom_aie4_core_ring_t* ring = &fifo->rings[i];
        if (ring->capacity) {
          const uint32_t lock = transfer->endpoints[i].base +
                                AIE4_COMPUTE_LOCK_BASE +
                                AIE4_LOCK_STRIDE * ring->free_lock;
          loom_aie4_ring_locks(&job->page, lock, ring->capacity);
        }
        loom_aie4_descriptor(job, &chain, transfer, i, transfer->remaining,
                             fifo);
      }
    }
    if (install) {
      loom_aie4_join_install(&job->page);
    }
    loom_aie4_issue_chain(&job->page, &chain);
    if (last) {
      for (uint64_t mask = batch->variable; mask; mask &= mask - 1) {
        loom_aie4_apply_lengths(job, fifos,
                                iree_math_count_trailing_zeros_u64(mask));
      }
    }
  }
  // A large image may need more pages than the descriptor batches supply.
  if (offset < program_bytes) {
    IREE_RETURN_IF_ERROR(loom_aie4_install_bytes(
        &job->page, pending->count, pending->bases, offset,
        iree_make_const_byte_span(pending->contents.data + offset,
                                  program_bytes - offset)));
  }
  return iree_ok_status();
}

iree_status_t loom_aie4_start_fifos(loom_aie4_controller_t* job,
                                    const loom_aie4_fifos_t* fifos,
                                    const loom_aie4_fifo_plan_t* plan,
                                    uint32_t core_bytes) {
  // Keep startup, DONE polls, drains and teardown together. Large groups
  // can prepost each direction on its own page while cores are disabled.
  const uint32_t run_bytes = core_bytes + plan->finish_bytes;
  const uint32_t* task_bytes = plan->task_bytes;
  const uint32_t total_bytes = run_bytes + task_bytes[0] + task_bytes[1];
  const uint32_t limit =
      AIE4_PAGE_BYTES - AIE4_PREFIX_BYTES - AIE4_TRAILER_BYTES;
  static_assert(12 * LOOM_AIE4_TASK_QUEUE_DEPTH * LOOM_AIE4_FIFO_LIMIT <=
                    AIE4_PAGE_BYTES - AIE4_PREFIX_BYTES - AIE4_TRAILER_BYTES,
                "one direction of a full set of FIFOs must fit on a page");
  if (total_bytes <= limit) {
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(&job->page, total_bytes, 0));
  }
  for (int i = 1; i >= 0; --i) {
    if (total_bytes > limit) {
      IREE_RETURN_IF_ERROR(loom_aie4_reserve(&job->page, task_bytes[i], 0));
    }
    for (uint64_t mask = plan->endpoints[i]; mask; mask &= mask - 1) {
      const uint32_t f = iree_math_count_trailing_zeros_u64(mask);
      const loom_aie4_fifo_t* fifo = &fifos->members[f];
      if (!fifo->limit || fifo->transfer.endpoints[i].tile.row) {
        loom_aie4_queue_tasks(job, &fifo->transfer.endpoints[i]);
      }
    }
  }
  return loom_aie4_reserve(&job->page, run_bytes, 0);
}

static void loom_aie4_stop_cyclic(loom_aie4_controller_t* job,
                                  const loom_aie4_endpoint_t* endpoint) {
  loom_aie4_stop_engine(&job->page, endpoint->base, endpoint->engine);
}

// All workers are DONE. An input's final ready credit has been consumed
// and an output can have no further publications. Join the finite peer
// before resetting the local DMA. It may have started another iteration,
// but no word or ready credit remains to complete it. A shared sender is
// joined by its first receiver.
void loom_aie4_finish_fifos(loom_aie4_controller_t* job,
                            const loom_aie4_fifos_t* fifos,
                            const loom_aie4_fifo_plan_t* plan) {
  for (uint64_t mask = plan->relays; mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* fifo =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    const loom_aie4_endpoint_t* endpoints = fifo->relay->transfer.endpoints;
    if (!fifo->list) {
      loom_aie4_wait_idle(job, &endpoints[!fifo->ingress]);
    }
    if (fifo->cyclic && !fifo->list) {
      loom_aie4_stop_cyclic(job, &endpoints[fifo->ingress]);
    } else {
      loom_aie4_wait_idle(job, &endpoints[fifo->ingress]);
    }
  }
  for (uint64_t mask = plan->endpoints[0] | plan->endpoints[1]; mask;
       mask &= mask - 1) {
    const uint32_t f = iree_math_count_trailing_zeros_u64(mask);
    const loom_aie4_fifo_t* fifo = &fifos->members[f];
    // Join any finite peer before stopping its cyclic core endpoint.
    const uint32_t first = fifo->cyclic ? !fifo->ingress : 1;
    for (uint32_t i = 0; i < 2; ++i) {
      const uint32_t side = first ^ i;
      if (!(plan->endpoints[side] & (UINT64_C(1) << f))) {
        continue;
      }
      const loom_aie4_endpoint_t* endpoint = &fifo->transfer.endpoints[side];
      if (loom_aie4_endpoint_is_cyclic(fifo, side)) {
        loom_aie4_stop_cyclic(job, endpoint);
      } else {
        loom_aie4_wait_idle(job, endpoint);
      }
    }
  }
}
