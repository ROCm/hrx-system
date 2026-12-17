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
#include "loom/target/arch/amd/xdna/aie4/shim.h"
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
  AIE4_UC_DMA_BD_BYTES = 16,
  // Descriptor bank strides also include the controller's payload padding.
  AIE4_COMPUTE_BD_BYTES = 32,
  AIE4_COLUMN_BD_BYTES = 48,
  AIE4_UC_DMA_BD_NEXT = 1u << 16,
  AIE4_UC_DMA_BD_LOCAL = 1u << 18,
  AIE4_WRITE32_D = 0x0b | (2u << 16),
  AIE4_READ32 = 0x0c,
  AIE4_MASK_POLL32 = 0x14,
  AIE4_APPLY_OFFSET_SRAM = 0x24,
  AIE4_EOF = 0xff,
  AIE4_CORE_CONTROL = 0xa3000,
  AIE4_CORE_STATUS = 0xa3004,
  AIE4_CORE_ENABLE = 1u,
  AIE4_CORE_RESET = 2u,
  AIE4_CORE_DONE = 1u << 20,
  AIE4_COMPUTE_LOCK_BASE = 0xae000,
  AIE4_MEMORY_LOCK_BASE = 0x10000,
  AIE4_MEMORY_LOCK_WINDOW = 448,
  AIE4_LOCK_STRIDE = 16,
};

typedef struct loom_aie4_switch_t {
  // Data outputs of this switch, indexed by dense destination ordinal.
  const loom_aie4_switch_port_t* masters;
  // Array aperture address of this tile.
  uint32_t base;
  // Sources already put into circuit mode by this entry.
  uint32_t enabled;
  // Programmable masters with unknown selections on first use.
  uint32_t inherited;
  // Masters left connected by this entry, including idle circuits.
  uint32_t connected;
  // Physical slave selected by each connected master.
  uint8_t selectors[32];
  // Masters needed by the group being established.
  uint32_t requested;
  // Slaves that will carry traffic in that group.
  uint32_t flowing;
} loom_aie4_switch_t;

typedef struct loom_aie4_controller_t {
  // Invocation-local storage for output and route planning.
  iree_arena_allocator_t* arena;
  // Product receiving pages, bindings, and relocations.
  loom_aie4_program_t* program;
  // Last sealed page, linked when the next page length is known.
  loom_aie4_page_t* tail;
  // Circuit planner reused after each group of transfers drains.
  loom_xdna_array_route_builder_t routes;
  // Switches with connected masters, indexed by physical tile.
  uint64_t connected_switches;
  // DMA channels released from reset, indexed by direction and array ordinal.
  uint64_t enabled_channels[2];
  // Shim, memory and compute switch state across successive drained groups.
  loom_aie4_switch_t
      switches[LOOM_AIE4_COLUMN_LIMIT * (2 + LOOM_AIE4_COMPUTE_ROWS)];
  // Instruction image still resident on each physical core.
  const loom_aie4_worker_image_t* installed[LOOM_AIE4_COLUMN_LIMIT]
                                           [LOOM_AIE4_COMPUTE_ROWS];
  // Exclusive upper bound on binding indices in the selected ABI.
  uint32_t binding_limit;
  // Capacity of the dense binding table, including inferred slots.
  iree_host_size_t binding_capacity;
  // Capacity of the dynamic relocation array.
  iree_host_size_t relocation_capacity;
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

static loom_aie4_chain_t loom_aie4_begin_chain(loom_aie4_controller_t* job,
                                               uint32_t count,
                                               uint32_t image_bytes) {
  const uint32_t prefix = count * AIE4_UC_DMA_BD_BYTES;
  const uint32_t offset = job->data_size + prefix;
  const uint32_t size = prefix + image_bytes;
  job->data_size += size;
  uint8_t* block = job->bytes + AIE4_PAGE_BYTES - job->data_size;
  return (loom_aie4_chain_t){.destination = block,
                             .image = block + prefix,
                             .offset = offset,
                             .remaining = count,
                             .size = size};
}

static void loom_aie4_destination(loom_aie4_chain_t* chain, uint32_t address,
                                  uint32_t length) {
  uint8_t* bd = chain->destination;
  const uint32_t next = --chain->remaining ? AIE4_UC_DMA_BD_NEXT : 0;
  iree_unaligned_store_le_u32(bd, AIE4_UC_DMA_BD_LOCAL | next | (length / 4));
  iree_unaligned_store_le_u32(bd + 4, (uint32_t)(chain->image - bd));
  iree_unaligned_store_le_u32(bd + 8, address);
  iree_unaligned_store_le_u32(bd + 12, 0);
  chain->destination += AIE4_UC_DMA_BD_BYTES;
}

// Register images have reserved fields and alignment padding.
static uint8_t* loom_aie4_next_image(loom_aie4_chain_t* chain, uint32_t address,
                                     uint32_t length) {
  loom_aie4_destination(chain, address, length);
  const uint32_t size = (uint32_t)iree_host_align(length, 16);
  uint8_t* image = chain->image;
  memset(image, 0, size);
  chain->image += size;
  chain->offset += size;
  return image;
}

// Submit after all runtime offsets have been applied. Borrow the high
// address word of the first destination for the command site and block size.
static void loom_aie4_issue_chain(loom_aie4_controller_t* job,
                                  const loom_aie4_chain_t* chain) {
  uint8_t* block = job->bytes + AIE4_PAGE_BYTES - job->data_size;
  iree_unaligned_store_le_u32(block + 12, job->text_size | (chain->size << 16));
  loom_aie4_word(job, AIE4_UC_DMA_WRITE_DES_SYNC);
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
    const uint32_t site = iree_unaligned_load_le_u16(block + 12);
    const uint32_t size = iree_unaligned_load_le_u16(block + 14);
    destination -= size;
    memcpy(bytes + destination, block, size);
    iree_unaligned_store_le_u32(bytes + destination + 12, 0);
    iree_unaligned_store_le_u32(
        bytes + site,
        AIE4_UC_DMA_WRITE_DES_SYNC | ((destination - AIE4_HEADER_BYTES) << 16));
    source += size;
  }
  // Each pending offset instruction holds its predecessor and the location
  // of its own shim image, even when many images share one DMA command.
  while (job->last_apply) {
    uint8_t* command = bytes + job->last_apply;
    job->last_apply = iree_unaligned_load_le_u16(command);
    const uint32_t image =
        data_offset + iree_unaligned_load_le_u16(command + 2);
    iree_unaligned_store_le_u32(
        command, AIE4_APPLY_OFFSET_SRAM | ((image - AIE4_HEADER_BYTES) << 16));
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
  // First configuration byte for this tile in the array aperture.
  uint32_t base;
  // Tile-relative byte offset for an SRAM endpoint.
  uint32_t offset;
  // Native descriptor, queue and status registers.
  loom_aie4_dma_engine_t engine;
  // Resolved by circuit placement along with the DMA engine.
  const loom_xdna_tile_facts_t* facts;
  // Selector within this engine's native descriptor pool.
  uint8_t slot;
  // Channel ordinal in this direction across the whole partition.
  uint8_t ordinal;
  // Additional executions of this descriptor across the entire queue.
  uint16_t repeats;
} loom_aie4_endpoint_t;
static_assert(LOOM_AIE4_TASK_QUEUE_DEPTH * LOOM_AIE4_TASK_REPEAT_LIMIT - 1 <=
                  UINT16_MAX,
              "queued repetitions must fit in the endpoint");

typedef struct loom_aie4_transfer_t {
  // Sender then receiver, in DMA direction order.
  loom_aie4_endpoint_t endpoints[2];
  // Binding address generator shared by standalone and FIFO transfers.
  loom_aie4_shim_task_t shim;
  // Byte addend of the shim relocation, including for indirect transfers.
  uint64_t binding_offset;
  // Index of the invocation argument connected to the shim.
  uint32_t binding;
  // Bytes left to move across one or more descriptors.
  uint32_t remaining;
  // Largest transfer encodable by the local engine.
  uint32_t maximum;
  // Consecutive logical records in one memory tile descriptor.
  uint32_t memory_records;
} loom_aie4_transfer_t;

typedef struct loom_aie4_relay_t {
  // Live circuit between the column tile and the external binding.
  loom_aie4_transfer_t transfer;
  // First free/ready lock pair on the memory tile.
  uint8_t free_lock;
  // Sender executions per input window, or two slots per output producer.
  uint8_t credits;
  // Packed input words sent per credit, including complete replays.
  uint32_t read_words;
  // Contiguous words before wrapping. Zero for a single pass.
  uint16_t columns;
  // Contiguous rows before returning to the first word. Zero for one row.
  uint16_t rows;
} loom_aie4_relay_t;

// Each transfer has a private receiver and can share its sender.
typedef struct loom_aie4_fifo_t {
  // Sender and receiver of one record, in DMA direction order.
  loom_aie4_transfer_t transfer;
  // Live column circuit, or NULL for a direct or prepacked stream.
  loom_aie4_relay_t* relay;
  // Local ring at either or both ends of the circuit, in DMA direction order.
  loom_aie4_core_ring_t rings[2];
  // SRAM fields consulted while installing the shim traversal.
  loom_aie4_shim_index_t index;
  // Position of this producer's record in a relayed pair.
  uint8_t part;
  // The local DMA revisits its own descriptor until the group retires.
  bool cyclic;
  // True for binding inputs and links between cores.
  bool ingress;
  // Group member owning the sending endpoint, including this member itself.
  uint8_t source;
} loom_aie4_fifo_t;

typedef struct loom_aie4_fifos_t {
  // Streaming tasks belonging to the current worker group.
  loom_aie4_fifo_t members[LOOM_AIE4_FIFO_LIMIT];
  // Members using column SRAM in place of endpoint 0 or 1, respectively.
  uint64_t column_masks[2];
  // Members introducing a live column circuit.
  uint64_t relays;
  // Interleaved outputs still awaiting their second producer.
  uint64_t unpaired;
  // Next free lock in each memory tile.
  uint8_t next_lock[LOOM_AIE4_COLUMN_LIMIT];
  // Number of distinct senders.
  uint32_t senders;
  // Trailing circuits with local rings at both ends.
  uint32_t links;
  // Shim descriptors requiring binding relocations, including chain tails.
  uint32_t shims;
  // Binding endpoints with resident displacements.
  uint32_t indexed;
  // Any member needs a contiguous run of shim descriptors.
  bool segmented;
  // Length of the initialized prefix.
  uint32_t count;
} loom_aie4_fifos_t;

// Each direction has up to 3 columns of 18 channels. The route builder
// owns link reservations, and an endpoint is busy only after the route fits.
static bool loom_aie4_connect(loom_aie4_controller_t* job, uint64_t occupied[2],
                              uint8_t (*slots)[LOOM_AIE4_SHIM_POOLS],
                              uint8_t count, loom_xdna_array_route_tree_t* tree,
                              loom_aie4_endpoint_t endpoints[2]) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* src = endpoints[0].facts;
  const loom_xdna_tile_facts_t* dst = endpoints[1].facts;
  const iree_host_size_t send_base = loom_xdna_array_dma_channel_index(
      family, endpoints[0].tile, LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM, 0);
  const iree_host_size_t receive_base = loom_xdna_array_dma_channel_index(
      family, endpoints[1].tile, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, 0);
  // A nonempty tree extends the existing sender's route. Its engine and
  // descriptor stay reserved, including a memory engine with a private pool.
  const bool extend = tree->root_index != 0;
  const uint8_t first =
      extend ? (uint8_t)(endpoints[0].ordinal - send_base) : 0;
  const uint8_t end = extend ? first + 1 : src->dma.channel_counts[0];
  for (uint8_t i = first; i < end; ++i) {
    const uint64_t sender = UINT64_C(1) << (send_base + i);
    if (!extend && (sender & occupied[0])) {
      continue;
    }
    for (uint8_t j = 0; j < dst->dma.channel_counts[1]; ++j) {
      const uint64_t receiver = UINT64_C(1) << (receive_base + j);
      if (receiver & occupied[1]) {
        continue;
      }
      // Two shim senders and one receiver share each pool. Route only
      // through engines with room for the entire chain.
      uint8_t* available = NULL;
      const bool input = src->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC;
      if (slots && input && !extend) {
        available = &slots[endpoints[0].tile.column][i / 2];
      } else if (slots && dst->kind == LOOM_XDNA_TILE_KIND_SHIM_NOC) {
        available = &slots[endpoints[1].tile.column][j];
      }
      if (available && *available + count > LOOM_AIE4_SHIM_POOL_SLOTS) {
        continue;
      }
      if (!loom_xdna_array_route_dma(&job->routes, 0, tree, endpoints[0].tile,
                                     i, endpoints[1].tile, j, false)) {
        continue;
      }
      occupied[0] |= sender;
      occupied[1] |= receiver;
      endpoints[0].ordinal = (uint8_t)(send_base + i);
      endpoints[1].ordinal = (uint8_t)(receive_base + j);
      endpoints[0].engine = loom_aie4_dma_engine(
          src->kind, LOOM_XDNA_DMA_DIRECTION_MEMORY_TO_STREAM, i);
      endpoints[1].engine = loom_aie4_dma_engine(
          dst->kind, LOOM_XDNA_DMA_DIRECTION_STREAM_TO_MEMORY, j);
      // Number senders before receivers on shims and cores, where channels
      // share a pool. A memory tile channel can link BDs in its own pool.
      if (!extend) {
        endpoints[0].slot = src->kind == LOOM_XDNA_TILE_KIND_MEMORY ? 0 : i;
      }
      endpoints[1].slot = dst->kind == LOOM_XDNA_TILE_KIND_MEMORY
                              ? 0
                              : dst->dma.channel_counts[0] + j;
      if (available) {
        endpoints[!input].slot = *available;
        *available += count;
      }
      return true;
    }
  }
  return false;
}

static iree_status_t loom_aie4_disable_masters(loom_aie4_controller_t* job,
                                               loom_aie4_switch_t* ports,
                                               uint32_t mask) {
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(job, 12 * iree_math_count_ones_u32(mask), 0));
  ports->connected &= ~mask;
  for (; mask; mask &= mask - 1) {
    const uint32_t dst = iree_math_count_trailing_zeros_u32(mask);
    loom_aie4_write(job, ports->base + ports->masters[dst].offset, 0);
  }
  return iree_ok_status();
}

// Between drained groups the controller is the sole writer of switch
// configuration. Each flowing slave must reach exactly the requested masters:
// even one extra, idle receiver can backpressure the whole multicast.
static iree_status_t loom_aie4_establish_routes(loom_aie4_controller_t* job) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const uint32_t edges = (uint32_t)job->routes.route_count;
  uint64_t traversed = 0;
  for (uint32_t i = 0; i < edges; ++i) {
    const loom_xdna_array_route_plan_t* edge = &job->routes.routes[i];
    const loom_xdna_tile_kind_t kind =
        loom_xdna_array_tile_facts(family, edge->coordinate)->kind;
    const iree_host_size_t tile =
        loom_xdna_array_physical_tile_index(family, edge->coordinate);
    loom_aie4_switch_t* ports = &job->switches[tile];
    traversed |= UINT64_C(1) << tile;
    if (!ports->masters) {
      ports->masters = loom_aie4_switch_masters(kind, &ports->inherited);
      ports->base = loom_xdna_array_tile_address(family, edge->coordinate, 0);
    }
    const loom_xdna_stream_port_range_t* destinations =
        loom_xdna_array_stream_port_range(family, kind,
                                          LOOM_XDNA_STREAM_DIRECTION_MASTER,
                                          edge->destination_port);
    const uint32_t dst = destinations->ordinal + edge->destination_channel;
    const loom_aie4_switch_port_t src = loom_aie4_switch_port(
        loom_xdna_array_stream_port_range(
            family, kind, LOOM_XDNA_STREAM_DIRECTION_SLAVE, edge->source_port),
        edge->source_channel);
    const uint32_t master_bit = 1u << dst;
    const uint32_t source_bit = 1u << src.selector;
    ports->requested |= master_bit;
    ports->flowing |= source_bit;
    if ((ports->connected & master_bit) &&
        ports->selectors[dst] == src.selector) {
      continue;
    }
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, 24, 0));
    loom_aie4_write(job, ports->base + ports->masters[dst].offset,
                    0x80000000u | src.selector);
    ports->connected |= master_bit;
    ports->selectors[dst] = src.selector;
    if (!(ports->enabled & source_bit)) {
      loom_aie4_write(job, ports->base + src.offset, 0x80000000u);
      ports->enabled |= source_bit;
    }
  }
  job->connected_switches |= traversed;
  for (; traversed; traversed &= traversed - 1) {
    loom_aie4_switch_t* ports =
        &job->switches[iree_math_count_trailing_zeros_u64(traversed)];
    // On first use overwrite every inherited data selection. Later, an
    // unused master can stay connected as long as its source is silent.
    uint32_t unwanted = ports->inherited & ~ports->requested;
    for (uint32_t idle = ports->connected & ~ports->requested; idle;
         idle &= idle - 1) {
      const uint32_t dst = iree_math_count_trailing_zeros_u32(idle);
      if (ports->flowing & (1u << ports->selectors[dst])) {
        unwanted |= 1u << dst;
      }
    }
    if (unwanted) {
      IREE_RETURN_IF_ERROR(loom_aie4_disable_masters(job, ports, unwanted));
    }
    ports->inherited = ports->requested = ports->flowing = 0;
  }
  return iree_ok_status();
}

// Leave no connected data masters at return or on entry to standalone cores.
static iree_status_t loom_aie4_close_circuits(loom_aie4_controller_t* job) {
  for (uint64_t mask = job->connected_switches; mask; mask &= mask - 1) {
    loom_aie4_switch_t* ports =
        &job->switches[iree_math_count_trailing_zeros_u64(mask)];
    IREE_RETURN_IF_ERROR(
        loom_aie4_disable_masters(job, ports, ports->connected));
  }
  job->connected_switches = 0;
  return iree_ok_status();
}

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

static void loom_aie4_relay_descriptors(loom_aie4_chain_t* chain,
                                        uint32_t destination, uint32_t address,
                                        const loom_aie4_fifo_t* fifo,
                                        bool sending) {
  const uint32_t words = fifo->transfer.remaining / 4;
  const loom_aie4_relay_t* relay = fifo->relay;
  const uint32_t first_lock = AIE4_MEMORY_LOCK_WINDOW + relay->free_lock;
  if (fifo->ingress) {
    // The writer takes all credits. A read returns one only after its
    // last visit to the panel. The step beyond the last wrap is zero.
    uint8_t* bd = loom_aie4_next_image(chain, destination, 11 * 4);
    iree_unaligned_store_le_u32(bd, address / 4);
    const uint32_t count =
        sending ? relay->read_words : words * fifo->transfer.memory_records;
    loom_aie4_memory_credits(bd, count, first_lock, sending,
                             sending ? 1u : relay->credits);
    if (sending) {
      iree_unaligned_store_le_u32(bd + 12, relay->rows ? relay->columns : 0);
      iree_unaligned_store_le_u32(bd + 36, ((uint32_t)relay->rows << 19) |
                                               ((uint32_t)relay->columns << 5));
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
    loom_aie4_write(job, endpoint->base + endpoint->engine.control, 0);
    job->enabled_channels[side] |= channel;
  }
  const uint32_t words = length / 4;
  switch (tile->kind) {
    case LOOM_XDNA_TILE_KIND_SHIM_NOC: {
      const uint32_t count =
          fifo && fifo->index.segments ? fifo->index.segments : 1;
      for (uint32_t i = 0; i < count; ++i) {
        const uint32_t address = destination + AIE4_COLUMN_BD_BYTES * i;
        const uint32_t offset = chain->offset;
        if (fifo && fifo->index.offset_address) {
          // Each offset applies once to the relocated 57-bit address in
          // this image. Seal resolves its page offset before execution.
          const uint32_t site = job->text_size;
          loom_aie4_word(job, job->last_apply | (offset << 16));
          job->last_apply = site;
          loom_aie4_word(job, 1);
          loom_aie4_word(
              job, fifo->index.offset_address + i * fifo->index.offset_stride);
        }
        uint8_t* bd = loom_aie4_next_image(chain, address, 9 * 4);
        const loom_aie4_shim_task_t* shim = &transfer->shim;
        iree_unaligned_store_le_u32(bd + 8, words * shim->records_per_issue);
        iree_unaligned_store_le_u32(
            bd + 12, (3u << 24) | (shim->wraps[1] << 12) | shim->wraps[2]);
        iree_unaligned_store_le_u32(bd + 16, shim->wraps[0] << 19);
        const uint32_t next =
            i + 1 < count ? (1u << 26) | ((endpoint->slot + i + 1) << 27) : 0;
        iree_unaligned_store_le_u32(bd + 20, shim->steps[0] | next);
        iree_unaligned_store_le_u32(bd + 24, shim->steps[1]);
        iree_unaligned_store_le_u32(bd + 28, shim->iteration);
        iree_unaligned_store_le_u32(bd + 32, shim->steps[2] << 10);
        loom_aie4_program_t* program = job->program;
        program->relocations[program->relocation_count++] =
            (iree_xdna_elf_relocation_record_t){
                .source_ordinal = transfer->binding,
                .byte_offset = offset,
                .kind = IREE_XDNA_ELF_RELOCATION_KIND_SHIM_ADDRESS_57,
                .addend = (int64_t)transfer->binding_offset,
                .maximum_value = tile->dma.address_maximum - shim->span,
                .alignment = 4};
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
      iree_unaligned_store_le_u32(bd + 4, words * transfer->memory_records);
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

// Install the switch routes while all endpoints are idle.
static iree_status_t loom_aie4_open_circuits(loom_aie4_controller_t* job,
                                             uint32_t shim_count) {
  IREE_RETURN_IF_ERROR(loom_aie4_establish_routes(job));
  loom_aie4_program_t* program = job->program;
  return iree_arena_grow_array(
      job->arena, program->relocation_count,
      program->relocation_count + shim_count, sizeof(*program->relocations),
      &job->relocation_capacity, (void**)&program->relocations);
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
    loom_aie4_write(job, queue, endpoint->slot | ((count - 1) << 16));
    remaining -= count;
  } while (remaining);
}

static void loom_aie4_wait_idle(loom_aie4_controller_t* job,
                                const loom_aie4_endpoint_t* endpoint) {
  loom_aie4_masked(job, AIE4_MASK_POLL32,
                   endpoint->base + endpoint->engine.status, 0x01f8003c, 0);
}

// Both endpoints must retire before reusing slots, lanes or payload bytes.
static void loom_aie4_drain(loom_aie4_controller_t* job,
                            const loom_aie4_transfer_t* transfer,
                            bool receiver_only) {
  for (int i = 1; i >= (int)receiver_only; --i) {
    loom_aie4_wait_idle(job, &transfer->endpoints[i]);
  }
}

static iree_status_t loom_aie4_issue_transfers(loom_aie4_controller_t* job,
                                               loom_aie4_transfer_t** transfers,
                                               uint32_t count,
                                               uint32_t task_bytes,
                                               uint32_t image_bytes) {
  IREE_RETURN_IF_ERROR(loom_aie4_open_circuits(job, count));
  // Standalone transfers use one task per endpoint. Only the shim may
  // repeat during a column gather or scatter, in a single direction.
  IREE_RETURN_IF_ERROR(
      loom_aie4_reserve(job, 4 + 56 * count + task_bytes,
                        2 * count * AIE4_UC_DMA_BD_BYTES + image_bytes));
  loom_aie4_chain_t chain = loom_aie4_begin_chain(job, 2 * count, image_bytes);
  for (uint32_t t = 0; t < count; ++t) {
    loom_aie4_transfer_t* transfer = transfers[t];
    const uint32_t length = iree_min(transfer->remaining, transfer->maximum);
    for (uint32_t i = 0; i < 2; ++i) {
      loom_aie4_descriptor(job, &chain, transfer, i, length, NULL);
    }
    transfer->remaining -= length;
    if (transfer->remaining) {
      // A full compute SRAM transfer spills exactly the final word. All
      // steps are positive, so that word ends the binding envelope.
      const bool ingress = !transfer->endpoints[0].tile.row;
      transfer->endpoints[ingress].offset += length;
      transfer->binding_offset += transfer->shim.span - 4;
      transfer->shim =
          (loom_aie4_shim_task_t){.span = 4, .records_per_issue = 1};
    }
  }
  // Install all idle endpoints before arming each receiver and its sender.
  loom_aie4_issue_chain(job, &chain);
  for (uint32_t t = 0; t < count; ++t) {
    for (int i = 1; i >= 0; --i) {
      loom_aie4_queue_tasks(job, &transfers[t]->endpoints[i]);
    }
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_drain(job, transfers[i], false);
  }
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

static loom_aie4_endpoint_t loom_aie4_endpoint(
    const loom_xdna_array_family_t* family, loom_xdna_tile_coordinate_t tile,
    uint32_t offset) {
  return (loom_aie4_endpoint_t){
      .tile = tile,
      .facts = loom_xdna_array_tile_facts(family, tile),
      .base = loom_xdna_array_tile_address(family, tile, 0),
      .offset = offset};
}

static iree_status_t loom_aie4_bind_transfer(
    loom_aie4_controller_t* job, bool ingress, uint32_t binding,
    uint64_t external, loom_xdna_tile_coordinate_t coordinate, uint32_t local,
    loom_aie4_transfer_t* transfer) {
  const loom_xdna_array_family_t* family = job->routes.family;
  loom_aie4_program_t* program = job->program;
  // An omitted ABI layout infers the minimal dense binding table. Holes
  // have kind NONE and consume no address during invocation.
  if (binding >= program->binding_count) {
    IREE_RETURN_IF_ERROR(iree_arena_grow_array(
        job->arena, program->binding_count, binding + 1,
        sizeof(*program->bindings), &job->binding_capacity,
        (void**)&program->bindings));
    memset(&program->bindings[program->binding_count], 0,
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
      iree_max(argument->minimum_byte_length, external + transfer->shim.span);
  argument->minimum_alignment = 4;
  argument->maximum_byte_offset = UINT64_MAX;
  const loom_xdna_tile_coordinate_t shim = {coordinate.column, 0};
  transfer->endpoints[!ingress] = loom_aie4_endpoint(family, shim, 0);
  transfer->endpoints[ingress] = loom_aie4_endpoint(family, coordinate, local);
  transfer->binding = binding;
  transfer->binding_offset = external;
  return iree_ok_status();
}

static iree_status_t loom_aie4_prepare_transfer(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    const loom_op_t* op, loom_aie4_transfer_t* transfer, bool* out_valid) {
  const loom_xdna_array_family_t* family = job->routes.family;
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
  const uint32_t length = (uint32_t)FIELD(length);
#undef FIELD
  if (binding >= job->binding_limit || column >= family->column_count || !row ||
      row >= family->row_count || ((external | local | length) & 3)) {
    return loom_aie4_reject(request, op,
                            IREE_SV("an admitted SRAM coordinate, declared "
                                    "binding and word-aligned DMA span"));
  }
  const loom_xdna_tile_coordinate_t coordinate = {(uint16_t)column,
                                                  (uint16_t)row};
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, coordinate);
  if ((uint64_t)local + length > tile->memory.local_capacity) {
    return loom_aie4_reject(request, op, IREE_SV("an in-bounds SRAM transfer"));
  }
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(
           family, (loom_xdna_tile_coordinate_t){coordinate.column, 0})
           ->dma;
  const iree_string_view_t reason =
      loom_aie4_plan_shim(request->module, op, shim, external, length, 1, 0, 0,
                          &transfer->shim, NULL);
  if (!iree_string_view_is_empty(reason)) {
    return loom_aie4_reject(request, op, reason);
  }
  transfer->remaining = length;
  transfer->memory_records = 1;
  if (!length) {
    *out_valid = true;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_aie4_bind_transfer(job, ingress, binding, external,
                                               coordinate, local, transfer));
  // A full compute tile exceeds one encoded length by a single word.
  transfer->maximum = tile->dma.maximum_encoded_transfer_length * 4;
  *out_valid = true;
  return iree_ok_status();
}

// External transfers outside worker execution can use several issue windows.
// Skip transfers waiting for engines so other columns can still progress.
static iree_status_t loom_aie4_transfer_window(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    const loom_op_t* first, loom_aie4_transfer_t* window, uint32_t pending,
    bool* out_valid) {
  while (pending) {
    uint64_t occupied[2] = {0};
    loom_xdna_array_route_builder_reset(&job->routes);
    loom_aie4_transfer_t* active[LOOM_AIE4_TRANSFER_LIMIT];
    uint32_t active_count = 0;
    uint32_t task_bytes = 0;
    uint32_t image_bytes = 0;
    for (uint32_t candidates = pending; candidates;
         candidates &= candidates - 1) {
      const uint32_t i = iree_math_count_trailing_zeros_u32(candidates);
      loom_aie4_transfer_t* transfer = &window[i];
      loom_xdna_array_route_tree_t tree = {0};
      if (!loom_aie4_connect(job, occupied, NULL, 1, &tree,
                             transfer->endpoints)) {
        continue;
      }
      active[active_count++] = transfer;
      for (uint32_t side = 0; side < 2; ++side) {
        task_bytes += loom_aie4_task_bytes(&transfer->endpoints[side]);
        image_bytes += loom_aie4_slot_stride(&transfer->endpoints[side]);
      }
      if (transfer->remaining <= transfer->maximum) {
        pending &= ~(UINT32_C(1) << i);
      }
    }
    if (!active_count) {
      return loom_aie4_reject(
          request, first, IREE_SV("a legal circuit between the shim and SRAM"));
    }
    IREE_RETURN_IF_ERROR(loom_aie4_issue_transfers(job, active, active_count,
                                                   task_bytes, image_bytes));
  }
  *out_valid = true;
  return iree_ok_status();
}

static iree_status_t loom_aie4_run_transfers(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    const loom_op_t** command, bool* out_valid) {
  const loom_op_t* first = *command;
  const loom_op_t* op = first;
  uint32_t count = 1;
  if (loom_low_op_descriptor(op) == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_GROUP) {
    count =
        (uint32_t)loom_aie4_array_array_dma_group_count(loom_low_op_attrs(op))
            .i64;
    if (!count) {
      return loom_aie4_reject(request, op, IREE_SV("a nonempty DMA group"));
    }
    op = op->next_op;
  }
  loom_aie4_transfer_t window[LOOM_AIE4_TRANSFER_LIMIT];
  while (count) {
    const uint32_t width = iree_min(count, LOOM_AIE4_TRANSFER_LIMIT);
    uint32_t pending = 0;
    for (uint32_t i = 0; i < width; ++i) {
      if (!op || !loom_low_op_isa(op) ||
          (loom_low_op_descriptor(op) !=
               AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD &&
           loom_low_op_descriptor(op) !=
               AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_STORE)) {
        return loom_aie4_reject(
            request, first,
            IREE_SV("one dma.load or dma.store per group member"));
      }
      bool valid = false;
      IREE_RETURN_IF_ERROR(
          loom_aie4_prepare_transfer(request, job, op, &window[i], &valid));
      if (!valid) {
        return iree_ok_status();
      }
      if (window[i].remaining) {
        pending |= UINT32_C(1) << i;
      }
      *command = op;
      op = op->next_op;
    }
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_transfer_window(request, job, first, window,
                                                   pending, &valid));
    if (!valid) {
      return iree_ok_status();
    }
    count -= width;
  }
  *out_valid = true;
  return iree_ok_status();
}

static bool loom_aie4_is_fifo(const loom_op_t* op) {
  if (!op || !loom_low_op_isa(op)) {
    return false;
  }
  switch (loom_low_op_descriptor(op)) {
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_RECEIVE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_INDEXED:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_SEGMENTS:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE:
    case AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_SEND:
      return true;
    default:
      return false;
  }
}

// Share one packed panel across whole reads. Each memory BD execution
// can replay the panel in its address dimensions, so the semaphore counts
// completed executions independently of the number of logical visits.
static bool loom_aie4_replay_credits(const loom_xdna_tile_facts_t* memory,
                                     uint32_t words, uint64_t visits,
                                     loom_aie4_relay_t* relay) {
  const uint32_t limit = (uint32_t)memory->lock_value_maximum;
  const uint32_t maximum = memory->dma.maximum_encoded_transfer_length / words;
  uint64_t credits = (visits - 1) / maximum + 1;
  while (credits <= limit && visits % credits) {
    ++credits;
  }
  if (credits > limit) {
    return false;
  }

  // With a zero outer step the word stream wraps to the packed origin.
  // A wide panel can be described as contiguous rows. The search is
  // bounded by the square root of SRAM capacity in words, never visits.
  const uint32_t wrap = (1u << memory->dma.wrap_bits) - 1;
  if (credits < visits && words <= wrap) {
    relay->columns = (uint16_t)words;
  } else if (credits < visits) {
    uint32_t rows = (words + wrap - 1) / wrap;
    while (rows * rows <= words && words % rows) {
      ++rows;
    }
    if (rows * rows <= words) {
      relay->columns = (uint16_t)(words / rows);
      relay->rows = (uint16_t)rows;
    } else if (visits <= limit) {
      // An indivisible panel needs one linear read per credit.
      credits = visits;
    } else {
      return false;
    }
  }
  relay->credits = (uint8_t)credits;
  relay->read_words = words * (uint32_t)(visits / credits);
  return true;
}

// A column allocation serves either one transfer before/after the group
// or a live pair of circuits sharing credits on the same memory tile.
static iree_status_t loom_aie4_bind_column(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    const loom_op_t* op, loom_aie4_fifos_t* fifos, uint64_t records,
    uint64_t packed_records, uint64_t replays, bool* out_valid) {
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* memory =
      loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_MEMORY);
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_kind_facts(family, LOOM_XDNA_TILE_KIND_SHIM_NOC)
           ->dma;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  const uint32_t offset =
      (uint32_t)loom_aie4_array_array_fifo_replay_via_offset(attributes).i64;
  const bool packed =
      !replays && loom_low_op_descriptor(op) !=
                      AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE;
  loom_aie4_fifo_t* fifo = &fifos->members[fifos->count - 1];
  const bool ingress = fifo->ingress;
  const loom_xdna_tile_coordinate_t coordinate =
      fifo->transfer.endpoints[ingress].tile;
  const uint32_t length = fifo->transfer.remaining;
  if ((offset & 3u) || packed_records > UINT32_MAX ||
      offset + packed_records * length > memory->memory.local_capacity ||
      (packed && (packed_records / fifo->transfer.shim.records_per_issue >
                      loom_xdna_dma_queued_repetitions(shim) ||
                  records / packed_records >
                      loom_xdna_dma_queued_repetitions(&memory->dma)))) {
    return loom_aie4_reject(
        request, op,
        IREE_SV("a word-aligned packed stream and finite task "
                "within the column memory tile"));
  }
  const uint32_t bytes = (uint32_t)packed_records * length;
  for (uint64_t mask =
           fifos->column_masks[0] | fifos->column_masks[1] | fifos->relays;
       mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* prior =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    const loom_aie4_endpoint_t* scratch =
        &prior->transfer.endpoints[!prior->ingress];
    const uint32_t end = scratch->offset + prior->transfer.memory_records *
                                               prior->transfer.remaining;
    if (scratch->tile.column == coordinate.column &&
        scratch->offset < offset + bytes && offset < end) {
      return loom_aie4_reject(request, op,
                              IREE_SV("disjoint packed streams in a column"));
    }
  }
  const loom_xdna_tile_coordinate_t column = {coordinate.column,
                                              memory->first_row};
  loom_aie4_endpoint_t endpoint = loom_aie4_endpoint(family, column, offset);
  const uint64_t bit = UINT64_C(1) << (fifos->count - 1);
  if (packed) {
    endpoint.repeats = (uint16_t)(records / packed_records - 1);
    fifos->column_masks[!ingress] |= bit;
  } else {
    // Two locks per producer or advancing input. Four writers and
    // eight inputs per column fit within the 32 local locks.
    loom_aie4_relay_t* relay;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(job->arena, sizeof(*relay), (void**)&relay));
    *relay = (loom_aie4_relay_t){.transfer = fifo->transfer,
                                 .free_lock = fifos->next_lock[column.column],
                                 .credits = 2};
    fifos->next_lock[column.column] += ingress ? 2 : 4;
    relay->transfer.endpoints[ingress] = endpoint;
    if (ingress) {
      if (!loom_aie4_replay_credits(memory, bytes / 4, replays, relay)) {
        return loom_aie4_reject(
            request, op,
            IREE_SV("complete panel replays within the memory "
                    "tile DMA dimensions, length and credits"));
      }
    } else {
      relay->transfer.remaining = 2 * length;
      fifo->part =
          (uint8_t)loom_aie4_array_array_fifo_interleave_via_part(attributes)
              .i64;
      fifos->unpaired |= bit;
    }
    if (!fifo->cyclic) {
      const uint64_t count =
          ingress ? records / packed_records / replays : records;
      endpoint.repeats = (uint16_t)(count * (ingress ? relay->credits : 1) - 1);
      relay->transfer.endpoints[ingress].repeats = (uint16_t)(count - 1);
    }
    fifo->relay = relay;
    fifos->relays |= bit;
  }
  fifo->transfer.endpoints[!ingress] = endpoint;
  fifo->transfer.memory_records = (uint32_t)packed_records;
  *out_valid = true;
  return iree_ok_status();
}

// The core's placement determines both the ring and its shim column.
// A group must admit all its streams at once. Splitting one into a later
// window could leave a running core waiting for that window forever.
static iree_status_t loom_aie4_prepare_fifo(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    const loom_op_t* op, loom_aie4_core_usage_t* usage,
    loom_aie4_fifos_t* fifos, bool* out_valid) {
  const loom_xdna_tile_coordinate_t coordinate = usage->tile;
  const loom_xdna_array_family_t* family = job->routes.family;
  const loom_xdna_tile_facts_t* tile =
      loom_xdna_array_tile_facts(family, coordinate);
  const loom_xdna_dma_facts_t* shim =
      &loom_xdna_array_tile_facts(
           family, (loom_xdna_tile_coordinate_t){coordinate.column, 0})
           ->dma;
  const uint16_t descriptor = loom_low_op_descriptor(op);
  const bool receive =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_RECEIVE;
  const bool send = descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_SEND;
  const bool interleave =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_INTERLEAVE;
  const bool segmented =
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_SEGMENTS;
  const bool ingress =
      receive || descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_SEGMENTS ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY;
  const loom_named_attr_slice_t attributes = loom_low_op_attrs(op);
  uint32_t peer = fifos->count;
  if (receive) {
    peer = (uint32_t)loom_aie4_array_array_fifo_receive_source(attributes).i64;
    if (peer >= fifos->count || fifos->members[peer].source != peer ||
        !fifos->members[peer].ingress ||
        (fifos->members[peer].transfer.endpoints[1].tile.column ==
             coordinate.column &&
         fifos->members[peer].transfer.endpoints[1].tile.row ==
             coordinate.row)) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("an earlier fifo.load or fifo.replay on a different "
                  "core in the same program group"));
    }
  } else if (send) {
    peer = (uint32_t)loom_aie4_array_array_fifo_send_sink(attributes).i64;
    if (peer >= fifos->count || !(fifos->unpaired & (UINT64_C(1) << peer)) ||
        fifos->members[peer].transfer.endpoints[0].tile.column !=
            coordinate.column) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("an unmatched fifo.interleave in the same column and group"));
    }
    fifos->unpaired &= ~(UINT64_C(1) << peer);
  }
#define FIELD(name) \
  ((uint64_t)loom_aie4_array_array_fifo_load_##name(attributes).i64)
#define SLOT(name)                                                           \
  ((receive || send)                                                         \
       ? (uint32_t)loom_aie4_array_array_fifo_receive_##name(attributes).i64 \
       : (uint32_t)FIELD(name))
  const uint32_t local = SLOT(tile_offset);
  const uint32_t capacity = SLOT(capacity);
  const uint32_t tile_stride = SLOT(tile_stride);
  const uint32_t free_lock = SLOT(free_lock);
#undef SLOT
  const uint32_t length = receive || send
                              ? fifos->members[peer].transfer.remaining
                              : (uint32_t)FIELD(length);
  loom_aie4_core_ring_t ring;
  const iree_string_view_t error =
      loom_aie4_plan_core_ring(tile, usage, ingress, local, length, capacity,
                               tile_stride, free_lock, &ring);
  if (!iree_string_view_is_empty(error)) {
    return loom_aie4_reject(request, op, error);
  }
  loom_aie4_fifo_t* fifo = &fifos->members[fifos->count];
  *fifo =
      (loom_aie4_fifo_t){.transfer = {.remaining = length},
                         .ingress = ingress,
                         .source = (uint8_t)(receive ? peer : fifos->count)};
  fifo->rings[ingress] = ring;
  if (receive || send) {
    const loom_aie4_fifo_t* first = &fifos->members[peer];
    fifo->cyclic = first->cyclic;
    fifo->transfer.endpoints[ingress] =
        loom_aie4_endpoint(family, coordinate, local);
    fifo->transfer.endpoints[ingress].repeats =
        first->transfer.endpoints[ingress].repeats;
    if (send) {
      fifo->relay = first->relay;
      fifo->part = !first->part;
      fifo->transfer.endpoints[1] = first->transfer.endpoints[1];
      ++fifos->senders;
    }
    ++fifos->count;
    *out_valid = true;
    return iree_ok_status();
  }
  const uint32_t binding = (uint32_t)FIELD(binding);
  const uint64_t external = FIELD(binding_offset);
  const uint64_t records = FIELD(records);
  const uint32_t period = (uint32_t)FIELD(period);
  const uint32_t binding_stride = (uint32_t)FIELD(binding_stride);
#undef FIELD
  if (!records || !period || records % period ||
      binding >= job->binding_limit || ((external | binding_stride) & 3u)) {
    return loom_aie4_reject(request, op,
                            IREE_SV("complete word-aligned FIFO periods "
                                    "in the binding"));
  }
  const uint32_t binding_length = interleave ? 2 * length : length;
  const bool replay = descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_REPLAY;
  uint64_t replays = 0;
  if (!segmented) {
    const iree_string_view_t reason =
        loom_aie4_plan_shim(request->module, op, shim, external, binding_length,
                            period, binding_stride, records,
                            &fifo->transfer.shim, replay ? &replays : NULL);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
  }
  if (segmented ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LOAD_INDEXED ||
      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_STORE_INDEXED) {
    const iree_string_view_t reason = loom_aie4_plan_index(
        family, op, shim, external, length, period, binding_stride, records,
        segmented, &fifo->transfer.shim, &fifo->index);
    if (!iree_string_view_is_empty(reason)) {
      return loom_aie4_reject(request, op, reason);
    }
    if (segmented) {
      fifos->shims += fifo->index.segments - 1u;
      fifos->segmented = true;
    }
    ++fifos->indexed;
  }
  IREE_RETURN_IF_ERROR(loom_aie4_bind_transfer(
      job, ingress, binding, external, coordinate, local, &fifo->transfer));
  fifo->cyclic = fifo->index.words_address ||
                 records > loom_xdna_dma_queued_repetitions(&tile->dma);
  fifo->transfer.endpoints[ingress].repeats =
      fifo->cyclic ? 0 : (uint16_t)(records - 1);
  const uint32_t per_issue = fifo->transfer.shim.records_per_issue;
  const bool packed = (replay && !replays) ||
                      descriptor == AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_DRAIN;
  if (!packed) {
    const uint64_t executions =
        segmented ? 1 : records / (replays ? replays : 1) / per_issue;
    if (executions > loom_xdna_dma_queued_repetitions(shim)) {
      return loom_aie4_reject(
          request, op,
          IREE_SV("a finite binding traversal within the shim DMA queue"));
    }
    fifo->transfer.endpoints[!ingress].repeats = (uint16_t)(executions - 1);
    ++fifos->shims;
  }
  ++fifos->senders;
  ++fifos->count;
  if (packed || interleave || replays) {
    const uint64_t packed_records = interleave ? 4u
                                    : ingress  ? (binding_stride ? period : 1u)
                                               : records;
    return loom_aie4_bind_column(request, job, op, fifos, records,
                                 packed_records, replays, out_valid);
  }
  *out_valid = true;
  return iree_ok_status();
}

// The shim gathers one input period before the group or scatters all output
// records after it. In either direction the memory tile walks the same packed
// bytes once. No shim engine or route stays reserved across these phases.
static iree_status_t loom_aie4_column_transfers(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    const loom_op_t* first, const loom_aie4_fifos_t* fifos, uint32_t side,
    bool* out_valid) {
  const loom_xdna_array_family_t* family = job->routes.family;
  // Consider every stream in this direction together so one column need
  // not wait for a free shim in another. Core admission bounds the window
  // to 24 inputs or 12 outputs, even when all 36 rings are active.
  loom_aie4_transfer_t window[LOOM_AIE4_CORE_LIMIT * LOOM_AIE4_CORE_RECEIVERS];
  uint32_t count = 0;
  for (uint64_t mask = fifos->column_masks[side]; mask; mask &= mask - 1) {
    const uint32_t f = iree_math_count_trailing_zeros_u64(mask);
    loom_aie4_transfer_t* transfer = &window[count++];
    *transfer = fifos->members[f].transfer;
    transfer->maximum = transfer->remaining;
    const loom_xdna_tile_coordinate_t shim = {
        transfer->endpoints[side].tile.column, 0};
    transfer->endpoints[!side] = transfer->endpoints[side];
    transfer->endpoints[!side].repeats = 0;
    transfer->endpoints[side] = loom_aie4_endpoint(family, shim, 0);
    transfer->endpoints[side].repeats =
        (uint16_t)(transfer->memory_records / transfer->shim.records_per_issue -
                   1);
  }
  return loom_aie4_transfer_window(request, job, first, window,
                                   (1u << count) - 1, out_valid);
}

// Each ready count starts empty. A new input can begin arriving while
// the core circuits are being set up. Outputs wait for the first producer.
static iree_status_t loom_aie4_start_relay(loom_aie4_controller_t* job,
                                           const loom_aie4_fifo_t* fifo) {
  const loom_aie4_transfer_t* transfer = &fifo->relay->transfer;
  const uint32_t tasks = loom_aie4_task_bytes(&transfer->endpoints[0]) +
                         loom_aie4_task_bytes(&transfer->endpoints[1]);
  const uint32_t locks = fifo->ingress ? 2 : 4;
  const uint32_t descriptors = fifo->ingress ? 2 : 3;
  IREE_RETURN_IF_ERROR(loom_aie4_reserve(
      job, 12 * locks + 24 + 4 * descriptors + tasks, 64 * descriptors));
  const uint32_t lock = transfer->endpoints[fifo->ingress].base +
                        AIE4_MEMORY_LOCK_BASE +
                        AIE4_LOCK_STRIDE * fifo->relay->free_lock;
  for (uint32_t i = 0; i < locks; ++i) {
    loom_aie4_write(job, lock + i * AIE4_LOCK_STRIDE,
                    i & 1 ? 0 : fifo->relay->credits);
  }
  loom_aie4_chain_t chain = loom_aie4_begin_chain(
      job, descriptors, descriptors * AIE4_COLUMN_BD_BYTES);
  for (int i = 1; i >= 0; --i) {
    loom_aie4_descriptor(job, &chain, transfer, i, transfer->remaining, fifo);
  }
  loom_aie4_issue_chain(job, &chain);
  for (int i = 1; i >= 0; --i) {
    loom_aie4_queue_tasks(job, &transfer->endpoints[i]);
  }
  return iree_ok_status();
}

// The offset instructions patch the input to the controller DMA. Lengths
// instead update the installed shim registers, before queuing the head.
static void loom_aie4_apply_lengths(loom_aie4_controller_t* job,
                                    const loom_aie4_fifo_t* fifo) {
  if (!fifo->index.words_address) {
    return;
  }
  const uint32_t head =
      loom_aie4_slot_address(&fifo->transfer.endpoints[!fifo->ingress]);
  for (uint32_t i = 0; i < fifo->index.segments; ++i) {
    // Copy one SRAM word through the controller's register 0.
    loom_aie4_word(job, AIE4_READ32);
    loom_aie4_word(job,
                   fifo->index.words_address + i * fifo->index.words_stride);
    loom_aie4_word(job, AIE4_WRITE32_D);
    loom_aie4_word(job, head + i * AIE4_COLUMN_BD_BYTES + 8);
    loom_aie4_word(job, 0);
  }
}

static iree_status_t loom_aie4_start_fifos(loom_aie4_controller_t* job,
                                           const loom_aie4_fifos_t* fifos,
                                           uint32_t workers) {
  IREE_RETURN_IF_ERROR(loom_aie4_open_circuits(job, fifos->shims));
  uint32_t finish_bytes = 0;
  for (uint64_t mask = fifos->relays; mask; mask &= mask - 1) {
    const loom_aie4_fifo_t* fifo =
        &fifos->members[iree_math_count_trailing_zeros_u64(mask)];
    IREE_RETURN_IF_ERROR(loom_aie4_start_relay(job, fifo));
    // Join both extra endpoints and stop any cyclic memory engines.
    finish_bytes += 32 + (fifo->cyclic ? (fifo->ingress ? 2 : 3) * 24 : 0);
  }
  // Every core ring has two locks and a descriptor. A multicast receiver
  // shares its sender. All single-descriptor streams fit on one page. For
  // segmented streams, batch one complete list and its patches at a time.
  const uint32_t endpoints = fifos->count + fifos->senders;
  uint32_t task_bytes[2] = {0};
  for (uint32_t first = 0; first < fifos->count;) {
    const loom_aie4_fifo_t* member = &fifos->members[first];
    // Segmented binding lists cannot cross pages. Links use only local
    // descriptors and can always share the final installation.
    const bool separate =
        fifos->segmented && first < fifos->count - fifos->links;
    const uint32_t streams = separate ? 1 : fifos->count - first;
    const uint32_t core_slots = streams + (separate ? 0 : fifos->links);
    uint32_t column_slots = first ? 0 : fifos->senders - fifos->links;
    if (separate) {
      column_slots =
          member->source != first ? 0 : iree_max(1u, member->index.segments);
    }
    const uint32_t patches =
        fifos->segmented ? 32 * column_slots : 12 * fifos->indexed;
    const uint32_t count = core_slots + column_slots;
    const uint32_t images = core_slots * AIE4_COMPUTE_BD_BYTES +
                            column_slots * AIE4_COLUMN_BD_BYTES;
    IREE_RETURN_IF_ERROR(
        loom_aie4_reserve(job, 4 + 24 * core_slots + 12 * count + patches,
                          count * AIE4_UC_DMA_BD_BYTES + images));
    loom_aie4_chain_t chain = loom_aie4_begin_chain(job, count, images);
    for (uint32_t f = first; f < first + streams; ++f) {
      const loom_aie4_fifo_t* fifo = &fifos->members[f];
      const loom_aie4_transfer_t* transfer = &fifo->transfer;
      for (int i = fifo->source != f; i < 2; ++i) {
        const loom_aie4_core_ring_t* ring = &fifo->rings[i];
        if (ring->capacity) {
          const uint32_t lock = transfer->endpoints[i].base +
                                AIE4_COMPUTE_LOCK_BASE +
                                AIE4_LOCK_STRIDE * ring->free_lock;
          loom_aie4_write(job, lock, ring->capacity);
          loom_aie4_write(job, lock + AIE4_LOCK_STRIDE, 0);
          finish_bytes += fifo->cyclic ? 24 : 0;
        }
        loom_aie4_descriptor(job, &chain, transfer, i, transfer->remaining,
                             fifo);
        task_bytes[i] += loom_aie4_task_bytes(&transfer->endpoints[i]);
      }
    }
    loom_aie4_issue_chain(job, &chain);
    if (separate) {
      loom_aie4_apply_lengths(job, member);
    }
    first += streams;
  }
  // Keep startup, DONE polls, drains and teardown together. Large groups
  // can prepost each direction on its own page while cores are disabled.
  const uint32_t run_bytes = 64 * workers + 16 * endpoints + finish_bytes;
  const uint32_t total_bytes = run_bytes + task_bytes[0] + task_bytes[1];
  const uint32_t limit =
      AIE4_PAGE_BYTES - AIE4_PREFIX_BYTES - AIE4_TRAILER_BYTES;
  static_assert(12 * LOOM_AIE4_TASK_QUEUE_DEPTH * LOOM_AIE4_FIFO_LIMIT <=
                    AIE4_PAGE_BYTES - AIE4_PREFIX_BYTES - AIE4_TRAILER_BYTES,
                "one direction of a full set of FIFOs must fit on a page");
  if (total_bytes <= limit) {
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, total_bytes, 0));
  }
  for (int i = 1; i >= 0; --i) {
    if (total_bytes > limit) {
      IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, task_bytes[i], 0));
    }
    for (uint32_t f = 0; f < fifos->count; ++f) {
      const loom_aie4_fifo_t* fifo = &fifos->members[f];
      if (i == 1 || fifo->source == f) {
        loom_aie4_queue_tasks(job, &fifo->transfer.endpoints[i]);
      }
    }
  }
  return loom_aie4_reserve(job, run_bytes, 0);
}

static void loom_aie4_stop_cyclic(loom_aie4_controller_t* job,
                                  const loom_aie4_endpoint_t* endpoint) {
  loom_aie4_write(job, endpoint->base + endpoint->engine.control, 2);
  loom_aie4_write(job, endpoint->base + endpoint->engine.control, 0);
  loom_aie4_wait_idle(job, endpoint);
}

// All workers are DONE. An input's final ready credit has been consumed
// and an output can have no further publications. Join the finite peer
// before resetting the local DMA. It may have started another iteration,
// but no word or ready credit remains to complete it. A shared sender is
// joined by its first receiver.
static void loom_aie4_finish_fifo(loom_aie4_controller_t* job,
                                  const loom_aie4_fifo_t* fifo,
                                  uint32_t index) {
  if (!fifo->cyclic) {
    loom_aie4_drain(job, &fifo->transfer, fifo->source != index);
    return;
  }
  if (fifo->relay || fifo->rings[!fifo->ingress].capacity) {
    // Relay completion or the consuming core's DONE covers the last record.
    loom_aie4_stop_cyclic(job, &fifo->transfer.endpoints[!fifo->ingress]);
  } else if (fifo->source == index) {
    loom_aie4_wait_idle(job, &fifo->transfer.endpoints[!fifo->ingress]);
  }
  loom_aie4_stop_cyclic(job, &fifo->transfer.endpoints[fifo->ingress]);
}

static void loom_aie4_reset_core(loom_aie4_controller_t* job, uint32_t base) {
  loom_aie4_masked(job, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_ENABLE | AIE4_CORE_RESET, AIE4_CORE_RESET);
  loom_aie4_masked(job, AIE4_MASK_WRITE32, base + AIE4_CORE_CONTROL,
                   AIE4_CORE_RESET, 0);
}

typedef struct loom_aie4_placement_t {
  // Configuration aperture used to enable, join and reset this core.
  uint32_t base;
  // Configuration address of the first byte of core data memory.
  uint32_t data_base;
  // First instruction byte to install, or zero for resident instructions.
  uint32_t program_base;
  // Worker whose instructions or data still need installation.
  const loom_aie4_worker_image_t* install;
  // Engines and locks reserved by this worker and its connected peers.
  loom_aie4_core_usage_t usage;
} loom_aie4_placement_t;

// Install one copy of each chunk on every destination. Full pages split on
// a fetch boundary. A final data word and its page padding can be partial.
static iree_status_t loom_aie4_install_bytes(loom_aie4_controller_t* job,
                                             uint32_t count,
                                             const uint32_t* addresses,
                                             uint32_t base,
                                             iree_const_byte_span_t contents) {
  const uint32_t prefix = count * AIE4_UC_DMA_BD_BYTES;
  const uint32_t total = (uint32_t)contents.data_length;
  for (uint32_t offset = 0; offset < total;) {
    IREE_RETURN_IF_ERROR(
        loom_aie4_reserve(job, 4, prefix + LOOM_AIE4_FETCH_BYTES));
    const uint32_t start =
        (uint32_t)iree_host_align(job->text_size + 4 + AIE4_TRAILER_BYTES, 16);
    const uint32_t available =
        (AIE4_PAGE_BYTES - start - job->data_size - prefix) &
        ~(LOOM_AIE4_FETCH_BYTES - 1u);
    const uint32_t length = iree_min(available, total - offset);
    const uint32_t padded = (uint32_t)iree_host_align(length, 16);
    loom_aie4_chain_t chain = loom_aie4_begin_chain(job, count, padded);
    for (uint32_t i = 0; i < count; ++i) {
      loom_aie4_destination(&chain, addresses[i] + base + offset,
                            (uint32_t)iree_host_align(length, 4));
    }
    memcpy(chain.image, contents.data + offset, length);
    memset(chain.image + length, 0, padded - length);
    loom_aie4_issue_chain(job, &chain);
    offset += length;
  }
  return iree_ok_status();
}

// Instruction memory survives a joined group. Pipeline phases can reuse
// data SRAM between runs of the very same worker.
static iree_status_t loom_aie4_install_workers(
    loom_aie4_controller_t* job, uint32_t count,
    loom_aie4_placement_t* placements) {
  for (uint32_t i = 0; i < count; ++i) {
    const loom_aie4_worker_image_t* image = placements[i].install;
    if (!image) {
      continue;
    }
    uint32_t programs[LOOM_AIE4_CORE_LIMIT];
    uint32_t program_count = 0;
    uint32_t tiles[LOOM_AIE4_CORE_LIMIT];
    uint32_t tile_count = 0;
    for (uint32_t j = i; j < count; ++j) {
      if (placements[j].install == image) {
        if (placements[j].program_base) {
          programs[program_count++] = placements[j].program_base;
        }
        tiles[tile_count++] = placements[j].data_base;
        placements[j].install = NULL;
      }
    }
    if (program_count) {
      IREE_RETURN_IF_ERROR(loom_aie4_install_bytes(job, program_count, programs,
                                                   0, image->contents));
    }
    for (uint32_t j = 0; j < image->data_count; ++j) {
      IREE_RETURN_IF_ERROR(loom_aie4_install_bytes(job, tile_count, tiles,
                                                   image->data[j].offset,
                                                   image->data[j].contents));
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_aie4_prepare_worker(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    loom_aie4_workers_t* workers, const loom_op_t** command, uint64_t* occupied,
    loom_aie4_fifos_t* fifos, loom_aie4_placement_t* placement,
    bool* out_prepared) {
  const loom_op_t* op = *command;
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
  const loom_aie4_worker_image_t* image;
  IREE_RETURN_IF_ERROR(loom_aie4_worker_image(
      request, workers, op, loom_attr_as_symbol(entry), &tile->memory, &image));
  if (!image) {
    return iree_ok_status();
  }
  const uint64_t resident =
      loom_aie4_array_array_program_run_storage_bytes(attributes).i64;
  if (resident > image->resident_capacity) {
    const uint32_t capacity = tile->memory.local_capacity;
    const loom_diagnostic_param_t params[] = {
        loom_param_u32(column), loom_param_u32(row),
        loom_param_u64(resident + capacity - image->resident_capacity),
        loom_param_u64(capacity)};
    const loom_diagnostic_emission_t error = {
        .op = op,
        .error = LOOM_ERR_XDNA_049,
        .params = params,
        .param_count = IREE_ARRAYSIZE(params)};
    return iree_diagnostic_emit(request->diagnostic_emitter, &error);
  }
  const uint32_t base = loom_xdna_array_tile_address(family, coord, 0);
  const loom_aie4_worker_image_t** installed =
      &job->installed[column][row - tile->first_row];
  // Joined groups already reset their cores. A reset restarts execution
  // without clearing program memory. Only installations modify that memory.
  if (!*installed) {
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, 32, 0));
    loom_aie4_reset_core(job, base);
  }
  const bool load_program = *installed != image;
  *placement = (loom_aie4_placement_t){
      .base = base,
      .data_base = base + tile->memory.data_configuration_offset,
      .program_base =
          load_program ? base + tile->memory.program_configuration_offset : 0,
      .install = load_program || image->data_count ? image : NULL,
      .usage = {.tile = coord, .resident_capacity = image->resident_capacity}};
  *installed = image;
  while (loom_aie4_is_fifo((*command)->next_op)) {
    *command = (*command)->next_op;
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_fifo(
        request, job, *command, &placement->usage, fifos, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  *occupied |= bit;
  *out_prepared = true;
  return iree_ok_status();
}

// Links follow the group's workers so both SRAM budgets and all previously
// assigned locks and engines are known before admitting the transfer.
static iree_string_view_t loom_aie4_prepare_link(
    const loom_xdna_array_family_t* family, const loom_op_t* op, uint32_t count,
    loom_aie4_placement_t* placements, loom_aie4_fifos_t* fifos) {
  const loom_named_attr_slice_t attrs = loom_low_op_attrs(op);
#define LINK(field) \
  ((uint32_t)loom_aie4_array_array_fifo_link_##field(attrs).i64)
  const uint32_t source = LINK(source);
  const uint32_t sink = LINK(sink);
  const uint32_t length = LINK(length);
  const uint64_t records = loom_aie4_array_array_fifo_link_records(attrs).i64;
  if (source >= count || sink >= count || !records) {
    return IREE_SV("a nonempty FIFO link between members of one program group");
  }
  loom_aie4_core_ring_t rings[2];
  loom_aie4_endpoint_t endpoints[2];
  for (uint32_t side = 0; side < 2; ++side) {
    loom_aie4_core_usage_t* usage = &placements[side ? sink : source].usage;
    const uint32_t offset = side ? LINK(sink_offset) : LINK(source_offset);
    endpoints[side] = loom_aie4_endpoint(family, usage->tile, offset);
    const iree_string_view_t error = loom_aie4_plan_core_ring(
        endpoints[side].facts, usage, side, offset, length,
        side ? LINK(sink_capacity) : LINK(source_capacity),
        side ? LINK(sink_stride) : LINK(source_stride),
        side ? LINK(sink_lock) : LINK(source_lock), &rings[side]);
    if (!iree_string_view_is_empty(error)) {
      return error;
    }
  }
#undef LINK
  const bool cyclic =
      records > loom_xdna_dma_queued_repetitions(&endpoints[0].facts->dma);
  endpoints[0].repeats = endpoints[1].repeats =
      cyclic ? 0 : (uint16_t)(records - 1);
  fifos->members[fifos->count] =
      (loom_aie4_fifo_t){.transfer = {.endpoints = {endpoints[0], endpoints[1]},
                                      .remaining = length},
                         .rings = {rings[0], rings[1]},
                         .cyclic = cyclic,
                         .ingress = true,
                         .source = (uint8_t)fifos->count};
  ++fifos->count;
  ++fifos->senders;
  ++fifos->links;
  return iree_string_view_empty();
}

// A standalone run is a group of one. Prepare every program before
// enabling any core. The enables and DONE polls fit on one page so page
// loading never interrupts the launch of a group.
static iree_status_t loom_aie4_run_workers(
    const loom_target_emit_request_t* request, loom_aie4_controller_t* job,
    loom_aie4_workers_t* workers, const loom_op_t** command, bool* out_valid) {
  const loom_op_t* first = *command;
  const loom_op_t* op = first;
  uint32_t count = 1;
  uint64_t occupied = 0;
  loom_aie4_placement_t placements[LOOM_AIE4_CORE_LIMIT];
  loom_aie4_fifos_t fifos;
  fifos.count = 0;
  fifos.column_masks[0] = fifos.column_masks[1] = 0;
  fifos.relays = fifos.unpaired = 0;
  memset(fifos.next_lock, 0, sizeof(fifos.next_lock));
  fifos.senders = fifos.shims = fifos.indexed = fifos.links = 0;
  fifos.segmented = false;
  if (loom_low_op_descriptor(op) ==
      AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_GROUP) {
    count = (uint32_t)loom_aie4_array_array_program_group_count(
                loom_low_op_attrs(op))
                .i64;
    const uint32_t cores =
        job->routes.family->column_count * LOOM_AIE4_COMPUTE_ROWS;
    if (!count || count > cores) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a nonempty group within the partition"));
    }
    op = op->next_op;
  }
  for (uint32_t i = 0; i < count; ++i) {
    if (!op || !loom_low_op_isa(op) ||
        loom_low_op_descriptor(op) !=
            AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_PROGRAM_RUN) {
      return loom_aie4_reject(request, first,
                              IREE_SV("one program.run per group member"));
    }
    bool prepared = false;
    IREE_RETURN_IF_ERROR(loom_aie4_prepare_worker(request, job, workers, &op,
                                                  &occupied, &fifos,
                                                  &placements[i], &prepared));
    if (!prepared) {
      return iree_ok_status();
    }
    *command = op;
    op = op->next_op;
  }
  if (fifos.unpaired) {
    return loom_aie4_reject(request, first,
                            IREE_SV("one fifo.send per fifo.interleave"));
  }
  while (op && loom_low_op_isa(op) &&
         loom_low_op_descriptor(op) ==
             AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_FIFO_LINK) {
    const iree_string_view_t error = loom_aie4_prepare_link(
        job->routes.family, op, count, placements, &fifos);
    if (!iree_string_view_is_empty(error)) {
      return loom_aie4_reject(request, op, error);
    }
    *command = op;
    op = op->next_op;
  }
  IREE_RETURN_IF_ERROR(loom_aie4_install_workers(job, count, placements));
  if (fifos.count) {
    if (fifos.column_masks[0]) {
      bool valid = false;
      IREE_RETURN_IF_ERROR(
          loom_aie4_column_transfers(request, job, first, &fifos, 0, &valid));
      if (!valid) {
        return iree_ok_status();
      }
    }
    uint64_t engines[2] = {0};
    uint8_t pools[LOOM_AIE4_COLUMN_LIMIT][LOOM_AIE4_SHIM_POOLS] = {{0}};
    uint8_t (*slots)[LOOM_AIE4_SHIM_POOLS] = fifos.segmented ? pools : NULL;
    loom_xdna_array_route_tree_t trees[LOOM_AIE4_FIFO_LIMIT];
    loom_xdna_array_route_builder_reset(&job->routes);
    for (uint32_t i = 0; i < fifos.count; ++i) {
      loom_aie4_fifo_t* fifo = &fifos.members[i];
      if (fifo->source == i) {
        trees[i] = (loom_xdna_array_route_tree_t){0};
      } else {
        fifo->transfer.endpoints[0] =
            fifos.members[fifo->source].transfer.endpoints[0];
      }
      if (!loom_aie4_connect(job, engines, slots,
                             fifo->index.segments ? fifo->index.segments : 1,
                             &trees[fifo->source], fifo->transfer.endpoints)) {
        return loom_aie4_reject(request, first,
                                IREE_SV("concurrent FIFO circuits"));
      }
    }
    for (uint64_t mask = fifos.relays; mask; mask &= mask - 1) {
      loom_aie4_relay_t* relay =
          fifos.members[iree_math_count_trailing_zeros_u64(mask)].relay;
      loom_xdna_array_route_tree_t tree = {0};
      if (!loom_aie4_connect(job, engines, slots, 1, &tree,
                             relay->transfer.endpoints)) {
        return loom_aie4_reject(request, first,
                                IREE_SV("a column circuit per relayed stream"));
      }
    }
    IREE_RETURN_IF_ERROR(loom_aie4_start_fifos(job, &fifos, count));
  } else {
    IREE_RETURN_IF_ERROR(loom_aie4_close_circuits(job));
    IREE_RETURN_IF_ERROR(loom_aie4_reserve(job, 64 * count, 0));
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_masked(job, AIE4_MASK_WRITE32,
                     placements[i].base + AIE4_CORE_CONTROL, AIE4_CORE_ENABLE,
                     AIE4_CORE_ENABLE);
  }
  for (uint32_t i = 0; i < count; ++i) {
    loom_aie4_masked(job, AIE4_MASK_POLL32,
                     placements[i].base + AIE4_CORE_STATUS, AIE4_CORE_DONE,
                     AIE4_CORE_DONE);
    if (!fifos.count) {
      loom_aie4_reset_core(job, placements[i].base);
    }
  }
  if (fifos.count) {
    for (uint64_t mask = fifos.relays; mask; mask &= mask - 1) {
      const loom_aie4_fifo_t* fifo =
          &fifos.members[iree_math_count_trailing_zeros_u64(mask)];
      const loom_aie4_endpoint_t* endpoints = fifo->relay->transfer.endpoints;
      loom_aie4_wait_idle(job, &endpoints[!fifo->ingress]);
      if (fifo->cyclic) {
        loom_aie4_stop_cyclic(job, &endpoints[fifo->ingress]);
      } else {
        loom_aie4_wait_idle(job, &endpoints[fifo->ingress]);
      }
    }
    for (uint32_t i = 0; i < fifos.count; ++i) {
      loom_aie4_finish_fifo(job, &fifos.members[i], i);
    }
    for (uint32_t i = 0; i < count; ++i) {
      loom_aie4_reset_core(job, placements[i].base);
    }
    if (fifos.column_masks[1]) {
      return loom_aie4_column_transfers(request, job, first, &fifos, 1,
                                        out_valid);
    }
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
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(arena, program->binding_count,
                                                 sizeof(*program->bindings),
                                                 (void**)&program->bindings));
  if (program->binding_count) {
    memset(program->bindings, 0,
           program->binding_count * sizeof(*program->bindings));
  }
  loom_aie4_controller_t job = {
      .arena = arena,
      .program = program,
      .text_size = AIE4_PREFIX_BYTES,
      .binding_limit = layout.has_binding_slot_count
                           ? layout.binding_slot_count
                           : LOOM_XDNA_ARRAY_MAX_BINDING_SLOT_COUNT,
      .binding_capacity = program->binding_count};
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(arena, AIE4_PAGE_BYTES, (void**)&job.bytes));
  const loom_region_t* region = loom_low_func_def_body(function);
  const loom_block_t* block = loom_region_const_entry_block(region);
  if (region->block_count != 1) {
    return loom_aie4_reject(request, function,
                            IREE_SV("a straight-line AIE4 array program"));
  }
  IREE_ASSERT_LE(family->column_count * family->dma_channels_per_column[0], 64);
  IREE_ASSERT_LE(family->column_count * family->dma_channels_per_column[1], 64);
  // Paths from column SRAM to the successive cores cross 2, 3, 4 and 5
  // switches. Each live shim channel adds at most one edge. This bounds a
  // column at 48 local edges and also covers six standalone paths of six
  // edges. A branched input may additionally cross the whole partition.
  const uint32_t core_switches =
      LOOM_AIE4_COMPUTE_ROWS * (LOOM_AIE4_COMPUTE_ROWS + 3) / 2;
  const uint32_t span = family->column_count - 1;
  const uint32_t column_edges =
      core_switches * LOOM_AIE4_CORE_STREAM_LIMIT + LOOM_AIE4_SHIM_SENDERS +
      LOOM_AIE4_SHIM_RECEIVERS +
      LOOM_AIE4_COMPUTE_ROWS * LOOM_AIE4_CORE_RECEIVERS * span;
  const uint32_t edges =
      (uint32_t)iree_min((uint64_t)block->op_count * (family->row_count + span),
                         family->column_count * column_edges);
  IREE_RETURN_IF_ERROR(loom_xdna_array_route_builder_initialize(
      family, edges, arena, &job.routes));
  for (const loom_op_t* op = block->first_op; op; op = op->next_op) {
    if (loom_low_return_isa(op)) {
      continue;
    }
    if (!loom_low_op_isa(op)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a finite AIE4 controller instruction"));
    }
    if (loom_aie4_is_fifo(op)) {
      return loom_aie4_reject(request, op,
                              IREE_SV("a program.run to own each FIFO"));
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
    bool valid = false;
    IREE_RETURN_IF_ERROR(loom_aie4_run_transfers(request, &job, &op, &valid));
    if (!valid) {
      return iree_ok_status();
    }
  }
  IREE_RETURN_IF_ERROR(loom_aie4_close_circuits(&job));
  IREE_RETURN_IF_ERROR(loom_aie4_seal(&job));
  *out_valid = true;
  return iree_ok_status();
}
