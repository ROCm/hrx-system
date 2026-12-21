// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Column-local issue of admitted DMA endpoints, their rings and worker loads.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_DMA_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_DMA_H_

#include "loom/target/arch/amd/xdna/aie4/controller_page.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/shim.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_aie4_controller_t {
  // Commands, inline data and relocations local to this controller.
  loom_aie4_page_builder_t page;
  // DMA channels released from reset, indexed by direction and array ordinal.
  uint64_t enabled_channels[2];
  // Capacity of the program's dynamic relocation array.
  iree_host_size_t relocation_capacity;
} loom_aie4_controller_t;

// Installs a full-width invocation address in a stopped core's data memory.
iree_status_t loom_aie4_install_address(loom_aie4_controller_t* controller,
                                        uint32_t destination, uint32_t binding,
                                        uint64_t maximum);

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

// One descriptor's external address walk and relocation.
typedef struct loom_aie4_shim_piece_t {
  // Native address dimensions and total physical reach.
  loom_aie4_shim_task_t shim;
  // Byte addend of the shim relocation, including for indirect transfers.
  uint64_t offset;
  // Bytes contributed by this piece of a chained FIFO record.
  uint32_t length;
  // Index of the invocation argument connected to the shim.
  uint16_t binding;
} loom_aie4_shim_piece_t;

typedef struct loom_aie4_transfer_t {
  // Sender then receiver, in DMA direction order.
  loom_aie4_endpoint_t endpoints[2];
  // First or sole external descriptor. Local links have none.
  loom_aie4_shim_piece_t origin;
  // Subsequent traversals in this window sharing the local descriptor.
  uint8_t followers;
  // Bytes remaining in this binding traversal.
  uint32_t remaining;
  // Local bytes issued together in a finite transfer window.
  uint32_t issue_length;
  // Consecutive records packed into column SRAM.
  uint32_t memory_records;
  // Selector borrowed by a finite transfer between the shim and column.
  const loom_aie4_shim_index_t* selection;
} loom_aie4_transfer_t;

typedef struct loom_aie4_relay_t {
  // Live circuit between the column tile and the external binding.
  loom_aie4_transfer_t transfer;
  // First free/ready lock pair on the memory tile.
  uint8_t free_lock;
  // Sender executions per input window, or two slots per output producer.
  uint8_t credits;
} loom_aie4_relay_t;

// Each transfer has a private receiver and can share its sender.
typedef struct loom_aie4_fifo_t {
  // Sender and receiver of one record, in DMA direction order.
  loom_aie4_transfer_t transfer;
  // Further shim descriptors in the order of their bytes in each record.
  const loom_aie4_shim_piece_t* pieces;
  // Live column circuit, or NULL for a direct or prepacked stream.
  loom_aie4_relay_t* relay;
  // A device-selected task stream, or NULL for controller-issued DMA.
  struct loom_aie4_list_t* list;
  // SRAM selector of a finite shim repeat count, if device supplied.
  const loom_op_t* limit;
  // Column read dimensions for a replayed input.
  loom_aie4_panel_t panel;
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
  // Binding traversals issued through the shim's control port.
  uint64_t lists;
  // Whole traversals issued with a live count from a selector core.
  uint64_t limits;
  // Interleaved outputs still awaiting their second producer.
  uint64_t unpaired;
  // Next free lock in each memory tile.
  uint8_t next_lock[LOOM_AIE4_COLUMN_LIMIT];
  // Any member needs a contiguous run of shim descriptors.
  bool segmented;
  // Length of the initialized prefix.
  uint32_t count;
} loom_aie4_fifos_t;

// One image with independent destinations to install while configuring
// segmented DMA. The controller keeps every destination core disabled.
typedef struct loom_aie4_pending_program_t {
  // Complete instruction image, borrowed from the worker cache.
  iree_const_byte_span_t contents;
  // Instruction apertures still missing this image.
  uint32_t bases[LOOM_AIE4_CORE_LIMIT];
  // Number of apertures. Zero when all installations are synchronous.
  uint32_t count;
} loom_aie4_pending_program_t;

// Independent binding-to-SRAM transfers on one controller. Both endpoints
// of a finite transfer live in the column containing the local SRAM.
typedef struct loom_aie4_transfer_batch_t {
  // Window indices of the active transfers.
  uint32_t members;
  // Additional shim descriptors chained after the active heads.
  uint32_t followers;
  // Space for all queue writes, including repeated tasks.
  uint32_t task_bytes;
  // Padded bytes of the two head descriptors for each active transfer.
  uint32_t image_bytes;
} loom_aie4_transfer_batch_t;

// Records an admitted transfer while its engines and slots are assigned.
void loom_aie4_add_transfer(loom_aie4_transfer_batch_t* batch, uint32_t index,
                            const loom_aie4_transfer_t* transfer);

// Installs, queues and drains the local transfers. Any residual word is
// retained in the window for issue in the next batch.
iree_status_t loom_aie4_issue_transfers(loom_aie4_controller_t* job,
                                        const loom_aie4_transfer_batch_t* batch,
                                        loom_aie4_transfer_t* window);

// A cross-column core link has its sender and receiver in different plans.
// Each engine, including a multicast sender, has exactly one issuer.
typedef struct loom_aie4_fifo_plan_t {
  // FIFO indices local to this controller, indexed by direction.
  uint64_t endpoints[2];
  // Memory tile relays with two additional endpoints in this column.
  uint64_t relays;
  // Local shim engines driven by column DMA instead of direct queue writes.
  uint64_t lists;
  // Command bytes needed to arm local tasks in each direction.
  uint32_t task_bytes[2];
  // Command bytes for local idle polls and cyclic channel resets.
  uint32_t finish_bytes;
  // Shim address relocations, including the tails of segmented lists.
  uint32_t shims;
} loom_aie4_fifo_plan_t;

enum {
  AIE4_MEMORY_LOCK_BASE = 0x10000,
  AIE4_MEMORY_LOCK_WINDOW = 448,
  AIE4_LOCK_STRIDE = 16,
};

// Reserve the binding relocations of a chain before opening it.
iree_status_t loom_aie4_reserve_addresses(loom_aie4_controller_t* job,
                                          uint32_t count);

// Set the external origin in a prebound descriptor or task writer record.
void loom_aie4_bind_origin(loom_aie4_controller_t* job, uint32_t offset,
                           const loom_aie4_shim_piece_t* origin,
                           const loom_xdna_dma_facts_t* shim);

// Encodes the address walk shared by prebound tasks and ring slots.
void loom_aie4_shim_dimensions(uint8_t* bd, const loom_aie4_shim_task_t* shim,
                               uint32_t next);

// Joins the native engine, including its in-flight transfers.
static inline void loom_aie4_join_engine(loom_aie4_page_builder_t* page,
                                         uint32_t base,
                                         loom_aie4_dma_engine_t engine) {
  loom_aie4_masked(page, AIE4_MASK_POLL32, base + engine.status, 0x01f8003c, 0);
}

static inline void loom_aie4_stop_engine(loom_aie4_page_builder_t* page,
                                         uint32_t base,
                                         loom_aie4_dma_engine_t engine) {
  loom_aie4_write(page, base + engine.control, 2);
  loom_aie4_write(page, base + engine.control, 0);
  loom_aie4_join_engine(page, base, engine);
}

// Assigns a newly connected endpoint to its issuing controller.
void loom_aie4_add_fifo_endpoint(loom_aie4_fifo_plan_t* plan, uint32_t index,
                                 const loom_aie4_fifo_t* fifo, uint32_t side);

// Assigns the relay's shim and memory tile endpoints together.
void loom_aie4_add_relay(loom_aie4_fifo_plan_t* plan, uint32_t index,
                         const loom_aie4_fifo_t* fifo);

// Install the local half of a list and its transposed column panel.
// The channels stay idle until their ordered worker group starts.
iree_status_t loom_aie4_prepare_list_panel(loom_aie4_controller_t* job,
                                           const loom_aie4_fifo_t* fifo,
                                           uint32_t shape);

// Installs local descriptors, locks and program memory while cores are
// disabled. A memory relay can start as soon as its routes are established.
iree_status_t loom_aie4_prepare_fifos(
    loom_aie4_controller_t* job, const loom_aie4_fifos_t* fifos,
    const loom_aie4_fifo_plan_t* plan,
    const loom_aie4_pending_program_t* pending);

// Arms local receivers and senders after every controller has installed its
// endpoints. Reserves room for core operations and FIFO teardown.
iree_status_t loom_aie4_start_fifos(loom_aie4_controller_t* job,
                                    const loom_aie4_fifos_t* fifos,
                                    const loom_aie4_fifo_plan_t* plan,
                                    uint32_t core_bytes);

// Joins local relays and DMA endpoints once every worker has reported DONE.
void loom_aie4_finish_fifos(loom_aie4_controller_t* job,
                            const loom_aie4_fifos_t* fifos,
                            const loom_aie4_fifo_plan_t* plan);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_DMA_H_
