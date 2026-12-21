// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// One finite control stream per active binding engine. Compute SRAM
// supplies the selections. Column SRAM stores only commands and tokens.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_LIST_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_LIST_H_

#include "loom/target/arch/amd/xdna/aie4/controller_dma.h"
#include "loom/target/arch/amd/xdna/aie4/task_list.h"
#include "loom/target/arch/amd/xdna/array/route.h"

#ifdef __cplusplus
extern "C" {
#endif

// Prepares one finite DMA issue after route placement assigns the shim slot.
iree_string_view_t loom_aie4_plan_repeat(const loom_xdna_array_family_t* family,
                                         const loom_aie4_fifo_t* fifo,
                                         loom_xdna_tile_coordinate_t* out_tile,
                                         uint32_t* out_arguments);

// Consumes the task writer's two result words. Requires 28 controller bytes.
void loom_aie4_issue_repeat(loom_aie4_page_builder_t* page, uint32_t scratch);

typedef struct loom_aie4_list_t {
  // Source of the task writer reference and diagnostics.
  const loom_op_t* op;
  // Compute tile containing the selector record.
  loom_xdna_tile_coordinate_t tile;
  // Array aperture of the column's memory tile.
  uint32_t column_base;
  // Array address of the private task writer arguments.
  uint32_t argument_base;
  // Array address of the outer bound, or zero for a fixed list.
  uint32_t bound;
  // Tile-local arguments. The first two words are the binding relocation.
  uint32_t arguments[AIE4_LIST_ARGUMENT_BYTES / 4];
  // First control packet in the memory tile's DMA word address space.
  uint32_t start;
  // Capacity in packets, including one terminal per ring credit.
  uint16_t capacity;
  // Words per packet, including the descriptor and enqueue writes.
  uint8_t words;
  // Private memory-tile lock counting reusable descriptors.
  uint8_t lock;
  // Memory DMA engine issuing commands.
  uint8_t sender;
  // Memory DMA engine accepting completion tokens.
  uint8_t receiver;
  // Shared paths installed and removed by this member.
  uint8_t paths;
} loom_aie4_list_t;

// Completion tokens share one word just past the last possible request.
static inline uint32_t loom_aie4_list_token_word(const loom_aie4_list_t* list) {
  return list->start + list->capacity * list->words;
}

// Decodes a verified Low FIFO into a bounded device-selected traversal.
iree_string_view_t loom_aie4_plan_list(const loom_module_t* module,
                                       const loom_xdna_array_family_t* family,
                                       const loom_op_t* op, uint32_t column,
                                       uint64_t external, uint32_t period,
                                       uint32_t stride, uint64_t records,
                                       loom_aie4_fifo_t* fifo);

// Assigns the more restricted command paths before routing payloads.
bool loom_aie4_reserve_requests(loom_xdna_array_route_builder_t* routes,
                                uint64_t* senders, loom_aie4_fifos_t* fifos);

// Connects each token return from the selected shim bank to a free receiver.
bool loom_aie4_connect_lists(const loom_xdna_array_family_t* family,
                             uint64_t busy, loom_aie4_fifos_t* fifos);

// Receives a variable-length stream from the task writer on a drained
// circuit. The last packet closes the receive even for an empty list.
iree_status_t loom_aie4_receive_list(loom_aie4_controller_t* job,
                                     const loom_aie4_fifo_t* fifo,
                                     uint32_t channel);
void loom_aie4_join_list_writer(loom_aie4_page_builder_t* page,
                                const loom_aie4_list_t* list, uint32_t channel);

// Arms and joins private shim rings within one controller's worker group.
iree_status_t loom_aie4_start_lists(loom_aie4_page_builder_t* page,
                                    const loom_aie4_fifos_t* fifos,
                                    uint64_t members);
void loom_aie4_join_lists(loom_aie4_page_builder_t* page,
                          const loom_aie4_fifos_t* fifos, uint64_t members);
iree_status_t loom_aie4_stop_lists(loom_aie4_page_builder_t* page,
                                   const loom_aie4_fifos_t* fifos,
                                   uint64_t members);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_CONTROLLER_LIST_H_
