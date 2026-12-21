// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE4_STREAM_GROUP_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE4_STREAM_GROUP_H_

#include "loom/analysis/storage_geometry.h"
#include "loom/target/arch/amd/xdna/aie4/array_descriptors.h"
#include "loom/target/arch/amd/xdna/aie4/layout.h"
#include "loom/target/arch/amd/xdna/aie4/task_list.h"
#include "loom/target/arch/amd/xdna/array/invocation.h"
#include "loom/target/arch/amd/xdna/array/worker.h"

#ifdef __cplusplus
extern "C" {
#endif

// Native address dimensions and periodic gaps in a binding traversal.
typedef struct loom_aie4_binding_pattern_t {
  // Repeated byte interval covering rows of all records.
  loom_storage_geometry_band_t band;
  // Repeated byte interval covering one whole window.
  loom_storage_geometry_band_t windows;
  // Number of trailing word-dimension immediates for one record.
  uint32_t field_count;
  // Number of coordinates visited on the unwrapped outermost axis.
  uint32_t outer_extent;
  // Inner wrap, outer step pairs in native word units.
  uint32_t fields[2 * LOOM_AIE4_SHIM_OUTER_AXES];
} loom_aie4_binding_pattern_t;

static_assert(LOOM_AIE4_TRANSFER_LIMIT <= UINT8_MAX &&
                  LOOM_AIE4_CORE_LIMIT <= UINT8_MAX,
              "action group sizes fit in a byte");

typedef struct loom_aie4_action_t {
  // Selected native instruction.
  uint16_t descriptor;
  // Number of joined actions starting here, or zero for an interior action.
  uint8_t group_size;
  // Last action of independently advancing column sequences.
  bool join_columns;
  // Source effect used for diagnostics on the resulting array instruction.
  loom_location_id_t location;
  // Worker, binding, or ordered core action for a local link.
  uint64_t ordinal;
  // External byte displacement within the caller binding.
  uint64_t binding_offset;
  // Extent reached by all records in the binding, including gaps.
  uint64_t binding_span;
  // Word dimensions and disjointness evidence for noncontiguous accesses.
  const loom_aie4_binding_pattern_t* pattern;
  // Placement of the worker or SRAM endpoint in the admitted partition.
  loom_xdna_tile_coordinate_t tile;
  // Transfer displacement or first free SRAM byte for a worker.
  uint32_t tile_offset;
  // Payload bytes per record, contiguous in SRAM.
  uint32_t length;
  // Comparable alias scope when the binding itself is the storage root.
  loom_value_fact_alias_scope_id_t binding_scope;
} loom_aie4_action_t;

typedef struct loom_aie4_stream_index_t {
  // Progressions of both fields relative to the admitted record.
  const loom_pipeline_indexed_transport_t* traversal;
  // Identity of an equal, whole selector loaded during one DMA group.
  const loom_aie4_action_t* source;
  // Invocation channel supplying the relative address.
  iree_host_size_t channel;
  // Number of payload endpoints sharing this selector's lifetime.
  iree_host_size_t endpoint_count;
  // Tile holding the offset record.
  loom_xdna_tile_coordinate_t tile;
  // Byte offset of the record on that tile, assigned on admission.
  uint32_t offset;
  // Maximum records in one packed selection, including every pitched row.
  uint32_t period;
  // Shim pool slots needed simultaneously, independent of the trip count.
  uint8_t slots;
  // Task writer variant, or UINT8_MAX for a controller-bound traversal.
  uint8_t mode;
} loom_aie4_stream_index_t;

// A stream connects a core to a caller binding or another local ring.
enum {
  LOOM_AIE4_STREAM_ORDINARY,
  // A stable source may be staged to make a shim sender available.
  LOOM_AIE4_STREAM_STABLE_INPUT,
  LOOM_AIE4_STREAM_RETAIN_INPUT,
  // All distinct windows of a stable input fit before the group starts.
  LOOM_AIE4_STREAM_PRELOAD_INPUT,
  // One transfer acquired in the core's entry block. Later reservations
  // in this worker can write back to its source.
  LOOM_AIE4_STREAM_ENTRY_INPUT,
  LOOM_AIE4_STREAM_EXCLUSIVE_OUTPUT,
  LOOM_AIE4_STREAM_CORE_LINK,
};

// One complete transport on the opposite side of a core endpoint. Repetition
// stays in the worker and DMA task. Receivers of an explicit fanout refer to
// the very same external phase, even if scheduled in separate groups.
typedef struct loom_aie4_stream_t {
  // Selected direction, binding and first record.
  loom_aie4_action_t transfer;
  // Further binding projections in issue order, all borrowing the same slot.
  const loom_aie4_action_t* pieces;
  union {
    // Transfer count and address progression for a binding.
    const loom_pipeline_transport_phase_t* phase;
    // Number of complete records carried by a core link.
    uint64_t link_records;
  };
  // Selectors borrowed from a resident record for this traversal.
  loom_aie4_stream_index_t* index;
  // Unique instruction worker owning the opposite endpoint.
  const loom_pipeline_worker_t* owner;
  // Other concurrent streams of the same worker.
  struct loom_aie4_stream_t* next;
  // Complete ring storage before projection onto the transferred bytes.
  const loom_xdna_channel_storage_t* storage;
  // Second producer of a merged output or opposite end of a core link.
  const struct loom_aie4_stream_t* partner;
  // Packed records in column SRAM, or UINT32_MAX for a direct stream.
  uint32_t via_offset;
  union {
    // Start of the private column region for a task list.
    uint32_t task_offset;
    // Step in words for an additional axis in an interleaved output.
    uint32_t producer_step;
  };
  // Number of local records.
  uint8_t capacity;
  // Local free-slot semaphore. The next selector counts ready records.
  uint8_t free_lock;
  // Local link or binding policy established at admission.
  uint8_t binding_policy;
  // Earlier FIFO owning the shared binding endpoint, or UINT8_MAX.
  uint8_t peer;
  // This explicit distribution can bind several cores to the same sender.
  bool multicast;
} loom_aie4_stream_t;

static inline const loom_aie4_action_t* loom_aie4_stream_piece(
    const loom_aie4_stream_t* stream, uint32_t index) {
  return index ? &stream->pieces[index - 1] : &stream->transfer;
}

// The shape of an address is independent of when the core consumes it.
// Even a single input acquired at entry can need a wide displacement.
static inline bool loom_aie4_uses_task_writer(
    const loom_aie4_stream_t* stream) {
  return stream->index && stream->index->mode != UINT8_MAX;
}

static inline bool loom_aie4_uses_record_limit(
    const loom_aie4_stream_t* stream) {
  return stream->index && stream->index->mode == AIE4_TASK_REPEAT;
}

// Input progress established while binding the core's channel actions.
enum {
  LOOM_AIE4_INPUT_ORDER_UNPROVEN,
  // At most one streaming input and no local link to another core.
  LOOM_AIE4_INPUT_ORDER_SINGLE,
  // Both inputs advance one record and return both credits in each round.
  LOOM_AIE4_INPUT_ORDER_PAIRED,
  // Two external inputs, fixed control flow and no links to other cores.
  LOOM_AIE4_INPUT_ORDER_FIXED,
};

// An unpaired receiver can bind to one FIFO ordinal or share several
// senders exclusively with replicas of its own fixed program.
enum {
  LOOM_AIE4_MULTICAST_REPLICAS = LOOM_AIE4_FIFO_LIMIT,
  LOOM_AIE4_MULTICAST_ANY,
};

typedef struct loom_aie4_progress_t {
  // Next transport step or structural core block.
  iree_host_size_t next;
  // Steps including the run of a core worker.
  iree_host_size_t count;
  // Completed sites within the core block, or consumers of an index.
  iree_host_size_t within_block;
  // Invocation channel by action ordinal, retained through worker cloning.
  iree_host_size_t* channels;
  // Static slots by core action or transport admission value, when needed.
  uint32_t* slots;
  // Local address and lock aperture. NULL for controller strands.
  const loom_xdna_address_window_t* window;
  // Index of the worker that owns this core's closed instruction body.
  iree_host_size_t program;
  // Whether read handles need to carry offsets across control-flow edges.
  bool reborrows;
  // A core group starts and joins all transfers of this controller strand.
  bool streamed;
  // Progress proof for the core's inputs, from LOOM_AIE4_INPUT_ORDER_*.
  uint8_t input_order;
  // Shared sender ordinal or LOOM_AIE4_MULTICAST_* within the current group.
  uint8_t multicast_source;
  // Number of distinct inputs offered to multiple receivers.
  uint8_t multicast_inputs;
  // Number of this core's streams still waiting for an address record.
  uint8_t pending_indices;
  // Linked streams of a core or contiguous endpoints borrowing this index.
  loom_aie4_stream_t* streams;
  // Captured local buffers and views resolved in the same aperture.
  loom_xdna_worker_storage_t captures;
} loom_aie4_progress_t;

static inline bool loom_aie4_core_link(const loom_aie4_stream_t* stream) {
  return stream->binding_policy == LOOM_AIE4_STREAM_CORE_LINK;
}

static inline bool loom_aie4_ingress(const loom_aie4_stream_t* stream) {
  return stream->transfer.descriptor ==
         AIE4_ARRAY_DESCRIPTOR_REF_ARRAY_DMA_LOAD;
}

// Selected rows arrive as one packed period. Only a regular outer window
// advances the column panel independently of that period.
static inline uint32_t loom_aie4_stream_period(
    const loom_aie4_stream_t* stream) {
  if (stream->index) {
    return stream->index->period;
  }
  return stream->phase->byte_stride ? (uint32_t)stream->phase->period : 1u;
}

static inline const loom_pipeline_transport_window_t* loom_aie4_column_window(
    const loom_aie4_stream_t* stream) {
  return stream->index ? NULL : stream->phase->window;
}

// Assigns a complete FIFO to this worker and checks an admission site's
// record and credit counts. Returns an unmet requirement or an empty view.
iree_string_view_t loom_aie4_attach_stream(loom_aie4_progress_t* cursor,
                                           const loom_pipeline_worker_t* worker,
                                           const loom_xdna_tile_facts_t* tile,
                                           loom_aie4_stream_t* stream,
                                           iree_host_size_t site,
                                           uint32_t retired_inputs);

// A read may share any other read. Every write must be disjoint from all
// concurrent accesses in its address space. FIFO offsets are tile-relative.
// Different caller bindings can still alias unless their roots are disjoint.
// Any periodic gaps must hold across all selected origins.
bool loom_aie4_bindings_independent(const loom_aie4_action_t* a,
                                    const loom_aie4_action_t* b);

// Two writes can share an issue group when the invocation proved exclusive
// ownership in their bindings' coordinates. Otherwise compare the actual
// transfers that would run together, including any simultaneous reads.
bool loom_aie4_streams_independent(const loom_aie4_stream_t* a,
                                   const loom_aie4_stream_t* b);

// A tree turns onto the receiving core's row. Each sender occupies one lane
// per directed link regardless of how many receivers use that prefix.
typedef struct loom_aie4_multicast_row_t {
  // FIFO ordinals by direction and lower column of the traversed link.
  uint64_t senders[2][LOOM_AIE4_COLUMN_LIMIT - 1];
} loom_aie4_multicast_row_t;

// The authored column prefix is immovable. Scratch following it can grow
// while admitting workers, up to one allocation per local FIFO endpoint.
typedef struct loom_aie4_column_scratch_t {
  // Live extent, including the authored prefix, in bytes.
  uint32_t used;
  // List storage grows down from the end of the column SRAM.
  uint32_t limit;
  // Number of packed allocations and direct inputs eligible for staging.
  uint32_t count;
  // Owners in placement order. A direct input occupies no bytes.
  loom_aie4_stream_t*
      owners[LOOM_AIE4_COMPUTE_ROWS * LOOM_AIE4_CORE_STREAM_LIMIT];
} loom_aie4_column_scratch_t;

// Incremental admission state for consecutive, ready core runs.
typedef struct loom_aie4_stream_group_t {
  // First run, which owns the group size.
  loom_aie4_action_t* first;
  // Physical tiles occupied until the group drains.
  uint64_t occupied;
  // Scratch reserved by binding streams in each column.
  loom_aie4_column_scratch_t scratch[LOOM_AIE4_COLUMN_LIMIT];
  // Senders sharing each directed horizontal link.
  loom_aie4_multicast_row_t rows[LOOM_AIE4_COMPUTE_ROWS];
} loom_aie4_stream_group_t;

// Appends the next worker or starts another group if its simultaneous
// streams, engines or local storage cannot coexist with those already placed.
bool loom_aie4_stream_group_append(loom_aie4_stream_group_t* group,
                                   const loom_xdna_array_family_t* family,
                                   loom_aie4_progress_t* workers,
                                   const uint32_t* column_bytes,
                                   uint32_t column_capacity,
                                   loom_aie4_action_t* run);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE4_STREAM_GROUP_H_
