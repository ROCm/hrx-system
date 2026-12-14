// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef LIBHRX_SRC_LIBHRX_COMMAND_RECORDING_H_
#define LIBHRX_SRC_LIBHRX_COMMAND_RECORDING_H_

#include "atomic_operation.h"
#include "graph_analysis.h"
#include "hrx_runtime.h"
#include "iree/hal/api.h"

#ifdef __cplusplus
extern "C" {
#endif

// Commands stored inline in frontend graph nodes. Dispatch, copy, and fill are
// producer-resolved; semantic atomics are queue-resolved during graph
// instantiation. Resources are borrowed under each producer's lifetime
// contract, and argument storage is graph-owned. Retaining HAL command buffers
// capture their usual references. The four kinds also index the
// compilation-only partition command mask.
enum hrx_command_kind_e {
  HRX_COMMAND_DISPATCH = 0,
  HRX_COMMAND_COPY,
  HRX_COMMAND_FILL,
  HRX_COMMAND_ATOMIC_BATCH,
  HRX_COMMAND_COUNT,
};
static_assert(HRX_COMMAND_COUNT <= 4,
              "graph analysis stores two-bit command kinds");

typedef struct hrx_command_t {
  // Resolved operation kind; frontend node classification stays separate.
  uint8_t kind;
} hrx_command_t;

// Queue-independent graph payload retained until instantiation resolves the
// exact recording family. Replay never consumes this representation.
typedef struct hrx_command_atomic_batch_semantic_t {
  // Common first member used by graph analysis to classify the command.
  hrx_command_t command;
  // Number of semantic entries in |operations|.
  iree_host_size_t operation_count;
  // Mutable graph-owned descriptors whose target wrappers are retained by the
  // graph. Graph edit APIs may replace entries before instantiation.
  hrx_atomic_operation_t* operations;
} hrx_command_atomic_batch_semantic_t;

typedef struct hrx_command_dispatch_t {
  // Common first member used by the recorder to select a typed payload.
  hrx_command_t command;
  // Nonzero when inline extended geometry follows this structure.
  uint8_t extended_geometry;
  // Export selected from the executable.
  uint32_t export_ordinal;
  // Already translated HAL dispatch flags; no truncation.
  iree_hal_dispatch_flags_t flags;
  // Executable retained by the existing graph/module ownership machinery.
  hrx_executable_t executable;
  // Graph-owned fixed argument bytes; embedded pointers remain borrowed.
  iree_const_byte_span_t constants;
  // Graph-owned explicit binding references.
  iree_hal_buffer_ref_list_t bindings;
  // Number of workgroups in each dimension.
  uint32_t workgroup_count[3];
  // Number of workitems in each workgroup dimension.
  uint32_t workgroup_size[3];
} hrx_command_dispatch_t;

typedef struct hrx_command_dispatch_extended_t {
  // Ordinary dispatch prefix.
  hrx_command_dispatch_t dispatch;
  // Dynamic workgroup-local storage in bytes.
  uint32_t dynamic_workgroup_local_memory;
  // Exact workitem extent, or all zeroes for workgroup-derived extents.
  uint32_t workitem_count[3];
} hrx_command_dispatch_extended_t;

// Validates public dispatch geometry and flags and initializes the shared
// producer-resolved form. Callers resolve argument storage independently under
// their own capture or submission lifetime. Ordinary dispatches use only the
// |dispatch| prefix even though preparation always receives extended storage.
iree_status_t hrx_command_dispatch_initialize(
    hrx_executable_t executable, uint32_t export_ordinal,
    const hrx_dispatch_config_t* config, uint32_t flags,
    hrx_command_dispatch_extended_t* out_dispatch);

// Returns the exact queue features required by already translated dispatch
// flags. Requirements are accumulated by graphs without rescanning nodes.
static inline iree_hal_queue_feature_flags_t
hrx_command_dispatch_required_queue_features(iree_hal_dispatch_flags_t flags) {
  return iree_any_bit_set(flags, IREE_HAL_DISPATCH_FLAG_COOPERATIVE)
             ? IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH
             : IREE_HAL_QUEUE_FEATURE_FLAG_NONE;
}

typedef struct hrx_command_copy_t {
  // Common first member used by the recorder to select a typed payload.
  hrx_command_t command;
  // Nonzero when inline row/slice geometry follows this structure.
  uint8_t strided;
  // Already translated HAL copy flags; no truncation.
  iree_hal_copy_flags_t flags;
  // Resolved source HAL allocation.
  iree_hal_buffer_t* source_buffer;
  // Starting byte offset in the source allocation.
  iree_device_size_t source_offset;
  // Resolved destination HAL allocation.
  iree_hal_buffer_t* target_buffer;
  // Starting byte offset in the destination allocation.
  iree_device_size_t target_offset;
  // Contiguous copy length, or row width when strided.
  iree_device_size_t length;
} hrx_command_copy_t;

typedef struct hrx_command_copy_strided_t {
  // Ordinary copy prefix; length is the useful byte count in each row.
  hrx_command_copy_t copy;
  // Number of rows in each slice.
  iree_device_size_t row_count;
  // Number of slices.
  iree_device_size_t slice_count;
  // Source byte displacement between rows.
  iree_device_size_t source_row_stride;
  // Destination byte displacement between rows.
  iree_device_size_t target_row_stride;
  // Source byte displacement between slices, established at construction.
  iree_device_size_t source_slice_stride;
  // Destination byte displacement between slices, established at construction.
  iree_device_size_t target_slice_stride;
} hrx_command_copy_strided_t;

typedef struct hrx_command_fill_t {
  // Common first member used by the recorder to select a typed payload.
  hrx_command_t command;
  // Size of the pattern in bytes, validated at construction.
  uint8_t pattern_size;
  // Number of inline strides: zero for linear, one for rows, two for slices.
  uint8_t stride_count;
  // Repeated pattern value.
  uint32_t pattern;
  // Already translated HAL fill flags; no truncation.
  iree_hal_fill_flags_t flags;
  // Destination origin and linear byte length, or row width when strided.
  iree_hal_buffer_ref_t target;
} hrx_command_fill_t;

typedef struct hrx_command_fill_rows_t {
  // Ordinary fill prefix; target.length is the useful byte count in each row.
  hrx_command_fill_t fill;
  // Number of rows in each slice.
  iree_device_size_t row_count;
  // Destination byte displacement between rows.
  iree_device_size_t target_row_stride;
} hrx_command_fill_rows_t;

typedef struct hrx_command_fill_slices_t {
  // Row geometry shared with a two-dimensional fill.
  hrx_command_fill_rows_t rows;
  // Number of slices.
  iree_device_size_t slice_count;
  // Destination byte displacement between slices.
  iree_device_size_t target_slice_stride;
} hrx_command_fill_slices_t;

// One ordered batch with the same execution-stage policy as its producer.
typedef struct hrx_command_atomic_batch_t {
  // Common first member used by the recorder to select this payload.
  hrx_command_t command;
  // Number of resolved entries in |operations|.
  iree_host_size_t operation_count;
  // Borrowed validated operations kept live by the recording producer.
  hrx_resolved_atomic_operation_t* operations;
  // Operations preceding the first atomic in this batch.
  iree_hal_execution_stage_t source_stage;
  // Operations ordered after each atomic in this batch.
  iree_hal_execution_stage_t target_stage;
} hrx_command_atomic_batch_t;

// Constructs HAL geometry from a resolved dispatch. Only producers with inline
// extended storage set extended_geometry; ordinary native dispatches do not
// reserve it.
iree_hal_dispatch_config_t hrx_command_dispatch_config(
    const hrx_command_dispatch_t* dispatch);

// Records a validated atomic batch. The first operation uses |source_stage|;
// subsequent entries follow the preceding atomic operation. Empty batches are
// harmless. Validation and queue admission belong to the caller.
iree_status_t hrx_command_record_atomics(
    iree_hal_command_buffer_t* command_buffer, iree_host_size_t operation_count,
    const hrx_resolved_atomic_operation_t* operations,
    iree_hal_execution_stage_t source_stage,
    iree_hal_execution_stage_t target_stage);

// Per-schedule-node indirect kernarg slot within binding-table slot 0.
// When |byte_length| is nonzero, dispatch recording binds slot 0 at |offset|
// with IREE_HAL_DISPATCH_FLAG_DYNAMIC_INDIRECT_ARGUMENTS instead of baking
// direct constant bytes into the command buffer.
typedef struct hrx_graph_kernarg_slot_t {
  // Byte offset within binding-table slot 0.
  uint32_t offset;
  // Byte length of the native indirect argument block, or 0 for direct args.
  uint32_t byte_length;
} hrx_graph_kernarg_slot_t;

// Records one scheduled workstream as a complete command buffer. The source
// table contains resolved commands for recordable nodes and opaque frontend
// payloads otherwise. System-scope entry/exit barriers publish payloads across
// queue submissions and host nodes; analyzed dependencies within the partition
// use device scope for the partition's retained command classes. Recording
// begins and ends here, including the debug group.
iree_status_t hrx_graph_record_partition(
    const hrx_graph_schedule_t* schedule,
    const hrx_graph_partition_t* partition, uint8_t stream_index,
    iree_hal_command_buffer_t* command_buffer);

// Variant of hrx_graph_record_partition accepting an optional per-node table of
// indirect kernarg slots indexed by schedule node index.
iree_status_t hrx_graph_record_partition_with_kernargs(
    const hrx_graph_schedule_t* schedule,
    const hrx_graph_partition_t* partition, uint8_t stream_index,
    const hrx_graph_kernarg_slot_t* kernarg_slots,
    iree_hal_command_buffer_t* command_buffer);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LIBHRX_SRC_LIBHRX_COMMAND_RECORDING_H_
