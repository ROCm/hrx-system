// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_EXPERIMENTAL_STREAMING_GRAPH_H_
#define IREE_EXPERIMENTAL_STREAMING_GRAPH_H_

#include "command_recording.h"
#include "common/graph_recording.h"
#include "common/host_callback.h"
#include "common/memory.h"
#include "common/stream.h"
#include "graph_analysis.h"
#include "hrx_runtime.h"
#include "iree/base/api.h"
#include "iree/base/internal/arena.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct iree_hal_streaming_context_t iree_hal_streaming_context_t;
typedef struct iree_hal_streaming_device_t iree_hal_streaming_device_t;
typedef struct iree_hal_streaming_event_t iree_hal_streaming_event_t;
typedef struct iree_hal_streaming_graph_t iree_hal_streaming_graph_t;
typedef struct iree_hal_streaming_graph_exec_t iree_hal_streaming_graph_exec_t;
typedef struct iree_hal_streaming_graph_node_t iree_hal_streaming_graph_node_t;
typedef struct iree_hal_streaming_module_t iree_hal_streaming_module_t;
typedef struct iree_hal_streaming_symbol_t iree_hal_streaming_symbol_t;

//===----------------------------------------------------------------------===//
// Graph types
//===----------------------------------------------------------------------===//

// Bit indicating the physical node is recordable in command buffers.
#define IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE (1u << 7)

// Physical node types. Public operation kinds use the same vocabulary.
enum iree_hal_streaming_graph_node_type_e {
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EMPTY = 0,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_KERNEL =
      1 | IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY =
      2 | IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMSET =
      3 | IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_HOST_CALL = 4,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_GRAPH = 5,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT = 6,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD = 7,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_ALLOC = 8,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEM_FREE = 9,
  IREE_HAL_STREAMING_GRAPH_NODE_TYPE_BATCH_MEM_OP =
      10 | IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE,
};
typedef uint8_t iree_hal_streaming_graph_node_type_t;

typedef enum iree_hal_streaming_graph_node_flag_bits_e {
  // Node is an internal implementation detail and is hidden from HIP queries.
  IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HIDDEN = 1u << 0,
  // Node is disabled in an executable graph and omitted from scheduling.
  IREE_HAL_STREAMING_GRAPH_NODE_FLAG_DISABLED = 1u << 1,
  // Temporary membership mark, cleared before dependency validation returns.
  IREE_HAL_STREAMING_GRAPH_NODE_FLAG_VALIDATING_DEPENDENCY = 1u << 2,
  // Added dependencies are reached through a lazily allocated membership index.
  IREE_HAL_STREAMING_GRAPH_NODE_FLAG_INDEXED_DEPENDENCIES = 1u << 3,
  // A visible copy executed by a host call. Its owned data begins with
  // the copy description followed by the callback's execution parameters.
  IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HOST_COPY = 1u << 4,
} iree_hal_streaming_graph_node_flag_bits_t;

// Returns true if the node type can be recorded into a command buffer.
// Nodes without this bit set will be queue operations.
static bool iree_hal_streaming_graph_node_is_recordable(
    iree_hal_streaming_graph_node_type_t type) {
  return (type & IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE) != 0;
}

// Graph node attribute structures.
typedef struct iree_hal_streaming_graph_kernel_node_attrs_t {
  // Resolved dispatch, including inline geometry reserved for parameter
  // updates.
  hrx_command_dispatch_extended_t command;
  // HIP kernel function address used for parameter query APIs.
  void* hip_function;
  // Native argument image size exposed through |hip_extra_storage|.
  size_t hip_argument_size;
  // Graph-owned HIP launch tokens reconstructed by parameter query APIs.
  void* hip_extra_storage[5];
  // Module retained to keep the executable and its metadata alive.
  iree_hal_streaming_module_t* module;
  // Edited nodes own their argument storage separately. Initial and cloned
  // nodes use trailing arena storage and leave this pointer NULL.
  uint8_t* owned_arguments;
  // Base pointer for the HIP kernel-node access policy window attribute.
  void* access_policy_window_base_ptr;
  // Byte length for the HIP kernel-node access policy window attribute.
  iree_device_size_t access_policy_window_num_bytes;
  // Cache-hit ratio for the HIP kernel-node access policy window attribute.
  float access_policy_window_hit_ratio;
  // Cache policy enum for access-policy hits.
  uint32_t access_policy_window_hit_property;
  // Cache policy enum for access-policy misses.
  uint32_t access_policy_window_miss_property;
  // Cooperative launch hint associated with the kernel node.
  int cooperative;
  // Priority hint associated with the kernel node.
  int priority;
} iree_hal_streaming_graph_kernel_node_attrs_t;

// Driver fields that differ from the runtime description. Origins, pitches,
// and extents are identical and both validated LODs are zero.
typedef struct iree_hal_streaming_graph_memcpy_driver_node_attrs_t {
  // True when these fields contain caller-visible HIP_MEMCPY3D metadata.
  bool valid;
  // HIP_MEMCPY3D source memory type value.
  int src_memory_type;
  // HIP_MEMCPY3D destination memory type value.
  int dst_memory_type;
  // HIP_MEMCPY3D source host pointer.
  const void* src_host;
  // HIP_MEMCPY3D source device pointer.
  iree_hal_streaming_deviceptr_t src_device;
  // HIP_MEMCPY3D source array handle.
  const void* src_array;
  // HIP_MEMCPY3D::srcHeight value.
  iree_device_size_t src_height;
  // HIP_MEMCPY3D destination host pointer.
  void* dst_host;
  // HIP_MEMCPY3D destination device pointer.
  iree_hal_streaming_deviceptr_t dst_device;
  // HIP_MEMCPY3D destination array handle.
  void* dst_array;
  // HIP_MEMCPY3D::dstHeight value.
  iree_device_size_t dst_height;
} iree_hal_streaming_graph_memcpy_driver_node_attrs_t;

typedef enum iree_hal_streaming_graph_staging_direction_e {
  IREE_HAL_STREAMING_GRAPH_STAGING_NONE = 0,
  IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD,
  IREE_HAL_STREAMING_GRAPH_STAGING_DOWNLOAD,
} iree_hal_streaming_graph_staging_direction_t;

// Describes a public transfer before either endpoint is replaced by compact
// staging. Device identities are borrowed from the graph or its peer owners.
typedef struct iree_hal_streaming_graph_copy_description_t {
  // Useful bytes and effective strides for the original operands.
  iree_hal_transfer_region_t region;
  // Device reading the source, or NULL for pageable and pinned host sources.
  const iree_hal_streaming_context_t* source_context;
  // Device writing the target, or NULL for pageable and pinned host targets.
  const iree_hal_streaming_context_t* target_context;
  // HIP destination pointer used for parameter query APIs.
  void* hip_dst;
  // HIP source pointer used for parameter query APIs.
  const void* hip_src;
  // HIP destination array handle used for parameter query APIs.
  void* hip_dst_array;
  // HIP source array handle used for parameter query APIs.
  const void* hip_src_array;
  // HIP destination x position in elements for arrays and bytes for pointers.
  iree_device_size_t hip_dst_position_x;
  // HIP destination y position in rows.
  iree_device_size_t hip_dst_position_y;
  // HIP destination z position in slices.
  iree_device_size_t hip_dst_position_z;
  // HIP source x position in elements for arrays and bytes for pointers.
  iree_device_size_t hip_src_position_x;
  // HIP source y position in rows.
  iree_device_size_t hip_src_position_y;
  // HIP source z position in slices.
  iree_device_size_t hip_src_position_z;
  // HIP destination pitch in bytes.
  iree_device_size_t hip_dst_pitch;
  // HIP source pitch in bytes.
  iree_device_size_t hip_src_pitch;
  // HIP destination x size in bytes.
  iree_device_size_t hip_dst_xsize;
  // HIP source x size in bytes.
  iree_device_size_t hip_src_xsize;
  // HIP destination y size in rows.
  iree_device_size_t hip_dst_ysize;
  // HIP source y size in rows.
  iree_device_size_t hip_src_ysize;
  // HIP extent width in elements for arrays and bytes for pointers.
  iree_device_size_t hip_extent_width;
  // Requested HIP direction, including Default when inferred at admission.
  int hip_kind;
  // HIP driver API metadata used for HIP_MEMCPY3D round-tripping.
  iree_hal_streaming_graph_memcpy_driver_node_attrs_t hip_driver;
} iree_hal_streaming_graph_copy_description_t;

typedef struct iree_hal_streaming_graph_memcpy_node_attrs_t {
  // Resolved endpoints and geometry in this node's fixed payload.
  hrx_command_copy_strided_t command;
  // Borrowed preparation node, possibly disabled after changing copy endpoints.
  iree_hal_streaming_graph_node_t* pre_callback;
  // Borrowed completion node, possibly disabled after changing copy endpoints.
  iree_hal_streaming_graph_node_t* post_callback;
  // Staging requirements recorded by templates and materialized by executable
  // snapshots. The staged HAL endpoint is null in a template.
  struct {
    // Upload stages the source; download stages the destination.
    iree_hal_streaming_graph_staging_direction_t direction;
    // Byte offset of the staging pointer within its helper's parameter data.
    iree_host_size_t parameter_offset;
  } staging;
  // Public operation retained independently of command lowering and staging.
  iree_hal_streaming_graph_copy_description_t description;
} iree_hal_streaming_graph_memcpy_node_attrs_t;

typedef struct iree_hal_streaming_graph_memset_node_attrs_t {
  // Resolved fill; target.length is the byte width and row_count is HIP height.
  hrx_command_fill_rows_t command;
  // HIP destination pointer used for parameter query APIs.
  void* hip_dst;
  // Original HIP pitch, preserving an implicit packed pitch of zero for
  // queries.
  iree_device_size_t hip_pitch;
} iree_hal_streaming_graph_memset_node_attrs_t;

typedef struct iree_hal_streaming_graph_host_call_node_attrs_t {
  // Borrowed public copy owning this hidden helper, or NULL for host nodes.
  iree_hal_streaming_graph_node_t* copy_node;
  // Application function or fallible compatibility operation.
  iree_hal_streaming_host_callback_t callback;
  // User data passed to the host callback function.
  void* user_data;
  // Bytes of graph-owned user data to copy into graph execs, or zero.
  iree_host_size_t user_data_size;
  // Retained owner of objects referenced by the parameter bytes, or NULL.
  // Captured by submitted callbacks through execution or cancellation.
  iree_hal_resource_t* resource;
} iree_hal_streaming_graph_host_call_node_attrs_t;

typedef struct iree_hal_streaming_graph_child_graph_node_attrs_t {
  // Child graph template owned by this node while the parent graph is alive.
  iree_hal_streaming_graph_t* graph;
} iree_hal_streaming_graph_child_graph_node_attrs_t;

typedef struct iree_hal_streaming_graph_event_node_attrs_t {
  // Event retained by an event record or wait graph node.
  iree_hal_streaming_event_t* event;
} iree_hal_streaming_graph_event_node_attrs_t;

typedef struct iree_hal_streaming_graph_mem_alloc_node_attrs_t {
  // HIP memory allocation node parameters captured at graph construction time.
  void* params;
  // Number of parameter bytes stored at |params|.
  iree_host_size_t params_size;
  // Device pointer allocated for this graph memory node.
  void* dptr;
  // Allocation size in bytes.
  iree_device_size_t bytesize;
  // Original allocation owner for a cloned node, borrowed through the retained
  // template chain. NULL means this node's graph owns the allocation.
  iree_hal_streaming_graph_t* allocation_owner;
  // Retained stable address and its independent physical allocation lifetime.
  struct iree_hal_streaming_graph_allocation_t* allocation;
} iree_hal_streaming_graph_mem_alloc_node_attrs_t;

typedef struct iree_hal_streaming_graph_mem_free_node_attrs_t {
  // Device pointer associated with the memory free node.
  void* dptr;
  // Retained address owner, including frees of allocations from another graph.
  struct iree_hal_streaming_graph_allocation_t* allocation;
} iree_hal_streaming_graph_mem_free_node_attrs_t;

typedef struct iree_hal_streaming_graph_batch_mem_op_node_attrs_t {
  // Queue-independent operations resolved when this graph is instantiated.
  hrx_command_atomic_batch_semantic_t command;
  // Opaque HIP batch memory operation node parameter bytes.
  void* params;
  // Number of parameter bytes currently valid at |params|.
  iree_host_size_t params_size;
  // Number of parameter bytes reserved at |params|.
  iree_host_size_t params_capacity;
  // Opaque HIP stream batch memory operation array bytes.
  void* param_array;
  // Number of operation array bytes currently valid at |param_array|.
  iree_host_size_t param_array_size;
  // Number of operation array bytes reserved at |param_array|.
  iree_host_size_t param_array_capacity;
  // Number of entries reserved in |command.operations|.
  iree_host_size_t operation_capacity;
} iree_hal_streaming_graph_batch_mem_op_node_attrs_t;

// Incoming dependency added after the destination node was constructed.
// The destination owns the list, so each record only stores its predecessor.
typedef struct iree_hal_streaming_graph_dependency_t {
  // Next added dependency of the same destination node.
  struct iree_hal_streaming_graph_dependency_t* next;
  // Borrowed predecessor owned by the same graph.
  iree_hal_streaming_graph_node_t* from;
} iree_hal_streaming_graph_dependency_t;

// Exact membership for a frequently mutated wide predecessor set. The list
// remains authoritative for enumeration; cloning does not copy this index.
// Removing the last predecessor releases the index, preserving pointer-based
// dependency-presence queries without a lookup through the index.
typedef struct iree_hal_streaming_graph_dependency_index_t {
  // Arena-owned added dependencies in their original enumeration order.
  iree_hal_streaming_graph_dependency_t* head;
  // Number of embedded and added predecessors represented in |slots|.
  iree_host_size_t count;
  // Power-of-two slot count, with at least one quarter of the slots empty.
  iree_host_size_t capacity;
  // Stable source indices plus one; zero terminates a linear-probe chain.
  // Node publication excludes UINT32_MAX, so every encoded identity is nonzero.
  uint32_t slots[];
} iree_hal_streaming_graph_dependency_index_t;

// Graph node structure.
// Memory layout:
// [iree_hal_streaming_graph_node_t]
// [node-kind payload]
// [dependencies array (initial dependency_count * sizeof(node*))]
// [padding to iree_max_align_t]
// [extra_data (e.g., packed kernel arguments)]
typedef struct iree_hal_streaming_graph_node_t {
  // Owning graph after publication, NULL after removal or construction
  // rollback. Node storage remains valid until that graph's arena is destroyed.
  iree_hal_streaming_graph_t* graph;
  // Type of the node indicating which attribute data is valid.
  iree_hal_streaming_graph_node_type_t type;
  // Flags controlling graph node visibility and behavior.
  uint8_t flags;
  // Immutable byte offset from this header to its dependency storage. Removing
  // edges changes the count but never moves the payload or the array.
  uint16_t dependency_offset;
  // Number of live embedded predecessors beginning at |dependency_offset|.
  uint32_t dependency_count;
  // INDEXED_DEPENDENCIES selects the index without enlarging the node header.
  union {
    // Arena-owned incoming dependencies attached after node construction.
    iree_hal_streaming_graph_dependency_t* additional_dependencies;
    // Host-allocated membership index containing the same incoming list.
    iree_hal_streaming_graph_dependency_index_t* dependency_index;
  };
  // Dense index used by graph analysis while the node is active.
  uint32_t node_index;
  // Stable source node index used to find original nodes in cloned graphs.
  uint32_t clone_source_node_index;
  // Process-unique identifier used for graph debug output.
  uint64_t debug_id;

  // Kind-specific attributes, embedded dependencies, and aligned argument data.
  // Each constructor reserves only its own payload and fixed update capacity.
  uint8_t data[];
} iree_hal_streaming_graph_node_t;

// Each kind reserves a fixed payload. These offsets fit in the header's two
// otherwise unused bytes and never change when embedded edges are removed.
static inline uint16_t iree_hal_streaming_graph_node_storage_size(
    iree_hal_streaming_graph_node_type_t type) {
  static const uint16_t sizes[] = {
      sizeof(iree_hal_streaming_graph_node_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_kernel_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_memcpy_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_memset_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_host_call_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_child_graph_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_event_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_event_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_mem_alloc_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_mem_free_node_attrs_t),
      sizeof(iree_hal_streaming_graph_node_t) +
          sizeof(iree_hal_streaming_graph_batch_mem_op_node_attrs_t),
  };
  return sizes[type & ~IREE_HAL_STREAMING_GRAPH_NODE_TYPE_RECORDABLE];
}

// Payload and dependency addresses remain stable through parameter and edge
// updates. A const header can still name mutable graph-owned storage; callers
// serialize graph mutation according to the graph's public access contract.
static inline iree_hal_streaming_graph_kernel_node_attrs_t*
iree_hal_streaming_graph_node_kernel(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_kernel_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_memcpy_node_attrs_t*
iree_hal_streaming_graph_node_memcpy(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_memcpy_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_memset_node_attrs_t*
iree_hal_streaming_graph_node_memset(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_memset_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_host_call_node_attrs_t*
iree_hal_streaming_graph_node_host(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_host_call_node_attrs_t*)node->data;
}

// Reports the requested operation even if it executes entirely on the host.
static inline enum iree_hal_streaming_graph_node_type_e
iree_hal_streaming_graph_node_kind(
    const iree_hal_streaming_graph_node_t* node) {
  return node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HOST_COPY
             ? IREE_HAL_STREAMING_GRAPH_NODE_TYPE_MEMCPY
             : (enum iree_hal_streaming_graph_node_type_e)node->type;
}

// The caller has established that the public operation is a copy.
static inline iree_hal_streaming_graph_copy_description_t*
iree_hal_streaming_graph_node_copy_description(
    const iree_hal_streaming_graph_node_t* node) {
  return node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_HOST_COPY
             ? (iree_hal_streaming_graph_copy_description_t*)
                   iree_hal_streaming_graph_node_host(node)
                       ->user_data
             : &iree_hal_streaming_graph_node_memcpy(node)->description;
}

static inline iree_hal_streaming_graph_child_graph_node_attrs_t*
iree_hal_streaming_graph_node_child_graph(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_child_graph_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_event_node_attrs_t*
iree_hal_streaming_graph_node_event(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_event_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_mem_alloc_node_attrs_t*
iree_hal_streaming_graph_node_mem_alloc(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_mem_alloc_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_mem_free_node_attrs_t*
iree_hal_streaming_graph_node_mem_free(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_mem_free_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_batch_mem_op_node_attrs_t*
iree_hal_streaming_graph_node_batch_mem_op(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_batch_mem_op_node_attrs_t*)node->data;
}

static inline iree_hal_streaming_graph_node_t**
iree_hal_streaming_graph_node_dependencies(
    const iree_hal_streaming_graph_node_t* node) {
  return (iree_hal_streaming_graph_node_t**)((uint8_t*)node +
                                             node->dependency_offset);
}

// Publication assigns the owner; removal and rollback clear it while leaving
// the handle's arena storage alive until graph destruction.
static inline bool iree_hal_streaming_graph_node_is_active_in_graph(
    const iree_hal_streaming_graph_t* graph,
    const iree_hal_streaming_graph_node_t* node) {
  return node && node->graph == graph;
}

static inline iree_hal_streaming_graph_dependency_t*
iree_hal_streaming_graph_additional_dependencies(
    const iree_hal_streaming_graph_node_t* node) {
  return node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_INDEXED_DEPENDENCIES
             ? node->dependency_index->head
             : node->additional_dependencies;
}

// Mutable head used by construction and removal, with graph access serialized.
static inline iree_hal_streaming_graph_dependency_t**
iree_hal_streaming_graph_additional_dependency_head(
    iree_hal_streaming_graph_node_t* node) {
  return node->flags & IREE_HAL_STREAMING_GRAPH_NODE_FLAG_INDEXED_DEPENDENCIES
             ? &node->dependency_index->head
             : &node->additional_dependencies;
}

// Validates an external predecessor array without retaining scratch or changing
// its order. Caller serialization also covers temporary predecessor flags.
iree_status_t iree_hal_streaming_graph_validate_dependencies(
    const iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count);

// Releases only the optional index, preserving the authoritative incoming list.
void iree_hal_streaming_graph_release_dependency_index(
    iree_hal_streaming_graph_node_t* node);

// Detaches every incoming and outgoing reference before retiring a known node.
void iree_hal_streaming_graph_remove_dependency_refs(
    iree_hal_streaming_graph_t* graph, iree_hal_streaming_graph_node_t* node);

// Validates all requested removals before publishing any topology changes.
iree_status_t iree_hal_streaming_graph_remove_dependencies(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** from_nodes,
    iree_hal_streaming_graph_node_t** to_nodes, iree_host_size_t count);

//===----------------------------------------------------------------------===//
// Graph management
//===----------------------------------------------------------------------===//

typedef enum iree_hal_streaming_graph_flag_bits_e {
  IREE_HAL_STREAMING_GRAPH_FLAG_NONE = 0ull,
} iree_hal_streaming_graph_flags_t;

typedef enum iree_hal_streaming_graph_instantiate_flag_bits_e {
  IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE = 0ull,
  IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 1ull << 0,
  IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_UPLOAD = 1ull << 1,
  IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH = 1ull << 2,
  IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY = 1ull << 3,
} iree_hal_streaming_graph_instantiate_flags_t;

typedef enum iree_hal_streaming_graph_exec_update_result_e {
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS = 0,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR = 1,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_TOPOLOGY_CHANGED = 2,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_NODE_TYPE_CHANGED = 3,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_FUNCTION_CHANGED = 4,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_PARAMETERS_CHANGED = 5,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_NOT_SUPPORTED = 6,
  IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_UNSUPPORTED_FUNCTION_CHANGE = 7,
} iree_hal_streaming_graph_exec_update_result_t;

typedef enum iree_hal_streaming_graph_exec_launch_result_e {
  IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS = 0,
  IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR = 1,
  IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_COOPERATIVE_TOO_LARGE = 2,
} iree_hal_streaming_graph_exec_launch_result_t;

// Synchronization: none (creates new graph).
iree_status_t iree_hal_streaming_graph_create(
    iree_hal_streaming_context_t* context,
    iree_hal_streaming_graph_flags_t flags, iree_allocator_t host_allocator,
    iree_hal_streaming_graph_t** out_graph);

typedef enum iree_hal_streaming_graph_clone_mode_e {
  // Independent public graph; direct allocation nodes cannot be cloned.
  IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE = 0,
  // Embedded child descriptions, including shared allocation-node addresses.
  // Transfer staging is materialized only when an executable is instantiated.
  IREE_HAL_STREAMING_GRAPH_CLONE_MODE_CHILD,
  // Private executable descriptions. Recursively copies node parameters and
  // retains the source graph's allocations without duplicating their contents.
  IREE_HAL_STREAMING_GRAPH_CLONE_MODE_EXECUTABLE,
} iree_hal_streaming_graph_clone_mode_t;

iree_status_t iree_hal_streaming_graph_clone(
    iree_hal_streaming_graph_t* source_graph,
    iree_hal_streaming_graph_clone_mode_t mode,
    iree_hal_streaming_graph_t** out_graph);

// Associates an already-created host helper with its copy in the same graph.
// Each copy has at most one preparation and one completion helper. The caller
// supplies the helper's dependency on the copy, or the copy's on the helper.
void iree_hal_streaming_graph_attach_copy_callback(
    iree_hal_streaming_graph_node_t* copy_node,
    iree_hal_streaming_graph_node_t* callback_node, bool after_copy);

// Synchronization: none (reference counting).
void iree_hal_streaming_graph_retain(iree_hal_streaming_graph_t* graph);
void iree_hal_streaming_graph_release(iree_hal_streaming_graph_t* graph);

// Ends the public template's ownership, including its embedded child copies.
// Executables may still be retaining the template for original node identities.
void iree_hal_streaming_graph_retire_template(
    iree_hal_streaming_graph_t* graph);

iree_host_size_t iree_hal_streaming_graph_size(
    iree_hal_streaming_graph_t* graph);

void iree_hal_streaming_graph_get_nodes(
    iree_hal_streaming_graph_t* graph, iree_host_size_t count,
    iree_hal_streaming_graph_node_t** nodes);

iree_status_t iree_hal_streaming_graph_add_empty_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    iree_hal_streaming_graph_node_t** out_node);

// Transfers the prepared allocation reference on success; failure leaves it
// with the caller. Parameter bytes already belong to the graph arena.
iree_status_t iree_hal_streaming_graph_add_mem_alloc_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    const iree_hal_streaming_graph_mem_alloc_node_attrs_t* attrs,
    iree_hal_streaming_graph_node_t** out_node);

// Transfers the prepared allocation reference on success; failure leaves it
// with the caller. Parameter bytes already belong to the graph arena.
iree_status_t iree_hal_streaming_graph_add_mem_free_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    const iree_hal_streaming_graph_mem_free_node_attrs_t* attrs,
    iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_add_kernel_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    iree_hal_streaming_graph_node_t** out_node);

// Captures the new parameters before modifying the node. On success the
// previous module and arguments transfer to |out_previous|, if supplied, so
// an executable edit can restore them when recompilation fails.
iree_status_t iree_hal_streaming_graph_set_kernel_node_params(
    iree_hal_streaming_graph_node_t* node, iree_hal_streaming_symbol_t* symbol,
    const iree_hal_streaming_dispatch_params_t* params,
    iree_hal_streaming_graph_kernel_node_attrs_t* out_previous);

// Releases either the superseded or the rejected kernel parameters.
void iree_hal_streaming_graph_release_kernel_params(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_kernel_node_attrs_t* attrs);

iree_status_t iree_hal_streaming_graph_add_copy_ptr_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, iree_hal_streaming_deviceptr_t dst,
    iree_hal_streaming_deviceptr_t src, iree_device_size_t size,
    iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_add_copy_buffer_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, iree_hal_streaming_buffer_ref_t dst_ref,
    iree_hal_streaming_buffer_ref_t src_ref, iree_device_size_t size,
    iree_hal_streaming_graph_node_t** out_node);

// Records a staged transfer of a validated local endpoint. Staging is described
// by direction and the byte offset of its pointer in the helper parameters.
// |preparation| is the upload helper, or NULL for a download.
iree_status_t iree_hal_streaming_graph_add_staged_copy_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    iree_hal_streaming_graph_node_t* preparation,
    iree_hal_streaming_graph_staging_direction_t direction,
    iree_hal_streaming_buffer_ref_t local_ref, iree_device_size_t size,
    iree_host_size_t parameter_offset,
    iree_hal_streaming_graph_node_t** out_node);

// Builds a row fill from an already validated target and byte geometry.
// Preserve the original address and pitch for frontend parameter queries.
iree_hal_streaming_graph_memset_node_attrs_t iree_hal_streaming_graph_make_fill(
    iree_hal_streaming_deviceptr_t dst, iree_hal_streaming_buffer_ref_t target,
    uint32_t pattern, uint8_t pattern_size, iree_device_size_t row_length,
    iree_device_size_t row_count, iree_device_size_t pitch);

iree_status_t iree_hal_streaming_graph_add_fill_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    const iree_hal_streaming_graph_memset_node_attrs_t* fill,
    iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_add_host_call_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void (*fn)(void*), void* user_data,
    iree_hal_streaming_graph_node_t** out_node);

// Adds an internal compatibility operation whose failure propagates through
// graph completion. Unlike application host functions, operations can fail due
// to allocation or transfer dependencies. Owned payloads set user_data_size on
// the returned node so cloning and instantiation preserve their storage.
iree_status_t iree_hal_streaming_graph_add_host_operation_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, iree_status_t (*operation)(void*),
    void* user_data, iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_add_event_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    iree_hal_streaming_graph_node_type_t type,
    iree_hal_streaming_event_t* event,
    iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_add_child_graph_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, iree_hal_streaming_graph_t* child_graph,
    iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_add_batch_mem_op_node(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, const void* params,
    iree_host_size_t params_size, const void* param_array,
    iree_host_size_t param_array_size, const hrx_atomic_operation_t* operations,
    iree_host_size_t operation_count,
    iree_hal_streaming_graph_node_t** out_node);

iree_status_t iree_hal_streaming_graph_set_batch_mem_op_node_params(
    iree_hal_streaming_graph_node_t* node, const void* params,
    iree_host_size_t params_size, const void* param_array,
    iree_host_size_t param_array_size, const hrx_atomic_operation_t* operations,
    iree_host_size_t operation_count);

// Removes an ordinary operation and its helpers. Allocation and free nodes
// remain with the template until its final owner releases it.
iree_status_t iree_hal_streaming_graph_destroy_node(
    iree_hal_streaming_graph_node_t* node);

// Synchronization: none (creates executable graph).
iree_status_t iree_hal_streaming_graph_instantiate(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_instantiate_flags_t flags,
    iree_hal_streaming_graph_exec_t** out_exec);

void iree_hal_streaming_graph_exec_retain(
    iree_hal_streaming_graph_exec_t* exec);
// Final release joins an accepted prefix left without a launch signal.
void iree_hal_streaming_graph_exec_release(
    iree_hal_streaming_graph_exec_t* exec);
bool iree_hal_streaming_graph_exec_try_retain_live(
    iree_hal_streaming_graph_exec_t* exec);

// Invalidates the handle, joins its accepted launches, and releases the
// handle's reference on success. Independent work and later stream operations
// are not joined. A failed wait leaves the handle live and its reference
// unchanged.
iree_status_t iree_hal_streaming_graph_exec_destroy_handle(
    iree_hal_streaming_graph_exec_t* exec);

// Synchronization: none (queries immutable instantiation flags).
iree_hal_streaming_graph_instantiate_flags_t
iree_hal_streaming_graph_exec_flags(iree_hal_streaming_graph_exec_t* exec);

// Synchronization: graph exec (updates instantiated event-node metadata).
iree_status_t iree_hal_streaming_graph_exec_set_event_node_event(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    iree_hal_streaming_graph_node_type_t type,
    iree_hal_streaming_event_t* event);

// Synchronization: graph exec (queries exec-local node enable state).
bool iree_hal_streaming_graph_exec_node_is_enabled(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node);

// Synchronization: graph exec (updates exec-local node enable state).
iree_status_t iree_hal_streaming_graph_exec_set_node_enabled(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node, bool enabled);

// Synchronization: stream (launches graph async on stream).
iree_status_t iree_hal_streaming_graph_exec_launch(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_graph_exec_launch_result_t* out_result);

// Synchronization: edits serialize; launches proceed during preparation.
iree_status_t iree_hal_streaming_graph_exec_update(
    iree_hal_streaming_graph_exec_t* exec, iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** out_error_node,
    iree_hal_streaming_graph_exec_update_result_t* out_result);

//===----------------------------------------------------------------------===//
// Stream capture
//===----------------------------------------------------------------------===//

// Synchronization: none (begins capture mode).
iree_status_t iree_hal_streaming_begin_capture(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_capture_mode_t mode);

iree_status_t iree_hal_streaming_begin_capture_to_graph(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, iree_hal_streaming_capture_mode_t mode);

// Synchronization: none (ends capture mode, creates graph).
iree_status_t iree_hal_streaming_end_capture(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_graph_t** out_graph);

// Synchronization: none (queries capture status).
iree_status_t iree_hal_streaming_capture_status(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_capture_status_t* out_status,
    unsigned long long* out_id);

// Synchronization: none (updates dependencies).
iree_status_t iree_hal_streaming_update_capture_dependencies(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count,
    iree_hal_streaming_capture_dependencies_mode_t mode);

//===----------------------------------------------------------------------===//
// Graph partitioning and instantiation
//===----------------------------------------------------------------------===//

// Chained block for growing arrays without reallocation.
typedef struct iree_hal_streaming_node_block_t {
  struct iree_hal_streaming_node_block_t* next;
  iree_host_size_t capacity;
  iree_host_size_t count;
  iree_hal_streaming_graph_node_t* nodes[];
} iree_hal_streaming_node_block_t;

// Temporary scheduling edge that augments the template's own dependencies.
typedef struct iree_hal_streaming_graph_edge_t {
  // Next edge in the scheduling augmentation list.
  struct iree_hal_streaming_graph_edge_t* next;
  // Borrowed predecessor that must complete first.
  iree_hal_streaming_graph_node_t* from;
  // Borrowed dependent that waits for the predecessor.
  iree_hal_streaming_graph_node_t* to;
} iree_hal_streaming_graph_edge_t;

typedef iree_status_t (*iree_hal_streaming_graph_user_object_retain_fn_t)(
    void* object, uint64_t count);
typedef void (*iree_hal_streaming_graph_user_object_release_fn_t)(
    void* object, uint64_t count);

typedef struct iree_hal_streaming_graph_user_object_ref_t {
  // Next retained user object in the graph-owned singly-linked list.
  struct iree_hal_streaming_graph_user_object_ref_t* next;
  // Opaque API object retained by this graph template.
  void* object;
  // Positive reference count. Releasing the last reference unlinks the entry.
  uint64_t count;
  // Callback used when cloning this graph template.
  iree_hal_streaming_graph_user_object_retain_fn_t retain;
  // Callback used when destroying this graph template or releasing references.
  iree_hal_streaming_graph_user_object_release_fn_t release;
} iree_hal_streaming_graph_user_object_ref_t;

// Records one logical operation into an active stream capture. The callback
// may add multiple graph nodes but must return the terminal node representing
// the operation. The stream capture transaction invalidates the capture if the
// callback fails after partially mutating the graph.
typedef iree_status_t (*iree_hal_streaming_capture_record_node_fn_t)(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count, void* user_data,
    iree_hal_streaming_graph_node_t** out_terminal_node);

// Lifecycle of the capture session currently mutating a graph. State changes
// are atomic so capture invalidation can race final publication without
// requiring an arbitrary stream mutex to be acquired before the graph mutex.
typedef enum iree_hal_streaming_graph_capture_state_e {
  IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INACTIVE = 0,
  IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_ACTIVE = 1,
  IREE_HAL_STREAMING_GRAPH_CAPTURE_STATE_INVALIDATED = 2,
} iree_hal_streaming_graph_capture_state_t;

// Graph structure (template).
typedef struct iree_hal_streaming_graph_t {
  iree_atomic_ref_count_t ref_count;

  // Serializes every capture-time graph mutation and frontier publication with
  // participant adoption and origin termination. Capture lock order is always
  // this mutex, then context->stream_list_mutex, then an individual stream
  // mutex. Graph references are released only after all three are dropped.
  iree_slim_mutex_t capture_mutex;
  iree_atomic_int32_t capture_state;
  unsigned long long capture_id;
  iree_hal_streaming_capture_mode_t capture_mode;
  uintptr_t capture_owner_thread_id;
  // Arena allocator for all graph allocations.
  iree_arena_allocator_t arena;
  iree_allocator_t arena_allocator;

  // Graph nodes stored in chained blocks.
  iree_hal_streaming_node_block_t* node_blocks;
  iree_hal_streaming_node_block_t* current_node_block;
  iree_host_size_t node_count;
  // Number of direct child graph nodes in this graph template.
  iree_host_size_t child_graph_node_count;
  // Process-unique identifier used for graph debug output and clone provenance.
  uint64_t debug_id;
  // Debug identifier of the graph this template was cloned from, or zero.
  uint64_t clone_source_graph_debug_id;
  // Next stable source ID assigned to graph nodes created in this template.
  uint32_t next_clone_source_node_index;

  // Total added dependencies in the nodes' incoming lists.
  iree_host_size_t additional_edge_count;

  // Retained source of an executable snapshot or allocation-bearing child.
  // Keeps allocation-node addresses, query payloads, and source handles alive.
  iree_hal_streaming_graph_t* template_graph;
  // True only for private descriptions with materialized transfer staging.
  bool is_executable_snapshot;
  // Number of host helpers attached to public copy operations.
  iree_host_size_t copy_helper_count;
  // Independent host objects retained by this graph. Operations own their
  // device resources separately so these releases can outlive native teardown.
  iree_hal_streaming_graph_user_object_ref_t* user_object_refs;
  // Last root launch preceding installation of this private snapshot.
  uint64_t installed_after_launch;
  // Optional frontend notification when the public handle expires. Clones
  // have independent handles.
  void (*destroy_callback)(iree_hal_streaming_graph_t* graph);

  // True when the graph directly contains memory allocation or free nodes.
  bool has_graph_memory_nodes;
  // Exclusive logical executable using this graph's direct allocations.
  // Protected by capture_mutex; rebuilds and children share one identity.
  struct {
    // Borrowed identity, NULL when no compiled version has a claim.
    iree_hal_streaming_graph_exec_t* executable;
    // Number of compiled versions holding this admission.
    iree_host_size_t count;
  } memory_admission;

  // Graph creation flags.
  uint32_t flags;
  // Streaming context that owns graph resources.
  iree_hal_streaming_context_t* context;

  // Host allocator used for graph object allocation.
  iree_allocator_t host_allocator;
} iree_hal_streaming_graph_t;

// Attempts to record one logical operation into |stream|'s active capture.
// Returns |*out_was_capturing| false without invoking |record_fn| when the
// stream is not capturing. Status validation, graph mutation, and frontier
// publication are serialized with capture termination.
iree_status_t iree_hal_streaming_capture_try_record_node(
    iree_hal_streaming_stream_t* stream,
    iree_hal_streaming_capture_record_node_fn_t record_fn, void* user_data,
    bool* out_was_capturing);

// Records a successful no-op when |stream| is actively capturing. The capture
// frontier is unchanged and no graph storage is allocated. Returns
// |*out_was_capturing| false when the stream is not capturing.
iree_status_t iree_hal_streaming_capture_try_record_noop(
    iree_hal_streaming_stream_t* stream, bool* out_was_capturing);

// Snapshots the active capture frontier into |event| in the same graph-wide
// transaction used by node recorders. Returns |*out_was_capturing| false when
// the stream is not capturing.
// An external record also adds an event-record node after that frontier and
// advances the stream to the new node in the same transaction.
iree_status_t iree_hal_streaming_capture_try_record_event(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_event_t* event,
    bool capture_external_record, bool* out_was_capturing);

// Invalidates the capture session containing |stream|. Returns the session
// status observed before invalidation, or NONE if origin termination had
// already claimed the session.
iree_hal_streaming_capture_status_t iree_hal_streaming_capture_invalidate(
    iree_hal_streaming_stream_t* stream);

// Invalidates exactly |capture_id| on |graph| and returns whether that session
// still existed before origin termination claimed final publication.
bool iree_hal_streaming_capture_graph_invalidate(
    iree_hal_streaming_graph_t* graph, unsigned long long capture_id);

// Joins |stream| to an active captured event frontier on |graph|. Participant
// adoption and dependency publication are one graph-wide transaction.
iree_status_t iree_hal_streaming_capture_join_graph(
    iree_hal_streaming_stream_t* stream, iree_hal_streaming_graph_t* graph,
    unsigned long long capture_id,
    iree_hal_streaming_graph_node_t** dependencies,
    iree_host_size_t dependency_count);

// Atomically detaches |stream| from any exact capture session and removes it
// from |context|'s stream registry. Returns true when the registry reference
// was removed. Lock order: graph/session -> context stream-list -> stream.
bool iree_hal_streaming_capture_unregister_stream(
    iree_hal_streaming_context_t* context, iree_hal_streaming_stream_t* stream);
// Creates private execution state. Children borrow their root's stable
// |execution_owner| identity; NULL starts a new independent executable.
iree_status_t iree_hal_streaming_graph_exec_create(
    iree_hal_streaming_context_t* context, iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_instantiate_flags_t flags,
    iree_hal_streaming_graph_exec_t* execution_owner,
    iree_allocator_t host_allocator,
    iree_hal_streaming_graph_exec_t** out_exec);

// Borrows a completed child's recording during parent compilation. The child
// is private and cannot be launched or edited until parent publication.
const iree_hal_streaming_graph_recording_t*
iree_hal_streaming_graph_exec_recording(
    const iree_hal_streaming_graph_exec_t* exec);

// Stack scratch for one serialized edit.
typedef struct iree_hal_streaming_graph_exec_edit_t {
  // Released after end_edit unlocks, so destruction can reenter the executable.
  iree_hal_streaming_graph_recording_t recording;
  // Editor reference to objects transferred to a pending launch, if any.
  iree_hal_resource_t* retired_objects;
} iree_hal_streaming_graph_exec_edit_t;

// Locks private descriptions without excluding launches of the installed
// recording. Returns NULL for an invalid source handle. Always call end_edit,
// including on NULL. Restore changed descriptions if rebuilding fails.
iree_hal_streaming_graph_node_t* iree_hal_streaming_graph_exec_lock_node(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    iree_hal_streaming_graph_exec_edit_t* out_edit);
void iree_hal_streaming_graph_exec_end_edit(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_exec_edit_t* edit);

// Requires the edit lock. Compiles outside launch serialization, publishes
// only on success, and leaves detached/rejected resources in edit for end_edit.
iree_status_t iree_hal_streaming_graph_exec_rebuild_locked(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_exec_edit_t* edit);

// Requires the edit lock. Applies a completed kernel-node parameter edit on
// |node| to |exec|: patches the mutable indirect kernarg slab in place when
// only kernel argument bytes changed, or enables mutable kernargs and defers a
// single rebuild to the next launch when structure or launch geometry changed.
iree_status_t iree_hal_streaming_graph_exec_update_kernel_node_locked(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    const hrx_command_dispatch_t* old_dispatch,
    iree_hal_dispatch_config_t old_config, bool old_cooperative);

// Replaces one executable's child description with a topology-compatible
// snapshot. The source template and prior launches retain their parameters.
iree_status_t iree_hal_streaming_graph_exec_set_child_graph(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node,
    iree_hal_streaming_graph_t* child_graph);

bool iree_hal_streaming_graph_exec_owns_node(
    iree_hal_streaming_graph_exec_t* exec,
    iree_hal_streaming_graph_node_t* node);

// Adds execution dependencies across complete copy operations, including their
// host preparation/completion helpers. The returned list contains only the
// augmentation edges allocated from |arena|; template edges remain in nodes.
iree_status_t iree_hal_streaming_graph_schedule_copy_dependencies(
    iree_hal_streaming_graph_t* graph, iree_arena_allocator_t* arena,
    iree_hal_streaming_graph_edge_t** out_edges);

// Normalizes frontend classification/dependencies for shared HRX analysis.
iree_status_t iree_hal_streaming_graph_schedule_nodes(
    iree_hal_streaming_node_block_t* node_blocks, iree_host_size_t node_count,
    const uint8_t* disabled_nodes, iree_host_size_t disabled_node_count,
    iree_hal_streaming_graph_edge_t* extra_edges, iree_arena_allocator_t* arena,
    hrx_graph_schedule_t* out_schedule);

// Checks whether |child_graph| may be the child graph of a node in
// |parent_graph|: the two must be distinct, must belong to the same context,
// and |child_graph| must not reach |parent_graph| through child nodes or
// retained allocation templates. Such edges would create recursive containment
// or a reference cycle when the child snapshot is published.
iree_status_t iree_hal_streaming_graph_validate_child_graph(
    iree_hal_streaming_graph_t* parent_graph,
    iree_hal_streaming_graph_t* child_graph);

// Adds dependencies between nodes in the graph.
// For each index i in [0, count), adds an edge from from_nodes[i] to
// to_nodes[i], meaning to_nodes[i] will wait for from_nodes[i] to complete.
iree_status_t iree_hal_streaming_graph_add_dependencies(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_node_t** from_nodes,
    iree_hal_streaming_graph_node_t** to_nodes, iree_host_size_t count);

// Prepares the staging endpoint and its helper parameter pointer. Templates
// retain the recipe and any frontend operands in |inout_resource|. Executable
// staging takes ownership of those operands on success, so one helper
// reference covers both the mapping and the operands through completion.
iree_status_t iree_hal_streaming_graph_prepare_copy_staging(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_memcpy_node_attrs_t* attrs,
    void* callback_parameters, iree_hal_resource_t** inout_resource);

// Rollback boundary for one append-only staged copy construction. Construction
// may append copy/host nodes, but cannot edit existing nodes or add
// additional edges.
typedef struct iree_hal_streaming_graph_copy_checkpoint_t {
  // Number of nodes preceding the copy and its helpers.
  iree_host_size_t node_count;
  // Number of attached helpers preceding construction.
  iree_host_size_t helper_count;
} iree_hal_streaming_graph_copy_checkpoint_t;

// Captures a construction boundary without allocating or retaining resources.
static inline iree_hal_streaming_graph_copy_checkpoint_t
iree_hal_streaming_graph_copy_checkpoint(
    const iree_hal_streaming_graph_t* graph) {
  return (iree_hal_streaming_graph_copy_checkpoint_t){
      .node_count = graph->node_count,
      .helper_count = graph->copy_helper_count,
  };
}

// Discards a rejected construction's topology and host parameter resources.
// No completion wait is needed; existing graph operations remain unchanged.
void iree_hal_streaming_graph_rollback_copy(
    iree_hal_streaming_graph_t* graph,
    iree_hal_streaming_graph_copy_checkpoint_t checkpoint);

#ifdef __cplusplus
}
#endif

#endif  // IREE_EXPERIMENTAL_STREAMING_GRAPH_H_
