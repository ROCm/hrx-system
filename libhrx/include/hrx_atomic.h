// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef HRX_ATOMIC_H_
#define HRX_ATOMIC_H_

#include "hrx_base.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hrx_buffer_s* hrx_buffer_t;
typedef struct hrx_queue_s* hrx_queue_t;
typedef struct hrx_stream_s* hrx_stream_t;
typedef struct hrx_graph_s* hrx_graph_t;
typedef struct hrx_graph_node_s* hrx_graph_node_t;

// Width in bits of one atomic memory cell.
typedef uint8_t hrx_atomic_width_t;
#define HRX_ATOMIC_WIDTH_32 32u
#define HRX_ATOMIC_WIDTH_64 64u

// Predicate that completes an atomic wait.
typedef uint8_t hrx_atomic_wait_condition_t;
// Completes when (observed value & mask) == value.
#define HRX_ATOMIC_WAIT_CONDITION_EQUAL 0u
// Completes when (observed value & mask) != value.
#define HRX_ATOMIC_WAIT_CONDITION_NOT_EQUAL 1u
// Completes when (observed value & mask) >= value using unsigned comparison.
#define HRX_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL 2u

// Read-modify-write operation applied to one atomic memory cell.
typedef uint8_t hrx_atomic_rmw_operation_t;
#define HRX_ATOMIC_RMW_OPERATION_ADD 0u
#define HRX_ATOMIC_RMW_OPERATION_SUBTRACT 1u
#define HRX_ATOMIC_RMW_OPERATION_AND 2u
#define HRX_ATOMIC_RMW_OPERATION_OR 3u
#define HRX_ATOMIC_RMW_OPERATION_XOR 4u

// Operations supported in one width and coherence-domain capability cell.
typedef uint32_t hrx_atomic_operation_flags_t;
#define HRX_ATOMIC_OPERATION_FLAG_NONE 0u
#define HRX_ATOMIC_OPERATION_FLAG_WAIT (1u << 0)
#define HRX_ATOMIC_OPERATION_FLAG_STORE (1u << 1)
#define HRX_ATOMIC_OPERATION_FLAG_RMW_ADD (1u << 2)
#define HRX_ATOMIC_OPERATION_FLAG_RMW_SUBTRACT (1u << 3)
#define HRX_ATOMIC_OPERATION_FLAG_RMW_AND (1u << 4)
#define HRX_ATOMIC_OPERATION_FLAG_RMW_OR (1u << 5)
#define HRX_ATOMIC_OPERATION_FLAG_RMW_XOR (1u << 6)

typedef struct hrx_atomic_operation_capabilities_t {
  // Operations on 32-bit values in the device coherence domain.
  hrx_atomic_operation_flags_t device_scope_32;
  // Operations on 64-bit values in the device coherence domain.
  hrx_atomic_operation_flags_t device_scope_64;
  // Operations on 32-bit values in the system coherence domain.
  hrx_atomic_operation_flags_t system_scope_32;
  // Operations on 64-bit values in the system coherence domain.
  hrx_atomic_operation_flags_t system_scope_64;
} hrx_atomic_operation_capabilities_t;

// Wait predicates supported in one width and coherence-domain capability cell.
typedef uint32_t hrx_atomic_wait_condition_flags_t;
#define HRX_ATOMIC_WAIT_CONDITION_FLAG_NONE 0u
#define HRX_ATOMIC_WAIT_CONDITION_FLAG_EQUAL (1u << 0)
#define HRX_ATOMIC_WAIT_CONDITION_FLAG_NOT_EQUAL (1u << 1)
#define HRX_ATOMIC_WAIT_CONDITION_FLAG_UNSIGNED_GREATER_EQUAL (1u << 2)

typedef struct hrx_atomic_wait_condition_capabilities_t {
  // Wait predicates on 32-bit values in the device coherence domain.
  hrx_atomic_wait_condition_flags_t device_scope_32;
  // Wait predicates on 64-bit values in the device coherence domain.
  hrx_atomic_wait_condition_flags_t device_scope_64;
  // Wait predicates on 32-bit values in the system coherence domain.
  hrx_atomic_wait_condition_flags_t system_scope_32;
  // Wait predicates on 64-bit values in the system coherence domain.
  hrx_atomic_wait_condition_flags_t system_scope_64;
} hrx_atomic_wait_condition_capabilities_t;

typedef struct hrx_atomic_capabilities_t {
  // Supported atomic operations by width and coherence domain.
  hrx_atomic_operation_capabilities_t operations;
  // Supported wait predicates by width and coherence domain.
  hrx_atomic_wait_condition_capabilities_t wait_conditions;
} hrx_atomic_capabilities_t;

// Minimum ordering, visibility, and execution requirements for an atomic
// operation. To pass data between queues, publish it with a RELEASE store
// and consume it after an ACQUIRE wait that observes that store.
typedef uint32_t hrx_atomic_flags_t;
// Requests relaxed device-scope access. Observing the value alone gives no
// ordering guarantee for ordinary reads or writes on another queue.
#define HRX_ATOMIC_FLAG_NONE 0u
// Makes writes published by the observed release visible to later commands.
// Has no effect on stores.
#define HRX_ATOMIC_FLAG_ACQUIRE (1u << 0)
// Publishes preceding writes before making the modification visible.
// Has no effect on waits.
#define HRX_ATOMIC_FLAG_RELEASE (1u << 1)
// Extends the access from the device to the system coherence domain.
#define HRX_ATOMIC_FLAG_SYSTEM_SCOPE (1u << 2)
// Requires an implementation that does not occupy compute resources. A wait
// can still occupy its command queue and block work queued behind it.
#define HRX_ATOMIC_FLAG_ZERO_COMPUTE (1u << 3)

// Semantic operation represented by one batch entry.
typedef uint8_t hrx_atomic_operation_kind_t;
#define HRX_ATOMIC_OPERATION_WAIT 0u
#define HRX_ATOMIC_OPERATION_STORE 1u
#define HRX_ATOMIC_OPERATION_RMW 2u

// One semantic atomic operation. Values and masks for 32-bit operations must
// have zero upper bits. The target cell must be naturally aligned and remain
// live through completion of the stream or graph launch that consumes it.
typedef struct hrx_atomic_operation_t {
  // Operation performed by this entry.
  hrx_atomic_operation_kind_t kind;
  // Width of the target cell and operation values.
  hrx_atomic_width_t width;
  // Ordering, coherence-domain, and execution requirements.
  hrx_atomic_flags_t flags;
  // Target buffer retained by graphs and borrowed by immediate stream calls.
  hrx_buffer_t target;
  // Byte offset of the target cell within |target|.
  size_t target_offset;
  // Parameters selected by |kind|.
  union {
    struct {
      // Unsigned value compared against the masked target value.
      uint64_t value;
      // Mask applied to the target value before comparison.
      uint64_t mask;
      // Predicate that completes the wait.
      hrx_atomic_wait_condition_t condition;
    } wait;
    struct {
      // Unsigned value stored to the target cell.
      uint64_t value;
    } store;
    struct {
      // Unsigned right-hand operand applied to the target cell.
      uint64_t operand;
      // Read-modify-write operation to perform.
      hrx_atomic_rmw_operation_t operation;
    } rmw;
  } params;
} hrx_atomic_operation_t;

// Returns effective capabilities for this exact queue. Wait support is omitted
// when HRX cannot acquire a distinct queue with matching immutable properties.
// NULL returns zero capabilities. The result describes immutable support, not
// currently available queue capacity.
HRX_API hrx_atomic_capabilities_t
hrx_queue_query_atomic_capabilities(hrx_queue_t queue);

// Returns the subset implemented without occupying compute resources, with the
// same exact-queue wait filtering as hrx_queue_query_atomic_capabilities().
HRX_API hrx_atomic_capabilities_t
hrx_queue_query_zero_compute_atomic_capabilities(hrx_queue_t queue);

// Submits one nonempty ordered batch after prior stream work. A scalar
// operation uses a direct queue command; a larger batch uses one retained
// command buffer. Every descriptor is validated before pending stream work is
// submitted. Calls mutate the stream and require external synchronization with
// other stream use.
HRX_API hrx_status_t
hrx_stream_atomic_batch(hrx_stream_t stream, size_t operation_count,
                        const hrx_atomic_operation_t* operations);

typedef struct hrx_graph_atomic_batch_node_attrs_t {
  // Nonempty semantic operation array copied when the node is added.
  const hrx_atomic_operation_t* operations;
  // Number of entries in |operations|.
  size_t operation_count;
} hrx_graph_atomic_batch_node_attrs_t;

// Adds one ordered atomic batch. The graph retains every target buffer and
// resolves queue-family capabilities during instantiation. A contained wait
// requires an independent exact queue when the graph is launched.
HRX_API hrx_status_t hrx_graph_add_atomic_batch_node(
    hrx_graph_t graph, const hrx_graph_node_t* deps, size_t dep_count,
    const hrx_graph_atomic_batch_node_attrs_t* attrs,
    hrx_graph_node_t* out_node);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // HRX_ATOMIC_H_
