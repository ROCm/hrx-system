// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Native DMA descriptor geometry and finite task programs.

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PIPELINE_DMA_PLAN_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PIPELINE_DMA_PLAN_H_

#include "iree/base/internal/arena.h"
#include "loom/analysis/storage_geometry.h"
#include "loom/target/arch/amd/xdna/array/registers.h"

#ifdef __cplusplus
extern "C" {
#endif

// Register layout of one on-chip DMA module. Compute data memory and SRAM
// retain the same channel ownership protocol with different wire encodings.
typedef struct loom_aie2p_native_memory_layout_t {
  // First descriptor register, used to publish a complete image.
  loom_xdna_register_field_id_t descriptor_base;
  // Number of descriptor words implemented by this module.
  uint8_t descriptor_word_count;
  // Word containing the DMA buffer address.
  uint8_t address_word;
  // DMA buffer-address field.
  loom_xdna_register_field_id_t address;
  // Word containing the iteration state.
  uint8_t iteration_word;
  // Iteration step, wrap, and current-position fields.
  struct {
    // Address-generator increment between records.
    loom_xdna_register_field_id_t step;
    // Number of physical ring slots minus one.
    loom_xdna_register_field_id_t wrap;
    // Current ring slot reset at invocation boundaries.
    loom_xdna_register_field_id_t current;
  } iteration;
  // Word and fields linking descriptors within one finite DMA task.
  struct {
    // Word containing both chain fields.
    uint8_t word;
    // Next descriptor ordinal.
    loom_xdna_register_field_id_t next;
    // The current task continues at the next descriptor.
    loom_xdna_register_field_id_t enable;
  } chain;
  // Word and fields selecting the on-die payload packet class.
  struct {
    // Word containing packet framing fields.
    uint8_t word;
    // Packet identity consumed by stream-switch filters.
    loom_xdna_register_field_id_t id;
    // Emit one header and packet boundary for this descriptor.
    loom_xdna_register_field_id_t enable;
  } packet;
  // Word containing lock actions and descriptor validity.
  uint8_t lock_word;
  // Lock action and validity fields.
  struct {
    // Semaphore acquired before movement.
    loom_xdna_register_field_id_t acquire_id;
    // Credit count consumed by admission.
    loom_xdna_register_field_id_t acquire_value;
    // Descriptor has an admission action.
    loom_xdna_register_field_id_t acquire_enable;
    // Semaphore released after movement.
    loom_xdna_register_field_id_t release_id;
    // Credit count published by completion.
    loom_xdna_register_field_id_t release_value;
    // Descriptor is executable.
    loom_xdna_register_field_id_t valid;
  } locks;
  // Hardware semaphore initialization and observation register.
  loom_xdna_register_field_id_t lock_value;
  // Local SRAM bank's DMA address window; zero for compute data memory.
  uint32_t local_address_base;
  // Local SRAM bank's DMA lock-selector window; zero for compute memory.
  uint16_t local_lock_base;
  // Direction-indexed DMA control and task publication fields.
  struct {
    // Channel reset control.
    loom_xdna_register_field_id_t reset;
    // Packet identity receiving task completion tokens.
    loom_xdna_register_field_id_t controller;
    // Task head descriptor ordinal.
    loom_xdna_register_field_id_t start;
    // Task execution count minus one.
    loom_xdna_register_field_id_t repeat;
    // Request a completion token after the entire queued task retires.
    loom_xdna_register_field_id_t token;
    // Completion-poll fields: queue size, running, and four stall flags.
    loom_xdna_register_field_id_t status[6];
  } directions[2];
} loom_aie2p_native_memory_layout_t;

// Immutable on-chip descriptor layouts used by admission and emission.
extern const loom_aie2p_native_memory_layout_t loom_aie2p_compute_memory;
extern const loom_aie2p_native_memory_layout_t loom_aie2p_sram_memory;

typedef struct loom_aie2p_native_queue_status_t {
  // Tile-relative byte offset of the selected DMA channel status register.
  uint32_t offset;
  // Pending queue, running task, and stalled-task bits that must all clear.
  uint32_t pending_mask;
} loom_aie2p_native_queue_status_t;

// Shares the complete retirement condition between configuration and resident
// workers. Payload arrival alone does not cover trailing descriptor updates.
loom_aie2p_native_queue_status_t loom_aie2p_native_queue_status(
    const loom_aie2p_native_memory_layout_t* layout, uint16_t engine,
    loom_xdna_dma_direction_t direction);

// Initializes a linear DMA descriptor's length, validity, and shim bus policy.
// The caller supplies zeroed words and an already admitted byte range.
void loom_aie2p_native_encode_linear_descriptor(
    const loom_xdna_dma_facts_t* dma, loom_xdna_tile_kind_t kind,
    uint32_t byte_length, uint32_t words[8]);

// Immutable descriptor images and startup tasks for one DMA endpoint.
typedef struct loom_aie2p_native_dma_sequence_t {
  // First descriptor in the contiguous allocation owned by this sequence.
  uint16_t descriptor;
  // Number of descriptors, including a separate prefix for a partial rotation.
  uint16_t descriptor_count;
  // Number of autonomous start tasks, bounded by the hardware queue depth.
  uint8_t task_count;
  // Next logical slot after all tasks, relative to a start at slot zero.
  uint32_t terminal_slot;
  // The single iterating descriptor ends away from the initial ring slot.
  bool rewind_iteration;
  // Arena-owned complete descriptor images in physical ordinal order.
  uint32_t (*words)[8];
  // Arena-owned encoded task words in FIFO publication order.
  uint32_t* tasks;
} loom_aie2p_native_dma_sequence_t;

// Encodes an endpoint's retained geometry, excluding its address and locks.
// Returns false with a static reason when hardware fields cannot express it.
// The caller supplies zero-initialized words and admitted record dimensions.
bool loom_aie2p_native_encode_descriptor(
    const loom_xdna_array_family_t* family,
    const loom_storage_geometry_t* geometry, const loom_xdna_dma_facts_t* dma,
    uint32_t record_bytes, uint32_t record_count, loom_xdna_tile_kind_t kind,
    uint32_t* words, iree_string_view_t* reason);

// Extends an external record's geometry with a regularly spaced outer axis.
bool loom_aie2p_native_prepend_records(loom_storage_geometry_t* sequence,
                                       uint32_t count, uint32_t byte_stride);

// Programs an admitted per-descriptor iterator. A fixed origin has no step.
uint32_t loom_aie2p_native_shim_iterator(uint32_t period, uint32_t word_stride);

// Writes the queued tasks for a finite number of executions starting at the
// same descriptor. The caller reserves ceil(cycles / repeat_limit) tasks.
uint32_t loom_aie2p_native_repeat_tasks(
    const loom_aie2p_native_memory_layout_t* layout,
    loom_xdna_dma_direction_t direction, uint32_t repeat_limit,
    uint32_t descriptor, uint32_t cycles, uint32_t* tasks);

// Coalesces an immutable external sequence where native geometry permits it;
// otherwise retains fixed-address repetition or the short address iterator.
// The caller has established transport ownership and completion.
// The address period divides record_count. Repeated periods must fit the
// descriptor's transfer dimensions without an independent iterator cursor.
// The caller supplies zero-initialized words and DMA-aligned record strides.
bool loom_aie2p_native_encode_shim_sequence(
    const loom_xdna_array_family_t* family,
    const loom_storage_geometry_t* record, const loom_xdna_dma_facts_t* dma,
    uint32_t record_bytes, uint32_t byte_stride, uint32_t record_count,
    uint32_t period, uint32_t words[8], uint32_t* out_repetitions);

// Builds a finite program within the caller's available descriptor bank. All
// tasks fit the hardware queue before any completion wait. The layout is NULL
// for shim descriptors, whose external address is bound during invocation.
// Record capacity, alignment, and rotating stride have passed DMA admission.
// Capacity one always uses a fixed address; its logical stride is not encoded.
// credit_interval is one for record credits, one complete retained ring
// rotation, or the complete finite sequence. Admission is on the interval's
// first record and reclamation on its last. Retained intervals contain whole
// ring rotations. A finite lifetime uses separately queued first/last turns
// around lock-free repeated turns, keeping replay counts out of semaphores.
// On success the caller owns the retained arena storage and commits the exact
// descriptor count. Unrepresentable programs return a static rejection reason.
iree_status_t loom_aie2p_native_build_sequence(
    const loom_xdna_dma_facts_t* dma,
    const loom_aie2p_native_memory_layout_t* layout, uint16_t first_descriptor,
    uint16_t available_descriptors, loom_xdna_dma_direction_t direction,
    uint32_t repetitions, uint32_t capacity, uint32_t byte_offset,
    uint32_t byte_stride, uint32_t credit_interval,
    const uint32_t template_words[8], iree_arena_allocator_t* arena,
    loom_aie2p_native_dma_sequence_t* out_sequence,
    iree_string_view_t* out_reason, bool* out_valid);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PIPELINE_DMA_PLAN_H_
