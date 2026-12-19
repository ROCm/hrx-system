// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PIPELINE_CHANNEL_STATE_H_
#define LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PIPELINE_CHANNEL_STATE_H_

#include "loom/target/arch/amd/xdna/aie2p/pipeline/native.h"

#ifdef __cplusplus
extern "C" {
#endif

// Accumulates the previous worker's exact read/write counts before either
// representative cursor is replaced. Inventory order groups all workers of a
// construction, whose equal totals prove balance at any runtime multiplicity.
// Multiple admission sites within one worker contribute its total only once.
void loom_aie2p_native_begin_cursor_owner(
    loom_aie2p_native_channel_t* channel,
    const loom_pipeline_invocations_t* invocations, uint32_t worker);

// Finalizes the last construction's credit balance after all workers are bound.
void loom_aie2p_native_finish_cursor_owners(
    loom_aie2p_native_channel_t* channel);

// Accumulates core admission bounds and ownership for one read/write cursor.
// Imported channels preserve their position beyond the current worker call.
// site_exact describes this site's count on worker return. Every site must
// be exact before the endpoint's unsaturated bound can prove completion.
void loom_aie2p_native_cursor_bind(loom_aie2p_native_cursor_t* cursor,
                                   uint64_t capacity, uint32_t worker,
                                   uint64_t maximum_admissions, bool site_exact,
                                   bool imported);

// Whether one completed worker admits exactly count records on this cursor.
// Shared cursors retain only a representative worker's bound, so that bound
// cannot prove completion of the whole endpoint.
bool loom_aie2p_native_cursor_has_exact_admissions(
    const loom_aie2p_native_cursor_t* cursor, uint64_t count);

// An owner with exact admissions on return can signal progress during
// execution only if no unbounded loop can delay the next credit indefinitely.
static inline bool loom_aie2p_native_cursor_has_bounded_owner(
    const loom_pipeline_realization_t* realization,
    const loom_aie2p_native_cursor_t* cursor) {
  return realization->workers[cursor->worker].execution_counts.path !=
         LOOM_CFG_EXECUTION_PATH_UNBOUNDED;
}

// Returns the common capture when one admission site at either endpoint
// belongs to the same construction and executes once for each record.
const loom_pipeline_channel_repeat_t* loom_aie2p_native_channel_repeat(
    const loom_pipeline_realization_t* realization,
    const loom_aie2p_native_channel_t* channel);

// Whether the direct reader's completion retires every delivered record.
// Autonomous distribution has no independent completion anchor; its input DMA
// must be observed instead. Terminal, partial, and shared readers cannot prove
// completion of the whole endpoint.
bool loom_aie2p_native_cursor_has_read_completion(
    const loom_aie2p_native_context_t* context,
    const loom_aie2p_native_cursor_t* cursor, uint64_t count);

// Whether an advancing cursor requires construction-owned frame storage instead
// of worker-local SSA state. The representative worker has already been
// admitted.
bool loom_aie2p_native_cursor_persistent(
    const loom_pipeline_invocations_t* invocations, iree_host_size_t channel,
    const loom_aie2p_native_cursor_t* cursor);

// Packs only persistent instruction-owned cursors into each core's frame.
// Ordinary and collective cursor ownership is final before this selection.
// Every cell retains its channel construction lifetime across child calls.
iree_status_t loom_aie2p_native_select_cursor_frames(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization);

// A verified read/write capability selects protocol ownership independently of
// whether a transfer reads or writes the record's payload bytes.
const loom_aie2p_native_cursor_t* loom_aie2p_native_record_cursor(
    const loom_aie2p_native_channel_t* channel, loom_type_t capability);

// Initializes only frame-backed cells constructed by owner on this engine.
// Ancestor cells and worker-local SSA cursors remain outside this boundary.
iree_status_t loom_aie2p_native_initialize_cursors(
    loom_aie2p_native_context_t* context, loom_builder_t* builder,
    loom_value_id_t frame, iree_host_size_t engine,
    const loom_pipeline_invocation_t* owner);

// Finalizes descriptor activation after all sequence/framing selection.
// Consumes retained physical ranges and their variants, without revisiting
// source IR.
iree_status_t loom_aie2p_native_finalize_endpoints(
    loom_aie2p_native_context_t* context);

// Descriptor state restored at construction, independently of the child visits
// that submit work using that descriptor.
typedef struct loom_aie2p_native_endpoint_initialization_t {
  // Next distinct endpoint initialized by this construction on this engine.
  struct loom_aie2p_native_endpoint_initialization_t* next;
  // Selected geometry/iterator, already retired before owner reentry.
  const loom_aie2p_native_distribution_endpoint_t* endpoint;
} loom_aie2p_native_endpoint_initialization_t;

typedef struct loom_aie2p_native_endpoint_initialization_scope_t {
  // Admitted restoration controllers, which can belong to a concurrent parent.
  const loom_pipeline_participants_t* controllers;
  // Descriptor lists in compact controller order, allocated after selection.
  loom_aie2p_native_endpoint_initialization_t** engines;
} loom_aie2p_native_endpoint_initialization_scope_t;

// Binds unique native endpoint state to its channel's constructing owner.
// Existing distribution controller selection and retirement precede this
// step. It consumes retained geometry and ownership, without source traversal.
iree_status_t loom_aie2p_native_select_initializers(
    loom_aie2p_native_context_t* context,
    const loom_pipeline_realization_t* realization, bool* out_valid);

// Initializes this engine's selected descriptors at construction entry. Task
// publication remains at the transferring child's entry, which may repeat while
// the constructing owner and its hardware iterator stay live.
iree_status_t loom_aie2p_native_initialize_endpoints(
    loom_aie2p_native_context_t* context, loom_builder_t* builder,
    iree_host_size_t engine, const loom_pipeline_invocation_t* invocation);

// Forms the selected scalar cell in its owning engine's private frame. The
// channel cursor retains its identity across child calls. Ordinary private
// storage promotion carries the cell through the resulting control graph.
iree_status_t loom_aie2p_native_cursor_view(
    loom_builder_t* builder, loom_value_id_t frame,
    const loom_aie2p_native_cursor_t* cursor, loom_value_id_t* out_view);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_AMD_XDNA_AIE2P_PIPELINE_CHANNEL_STATE_H_
