// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// View reference fact construction helpers.
//
// These helpers summarize view-producing ops into root identity, signed
// byte-base, byte-footprint, and alignment facts. They resolve layouts through
// encoding facts so direct `encoding.layout.*` values and composed
// `#encoding.storage` values share one interpretation path.

#ifndef LOOM_OPS_VIEW_REFERENCE_H_
#define LOOM_OPS_VIEW_REFERENCE_H_

#include "loom/ir/attribute.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Joins view facts across value selection and loop transport. A common byte
// origin retains relative coordinates. Distinct addresses rebase onto the
// selected view, which may still have a known allocation. Widening drops
// changing ranges independently of stable origin and footprint facts.
extern const loom_value_fact_domain_t loom_view_fact_domain;

// Refines one typed view with a source restrict association while preserving
// its physical root, byte coordinates, footprint, and storage properties.
// A zero association removes an active scope at its source boundary.
iree_status_t loom_view_reference_refine_restrict_access(
    loom_fact_context_t* context, loom_value_id_t source_value_id,
    loom_value_facts_t source_facts, loom_type_t source_type,
    loom_value_fact_restrict_access_t restrict_access, loom_value_facts_t* out);

// Refines the first byte of a view without changing its byte origin,
// displacement, or storage identity.
iree_status_t loom_view_reference_refine_alignment(
    loom_fact_context_t* context, loom_value_id_t source_value_id,
    loom_value_facts_t source_facts, loom_type_t source_type,
    uint64_t alignment, loom_value_facts_t* out);

// Constructs a fresh frame-owned root with the authored shape and layout.
// The physical footprint is unknown until the element representation and
// dimensions are known. Root identity and lifetime remain available then.
iree_status_t loom_view_reference_make_allocation(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t result, loom_type_t result_type, uint64_t minimum_alignment,
    loom_value_fact_memory_space_t memory_space, loom_value_facts_t* out);

// Summarizes an arbitrary record selected along a storage view's leading axis.
// The remaining axes describe one record. Selection preserves the allocation
// identity and memory space while its base ranges across every storage slot.
// These are spatial facts only: they establish neither record identity nor
// payload readiness, and imply no ordering between accesses to the storage.
iree_status_t loom_view_reference_make_record(loom_fact_context_t* context,
                                              const loom_module_t* module,
                                              loom_value_id_t storage_value_id,
                                              loom_value_facts_t storage_facts,
                                              loom_type_t storage_type,
                                              loom_value_facts_t* out);

// Constructs view-reference facts for `buffer.view`.
iree_status_t loom_view_reference_make_buffer_view(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t buffer_value_id, loom_value_facts_t buffer_facts,
    loom_value_facts_t byte_offset_facts, loom_type_t result_type,
    loom_value_facts_t* out);

// Constructs a typed view whose placement within its source buffer is opaque.
// Offsets are relative to the view's own root identity. Storage provenance and
// alias scope survive, but source-buffer alignment does not constrain the new
// origin, and no buffer SSA value directly materializes that origin.
iree_status_t loom_view_reference_make_unplaced_view(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t result_value_id, loom_value_facts_t buffer_facts,
    loom_type_t result_type, loom_value_facts_t* out);

// Returns the address alignment at the given coordinates from retained view
// and index facts. An element access requirement does not strengthen this
// proof. Missing address facts establish only byte alignment.
uint64_t loom_view_reference_indexed_alignment(
    const loom_value_fact_table_t* table, const loom_module_t* module,
    loom_value_id_t view, loom_attribute_t static_indices,
    loom_value_slice_t dynamic_indices);

// Constructs view-reference facts for `view.subview`.
// |result_address_layout| supplies the captured source mapping when the result
// view references the operation's physical-encoding co-result. NULL resolves
// the layout from |result_type| as usual.
iree_status_t loom_view_reference_make_subview(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t source_value_id, loom_value_facts_t source_facts,
    loom_attribute_t static_offsets, loom_value_slice_t dynamic_offsets,
    loom_type_t source_type, loom_type_t result_type,
    const loom_value_fact_address_layout_t* result_address_layout,
    loom_value_facts_t* out);

// Reinterprets view-reference facts with another view type while preserving
// storage identity and the byte origin. Used by view.refine and view.bitcast.
iree_status_t loom_view_reference_make_reinterpret(
    loom_fact_context_t* context, const loom_module_t* module,
    loom_value_id_t source_value_id, loom_value_facts_t source_facts,
    loom_type_t source_type, loom_type_t result_type, loom_value_facts_t* out);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_OPS_VIEW_REFERENCE_H_
