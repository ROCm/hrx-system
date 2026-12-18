// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_CODEGEN_LOW_LOWER_SOURCE_MEMORY_H_
#define LOOM_CODEGEN_LOW_LOWER_SOURCE_MEMORY_H_

#include "loom/codegen/low/lower/lower.h"
#include "loom/codegen/low/source_memory_plan.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_lower_context_t loom_low_lower_context_t;
typedef struct loom_low_lower_source_memory_byte_offset_materializer_t
    loom_low_lower_source_memory_byte_offset_materializer_t;
typedef struct loom_low_lower_source_memory_builder_t
    loom_low_lower_source_memory_builder_t;

// Exact authored address-expression producer admitting strength reduction.
// Source observation owns the proof; selected target rules consume these facts
// without inspecting symbolic expressions or source producers again.
typedef struct loom_low_lower_source_memory_recurrence_t {
  // Source SSA result replaced by the recurrence, in its original units.
  loom_value_id_t producer_value_id;
  // Directly available increment, or INVALID when only a constant exists.
  // Exact source values remain available as a fallback when a target immediate
  // cannot encode |constant_stride|.
  loom_value_id_t stride_value_id;
  // Exact nonzero increment, or zero when the source value is dynamic.
  int64_t constant_stride;
} loom_low_lower_source_memory_recurrence_t;

// Canonical byte term whose loop-varying index is an induction value and whose
// remaining factors are invariant in that loop.
typedef struct loom_low_lower_source_memory_term_recurrence_t {
  // Function-local identity shared by equivalent canonical terms.
  iree_host_size_t term_identity;
  // Dynamic-term ordinal in the containing canonical access.
  uint8_t term_ordinal;
  // Whether every other canonical term is invariant in the containing loop.
  bool can_carry_complete_offset;
} loom_low_lower_source_memory_term_recurrence_t;

// Sparse recurrence families retained only for accesses with candidates.
typedef struct loom_low_lower_source_memory_recurrence_set_t {
  // Sole implicit canonical-term recurrence candidate when |has_term|.
  loom_low_lower_source_memory_term_recurrence_t term;
  // Number of populated authored-producer candidates.
  uint8_t producer_count;
  // True when |term| is populated.
  bool has_term;
  // Function-owned authored-producer recurrence candidates.
  loom_low_lower_source_memory_recurrence_t producers[];
} loom_low_lower_source_memory_recurrence_set_t;

// Memory evidence shared by the source record and selected rules. An
// allocation displaced by the target has its own access with the same source
// identity, effect proof and recurrence candidates.
typedef struct loom_low_lower_selected_source_memory_t {
  // Function-owned access relative to its logical or placed root.
  loom_low_source_memory_access_plan_t access;
  // Shared dynamic memory-effect proof, or NULL for static/unproved origins.
  const loom_low_lower_memory_origin_t* origin;
  // Function-local identity of a canonical byte sum used by an offset
  // recipe or a repeated address calculation. Zero for unshared addresses.
  iree_host_size_t dynamic_byte_offset_identity;
  // Sparse recurrence families established during observation, or NULL.
  const loom_low_lower_source_memory_recurrence_set_t* recurrences;
} loom_low_lower_selected_source_memory_t;

// Canonical source access retained by the shared preselection traversal.
typedef struct loom_low_lower_source_memory_record_t {
  // Operation whose logical memory origin is described by memory.
  const loom_op_t* source_op;
  // Next access in shared traversal order, or NULL at the end.
  struct loom_low_lower_source_memory_record_t* next;
  // Source-relative plan shared with rule selections at the same origin.
  loom_low_lower_selected_source_memory_t memory;
  // Source-level rejection preserved for target selection diagnostics.
  loom_low_source_memory_access_diagnostic_t diagnostic;
  // Complete target memory plan prepared after representation selection, or
  // empty when ordinary rule/callback selection owns the operation.
  loom_low_lower_plan_t prepared_plan;
  // Canonical terms defined outside the containing natural loop, including
  // ABI coordinates. Zero when the access has no containing CFG loop.
  uint16_t invariant_term_mask;
  // True when canonical source planning accepted this access.
  bool available;
} loom_low_lower_source_memory_record_t;

// Allocates component interning scratch in the planning arena. The caller feeds
// the existing dominance-ordered source traversal; no second IR walk is made.
iree_status_t loom_low_lower_source_memory_builder_allocate(
    loom_low_lower_context_t* context,
    loom_low_lower_source_memory_builder_t** out_builder);

// Enters a dominance scope during the existing source walk. Blocks arrive once
// in dominator preorder within the flat CFG or as single-block structured
// regions. Per-access lookup never walks the source ancestry.
iree_status_t loom_low_lower_source_memory_enter_block(
    loom_low_lower_source_memory_builder_t* builder, const loom_block_t* block);

// Retires a region's publications while preserving enclosing candidates.
void loom_low_lower_source_memory_leave_region(
    loom_low_lower_source_memory_builder_t* builder,
    const loom_region_t* region);

// Retains memory accesses and publishes the current record before target
// observation. Fragment accesses describe logical origins, not payload spans.
iree_status_t loom_low_lower_source_memory_observe(
    loom_low_lower_source_memory_builder_t* builder,
    loom_low_lower_context_t* context, const loom_op_t* source_op);

// Prepares physical memory plans from retained records after representation
// selection. Target realization offers are committed before operation
// selection, while the shared owner remains open for selected-rule offers.
iree_status_t loom_low_lower_source_memory_prepare(
    loom_low_lower_context_t* context);

// Advances the retained access cursor in the shared selection/emission walk.
// Each traversal resets the cursor to the first record before entering ops.
void loom_low_lower_source_memory_enter_op(loom_low_lower_context_t* context,
                                           const loom_op_t* source_op);

// Returns the current operation's canonical plan, or NULL with its retained
// diagnostic when source planning rejected it. Observation and selection both
// expose the current record; consumers do not rebuild canonical addresses.
const loom_low_source_memory_access_plan_t* loom_low_lower_source_memory_access(
    const loom_low_lower_context_t* context, const loom_op_t* source_op,
    loom_low_source_memory_access_diagnostic_t* out_diagnostic);

// Returns the current access's retained dynamic-origin proof, or NULL when no
// source-memory record is active or its relative origin is not representable.
const loom_low_lower_memory_origin_t* loom_low_lower_source_memory_origin(
    const loom_low_lower_context_t* context);

// Marks exactly the source values needed to materialize a canonical complete
// byte offset together with its storage root. Target-prepared memory plans use
// this instead of conservatively retaining every authored index operand.
void loom_low_lower_require_source_memory_complete_byte_offset_storage(
    loom_low_lower_context_t* context,
    const loom_low_source_memory_access_plan_t* access);

// Materializes a canonical complete byte offset with one generated rule-set
// arithmetic contract. The materializer must belong to |rule_set|. Producer-
// retained complete view-base expressions are reused when they replace a
// multi-term reconstruction.
iree_status_t loom_low_lower_materialize_source_memory_complete_byte_offset(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_source_memory_byte_offset_materializer_t* materializer,
    const loom_op_t* source_op,
    const loom_low_source_memory_access_plan_t* access,
    loom_value_id_t* out_value_id);

// Returns the current access's retained loop-invariant canonical term set.
uint16_t loom_low_lower_source_memory_invariant_terms(
    const loom_low_lower_context_t* context);

// Returns the current access's sole canonical-term recurrence, or NULL when
// the source observer did not prove exactly one varying induction term. The
// returned identity names the complete canonical dynamic byte sum; targets
// decide whether the remaining terms admit a complete-offset realization.
const loom_low_lower_source_memory_term_recurrence_t*
loom_low_lower_source_memory_term_recurrence(
    const loom_low_lower_context_t* context,
    iree_host_size_t* out_dynamic_byte_offset_identity);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_SOURCE_MEMORY_H_
