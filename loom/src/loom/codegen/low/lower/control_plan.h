// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Planned Low blocks and source-edge interpositions. Block identities exist
// before any Low IR and remain stable when emitted blocks are inserted or
// moved.

#ifndef LOOM_CODEGEN_LOW_LOWER_CONTROL_PLAN_H_
#define LOOM_CODEGEN_LOW_LOWER_CONTROL_PLAN_H_

#include "loom/codegen/low/lower/lower.h"

#ifdef __cplusplus
extern "C" {
#endif

// One-based identity in the function's planned block domain. Zero denotes an
// absent block, an empty signature, or tail placement as documented below.
typedef uint32_t loom_low_lower_block_ref_t;

typedef struct loom_low_lower_control_plan_t loom_low_lower_control_plan_t;

// Plans target branch expansion and branch/return operand conversions after
// source operation selection has finalized producer and boundary signatures.
// Construction scratch is released before returning. No Low blocks, values,
// or symbols are published by this phase.
iree_status_t loom_low_lower_control_plan_build(
    loom_low_lower_context_t* context);

// Number of authored and synthetic blocks addressed by the complete plan.
iree_host_size_t loom_low_lower_control_block_count(
    const loom_low_lower_context_t* context);

// Returns the stable identity of an authored top-level CFG block.
loom_low_lower_block_ref_t loom_low_lower_control_source_block(
    const loom_block_t* source_block);

// Returns the authored source block supplying |block|'s copied signature, or
// NULL when the block has no authored signature. Target-private appended
// arguments are not part of the returned source block.
const loom_block_t* loom_low_lower_control_signature_source_block(
    const loom_low_lower_context_t* context, loom_low_lower_block_ref_t block);

// Plans one synthetic block. A nonzero |before| inserts it immediately before
// that block; zero appends it. |signature| names an already planned block whose
// complete argument tuple is copied, including supplemental carried values.
// Zero selects an empty tuple. Neither operation constructs IR.
iree_status_t loom_low_lower_control_add_block(
    loom_low_lower_context_t* context, loom_low_lower_block_ref_t before,
    loom_low_lower_block_ref_t signature,
    loom_low_lower_block_ref_t* out_block);

// Plans one synthetic block whose tuple appends |argument_types| after the
// copied |signature|. Appended arguments belong only to the new block; using
// it as another block's signature still resolves to the canonical authored
// tuple. This lets target control expansion retain private dispatch state
// without changing authored block signatures.
iree_status_t loom_low_lower_control_add_block_with_appended_arguments(
    loom_low_lower_context_t* context, loom_low_lower_block_ref_t before,
    loom_low_lower_block_ref_t signature, const loom_type_t* argument_types,
    uint16_t argument_count, loom_low_lower_block_ref_t* out_block);

// Returns the planned argument count and type without constructing SSA values.
uint16_t loom_low_lower_control_argument_count(
    const loom_low_lower_context_t* context, loom_low_lower_block_ref_t block);
loom_type_t loom_low_lower_control_argument_type(
    const loom_low_lower_context_t* context, loom_low_lower_block_ref_t block,
    uint16_t argument_index);

// Validates the frozen argument widths of every authored and synthetic block.
// Targets may create synthetic signatures before supplemental carriers are
// known, so this must run after carrier closure has finished.
iree_status_t loom_low_lower_control_validate_argument_counts(
    const loom_low_lower_context_t* context);

// Returns the argument offset at which the supplemental carrier tuple begins.
// Authored and realization arguments precede the offset. Target-private
// arguments appended to synthetic blocks follow the carrier tuple.
uint16_t loom_low_lower_control_carrier_argument_offset(
    const loom_low_lower_context_t* context, loom_low_lower_block_ref_t block);

// Returns the effective planned destination of an authored successor.
loom_low_lower_block_ref_t loom_low_lower_control_successor(
    const loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint8_t successor_index);

// Interposes a planned block with the same payload on an authored edge. Returns
// the previous destination so nested expansions preserve their continuations.
iree_status_t loom_low_lower_control_interpose_successor(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint8_t successor_index, loom_low_lower_block_ref_t block,
    loom_low_lower_block_ref_t* out_previous);

// Interposes an argument-free adapter on an authored successor edge. The
// adapter owns forwarding to the previous destination, so their signatures
// intentionally differ. This is used when the source branch form cannot carry
// the previous destination's supplemental payload.
iree_status_t loom_low_lower_control_interpose_argless_successor(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint8_t successor_index, loom_low_lower_block_ref_t block,
    loom_low_lower_block_ref_t* out_previous);

// Records and retrieves a target's branch recipe at its source block ordinal.
void loom_low_lower_set_branch_plan(loom_low_lower_context_t* context,
                                    const loom_op_t* source_terminator,
                                    loom_low_lower_plan_t plan);
bool loom_low_lower_lookup_branch_plan(loom_low_lower_context_t* context,
                                       const loom_op_t* source_terminator,
                                       loom_low_lower_plan_t* out_plan);

// Binds a loop count or final-trip edge from an authored source terminator
// to the Low control that implements it. Target-specific terminators call
// this after constructing their final branch operation.
iree_status_t loom_low_lower_control_attach_cond_branch_facts(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    loom_op_t* low_cond_br_op);

// Emits the conditional branch corresponding to an authored source
// terminator and binds its loop execution facts to the emitted Low
// control. Target branch expansion calls this only for the final branch
// representing the source terminator; target-internal control branches use
// low.cond_br directly.
iree_status_t loom_low_lower_control_emit_cond_branch(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    loom_value_id_t low_condition, loom_block_t* low_true_dest,
    loom_block_t* low_false_dest);

// Applies a prepared branch or callable-exit operand conversion. The operand
// ordinal addresses the terminator's source tuple; |required_type| is the
// retained receiving signature. Matching carriers need no target callback.
iree_status_t loom_low_lower_control_materialize_operand(
    loom_low_lower_context_t* context, const loom_op_t* source_terminator,
    uint16_t operand_index, loom_type_t required_type,
    loom_value_id_t* inout_low_value);

// Creates the retained synthetic blocks after all authored Low blocks and
// their complete argument tuples have been constructed. Only allocation can
// fail; topology and signature decisions were completed during planning.
iree_status_t loom_low_lower_control_create_blocks(
    loom_low_lower_context_t* context);

// Resolves a planned identity after block construction. Zero returns NULL.
loom_block_t* loom_low_lower_control_block(
    const loom_low_lower_context_t* context, loom_low_lower_block_ref_t block);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_CONTROL_PLAN_H_
