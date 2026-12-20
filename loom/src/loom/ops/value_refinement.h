// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Explicit same-value refinements of shaped carriers.

#ifndef LOOM_OPS_VALUE_REFINEMENT_H_
#define LOOM_OPS_VALUE_REFINEMENT_H_

#include "loom/ir/ir.h"
#include "loom/ops/builder.h"

#ifdef __cplusplus
extern "C" {
#endif

// Applies a proven type refinement to one dimensioned carrier.
iree_status_t loom_value_refinement_build(loom_builder_t* builder,
                                          loom_value_id_t source,
                                          loom_type_t type,
                                          loom_location_id_t location,
                                          loom_value_id_t* out_value);

// Binds the shaped fields of a signature to their new siblings. |signature|
// is a contiguous slice of results or arguments from one definition. Values
// outside the signature keep their identity. The caller has established that
// each field implements its declared type under this substitution.
//
// An exact tuple is left untouched. Otherwise |scratch| owns the replacement
// ID list and the builder emits same-value refinements for changed carriers.
iree_status_t loom_value_refinement_bind(loom_builder_t* builder,
                                         const loom_value_id_t* signature,
                                         uint16_t count,
                                         loom_location_id_t location,
                                         iree_arena_allocator_t* scratch,
                                         const loom_value_id_t** inout_values);

// Verifies that an asserted shape does not contradict known static extents.
// The operation's generated constraints own carrier, element, and rank checks.
iree_status_t loom_value_refinement_verify(const loom_module_t* module,
                                           const loom_op_t* op,
                                           iree_diagnostic_emitter_t emitter);

// Forwards value facts without creating a new value or ownership identity.
iree_status_t loom_value_refinement_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

// Propagates source structure to the refined result. An assertion constrains
// only its result: propagating it backward would change earlier or sibling
// uses of the source that execute without the assertion.
iree_status_t loom_value_refinement_type_transfer(
    loom_type_transfer_context_t* context, const loom_module_t* module,
    loom_op_t* op);

// Erases the assertion once source and result have the same exact type.
iree_status_t loom_value_refinement_canonicalize(loom_op_t* op,
                                                 loom_rewriter_t* rewriter);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_VALUE_REFINEMENT_H_
