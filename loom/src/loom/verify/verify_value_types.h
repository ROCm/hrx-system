// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_VERIFY_VERIFY_VALUE_TYPES_H_
#define LOOM_VERIFY_VERIFY_VALUE_TYPES_H_

#include "loom/verify/verify_state.h"

// Checks that the exit supplies the complete result tuple of its destination.
// Dependent results refer to their peers in this particular tuple.
iree_status_t loom_verify_exit_results(loom_verify_state_t* state,
                                       const loom_op_t* owner,
                                       const loom_op_t* exit_op);

// Checks a structurally verified loop's entry arguments against its recurring
// result type scheme, including counted induction variable type and arity.
void loom_verify_loop_entry_types(loom_verify_state_t* state,
                                  const loom_op_t* op,
                                  const loom_loop_like_vtable_t* loop);

// Checks references carried by operation value types in the current scope.
void loom_verify_value_type_refs(loom_verify_state_t* state,
                                 const loom_op_t* op,
                                 const loom_op_vtable_t* vtable);

// Checks argument type references after the block's arguments are defined.
// The owner anchors diagnostics because block arguments have no locations.
void loom_verify_block_arg_type_refs(loom_verify_state_t* state,
                                     const loom_block_t* block,
                                     const loom_op_t* owner);

// Checks retained type and predicate references carried by operation
// attributes. Symbol definitions may refer to their own declaration-local
// values.
void loom_verify_attribute_value_refs(loom_verify_state_t* state,
                                      const loom_op_t* op,
                                      const loom_op_vtable_t* vtable);

// Checks semantic type domains and carrier-specific ownership for direct
// predicate list attributes after their SSA references have been validated.
iree_status_t loom_verify_predicate_attributes(loom_verify_state_t* state,
                                               const loom_op_t* op,
                                               const loom_op_vtable_t* vtable);

#endif  // LOOM_VERIFY_VERIFY_VALUE_TYPES_H_
