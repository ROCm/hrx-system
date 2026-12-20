// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_OPS_SIGNATURE_FLAGS_H_
#define LOOM_OPS_SIGNATURE_FLAGS_H_

#include <string.h>

#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

// Shallow access bounds on a buffer/view parameter and its derived aliases.
// Explicit bounds restrict storage access to the duration of the call: the
// parameter cannot escape or be used asynchronously. They do not imply noalias,
// full initialization, extent confinement, or constness of referenced objects.
typedef enum loom_argument_access_e {
  LOOM_ARGUMENT_ACCESS_UNSPECIFIED = 0,
  LOOM_ARGUMENT_ACCESS_READ = 1,
  LOOM_ARGUMENT_ACCESS_WRITE = 2,
  LOOM_ARGUMENT_ACCESS_READ_WRITE = 3,
  LOOM_ARGUMENT_ACCESS_NONE = 4,
} loom_argument_access_t;

// One source signature value's explicit boundary contract. Signature storage
// contains arguments followed by results, matching the function type. Zero
// leaves every property unspecified. This is authored semantics, not inferred
// facts. Access applies only to buffer/view arguments. A single error result
// may designate the raise channel. Calls store just the result suffix.
typedef uint8_t loom_signature_flags_t;

enum loom_signature_flags_mask_e {
  LOOM_SIGNATURE_FLAGS_ACCESS_MASK = 0x07,
  // An empty error makes every ordinary result available. A nonempty error
  // carries the deliberate raise in place of all ordinary results.
  LOOM_SIGNATURE_FLAG_RAISED = 1u << 3,
};

static inline loom_argument_access_t loom_signature_flags_access(
    loom_signature_flags_t flags) {
  return (loom_argument_access_t)(flags & LOOM_SIGNATURE_FLAGS_ACCESS_MASK);
}

// Public signature admission checks the word before analysis consumes it.
static inline bool loom_signature_flags_argument_is_valid(
    loom_signature_flags_t flags) {
  return flags <= LOOM_ARGUMENT_ACCESS_NONE;
}

static inline bool loom_signature_flags_result_is_valid(
    loom_signature_flags_t flags) {
  return flags == 0 || flags == LOOM_SIGNATURE_FLAG_RAISED;
}

// Attribute that owns the result suffix in a callable or call signature.
static inline uint8_t loom_signature_flags_attr_index(
    const loom_op_vtable_t* vtable) {
  if (vtable->func_like) {
    return vtable->func_like->signature_flags_attr_index;
  }
  if (vtable->call_like) {
    return vtable->call_like->result_flags_attr_index;
  }
  return LOOM_ATTR_INDEX_NONE;
}

// Extracts the result suffix from either a function or a call. The empty
// span represents a signature with no explicit flags.
static inline iree_const_byte_span_t loom_signature_result_flags(
    iree_const_byte_span_t flags, uint16_t result_count) {
  if (!result_count || flags.data_length < result_count) {
    return iree_const_byte_span_empty();
  }
  return iree_make_const_byte_span(
      flags.data + (flags.data_length - result_count), result_count);
}

// Returns the raised result ordinal, or UINT16_MAX for ordinary signatures.
static inline uint16_t loom_signature_raised_result(
    iree_const_byte_span_t result_flags) {
  if (!result_flags.data_length) {
    return UINT16_MAX;
  }
  const uint8_t* raised = (const uint8_t*)memchr(
      result_flags.data, LOOM_SIGNATURE_FLAG_RAISED, result_flags.data_length);
  return raised ? (uint16_t)(raised - result_flags.data) : UINT16_MAX;
}

// Combines the uses of two arguments that the signature owner has established
// always receive the same value. An unspecified bound permits escape; otherwise
// the combined argument must permit every access from either original.
static inline loom_signature_flags_t loom_signature_flags_join_arguments(
    loom_signature_flags_t lhs, loom_signature_flags_t rhs) {
  if (!lhs || !rhs) {
    return 0;
  }
  const uint8_t access = (lhs | rhs) & LOOM_ARGUMENT_ACCESS_READ_WRITE;
  return access ? access : LOOM_ARGUMENT_ACCESS_NONE;
}

// Signature flags use the byte attribute's 32-bit length: the sum of two
// independently valid 16-bit arities can exceed UINT16_MAX. Payloads are
// immutable module storage and may be shared by cloned operations.
static inline loom_attribute_t loom_attr_signature_flags(
    const loom_signature_flags_t* values, uint32_t count) {
  return loom_attr_bytes(values, count);
}

// Returns explicit flags in argument-then-result order, or an empty span when
// absent. Each byte is one loom_signature_flags_t. No inferred facts are stored
// here. The span expires when the signature is mutated.
iree_const_byte_span_t loom_func_like_signature_flags(
    loom_func_like_t function);

static inline uint16_t loom_func_like_raised_result(loom_func_like_t function) {
  return loom_signature_raised_result(loom_signature_result_flags(
      loom_func_like_signature_flags(function), function.op->result_count));
}

// Borrows the explicit roles on this call without resolving the callee.
static inline iree_const_byte_span_t loom_call_like_result_flags(
    loom_call_like_t call) {
  if (!call.vtable ||
      call.vtable->result_flags_attr_index == LOOM_ATTR_INDEX_NONE) {
    return iree_const_byte_span_empty();
  }
  return loom_attr_as_bytes(
      loom_op_const_attrs(call.op)[call.vtable->result_flags_attr_index]);
}

// Replaces the copied result suffix on an unfinalized call. |indices| maps
// old results to new ordinals. Ordinary results may expand or disappear.
iree_status_t loom_call_like_remap_result_flags(loom_module_t* module,
                                                loom_call_like_t source,
                                                loom_op_t* target,
                                                const uint16_t* indices);

// Compacts an existing contract using the signature owner's original arities
// and removal masks. A NULL mask preserves that entire half. The caller owns
// the structural argument/result edits. One new flat array preserves shared
// clone payloads; removing every promise elides the attribute.
iree_status_t loom_func_like_prune_signature_flags(
    loom_module_t* module, loom_func_like_t function, uint16_t argument_count,
    uint16_t result_count, const bool* removed_arguments,
    const bool* removed_results);

// Projects an existing contract with the signature owner's old-to-new start
// indices and original arities. The source body may already have projected
// block arguments. Each old value maps to the range ending at the next start,
// or at the target arity. Storage access bounds follow buffer/view components.
// The raised role follows its single error component. Source and target may
// share immutable attribute payloads before this call.
iree_status_t loom_func_like_project_signature_flags(
    loom_module_t* module, loom_func_like_t source, loom_func_like_t target,
    uint16_t source_argument_count, uint16_t source_result_count,
    const uint16_t* argument_indices, const uint16_t* result_indices);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_SIGNATURE_FLAGS_H_
