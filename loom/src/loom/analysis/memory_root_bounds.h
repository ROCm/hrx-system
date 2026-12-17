// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Storage-root bounds proofs for physical byte and typed view accesses.

#ifndef LOOM_ANALYSIS_MEMORY_ROOT_BOUNDS_H_
#define LOOM_ANALYSIS_MEMORY_ROOT_BOUNDS_H_

#include "loom/analysis/symbolic_expr.h"
#include "loom/error/emitter.h"
#include "loom/ops/vector/memory.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Byte coordinates of an access relative to the storage exposed by its handle.
typedef struct loom_memory_root_bounds_t {
  // Minimum signed displacement of the byte or view from the handle.
  int64_t minimum_byte_offset;

  // Maximum signed displacement of the byte or view from the handle.
  int64_t maximum_byte_offset;

  // Maximum byte extent exposed by the handle, or -1 if unknown.
  int64_t byte_extent;
} loom_memory_root_bounds_t;

// Inclusive linear element indices relative to a view base.
typedef struct loom_memory_element_bounds_t {
  // Lower bound on the index of any potentially active element.
  int64_t first;

  // Upper bound on the index of any potentially active element.
  int64_t last;
} loom_memory_element_bounds_t;

// Returns true if |footprint| requires a proof relative to a storage boundary.
// Opaque handles can denote interior addresses even with a known allocation.
bool loom_memory_root_bounds_query(
    const loom_value_fact_table_t* fact_table,
    const loom_vector_memory_footprint_t* footprint,
    loom_memory_root_bounds_t* out_bounds);

// Checks the inclusive range of accessed linear element indices relative to
// the view base against byte zero and the exclusive byte extent, if known.
// A direct byte offset can also use relations in the active lexical scope.
iree_status_t loom_memory_root_bounds_verify(
    loom_symbolic_expr_context_t* context,
    const loom_memory_root_bounds_t* bounds,
    const loom_vector_memory_footprint_t* footprint,
    loom_memory_element_bounds_t elements, iree_diagnostic_emitter_t emitter,
    bool* out_failed);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_ANALYSIS_MEMORY_ROOT_BOUNDS_H_
