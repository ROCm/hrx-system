// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// SCF simplification and source-combination rewrites.

#ifndef LOOM_OPS_SCF_CANONICALIZE_H_
#define LOOM_OPS_SCF_CANONICALIZE_H_

#include "loom/ops/op_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Forwards or builds the canonical value of scf.select, leaving the select
// intact for substitution. Sets |*out_value| to LOOM_VALUE_ID_INVALID when
// unchanged.
iree_status_t loom_scf_select_build_value(loom_op_t* op,
                                          loom_rewriter_t* rewriter,
                                          loom_value_id_t* out_value);

// Returns the yield of a complete single-block region, or NULL when the region
// has not reached a shape that canonicalization can rewrite.
loom_op_t* loom_scf_region_terminator(loom_region_t* region);

// A selected arm can replace its branch with a normal yield tuple. An
// omitted else of a resultless if is equivalent to an empty yield.
static inline bool loom_scf_can_inline_arm(const loom_op_t* op,
                                           uint8_t selected) {
  loom_region_t* region =
      selected < op->region_count ? loom_op_regions(op)[selected] : NULL;
  return !region || loom_scf_region_terminator(region) != NULL;
}

// Marks the reachable lookup rows in table order, including the default.
// Returns the number of reachable explicit keys and sets |out_first_row| to
// the first possible payload row.
iree_host_size_t loom_scf_lookup_mark_reachable_rows(
    loom_attribute_t keys, loom_value_facts_t selector, bool* reachable_rows,
    iree_host_size_t* out_first_row);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_OPS_SCF_CANONICALIZE_H_
