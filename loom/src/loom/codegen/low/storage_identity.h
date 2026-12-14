// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Required register storage and its observable contents in a local domain.

#ifndef LOOM_CODEGEN_LOW_STORAGE_IDENTITY_H_
#define LOOM_CODEGEN_LOW_STORAGE_IDENTITY_H_

#include "loom/ir/local_value_domain.h"
#include "loom/util/cfg_graph.h"

#ifdef __cplusplus
extern "C" {
#endif

// Resolves and compresses a chain of required identity parents in place.
static inline loom_value_ordinal_t loom_low_storage_identity_origin(
    loom_value_ordinal_t* origins, loom_value_ordinal_t ordinal) {
  loom_value_ordinal_t origin = ordinal;
  while (origins[origin] != origin) {
    origin = origins[origin];
  }
  while (origins[ordinal] != origin) {
    const loom_value_ordinal_t parent = origins[ordinal];
    origins[ordinal] = origin;
    ordinal = parent;
  }
  return origin;
}

// Builds one canonical owner ordinal per value in the acquired domain's
// definition scope. Mandatory aliases and destructive ties share an owner;
// copies, slices, concats and ordinary control-flow payloads remain
// independent. Payload ranges explicitly carried by low.br.identity share an
// owner with their corresponding destination block arguments.
// Returns NULL when all values are independent. Otherwise the arena-owned
// array has value_count + additional_value_capacity entries, including an
// independent reserved tail for values introduced during preparation.
iree_status_t loom_low_storage_identity_build(
    const loom_local_value_domain_t* domain,
    iree_host_size_t additional_value_capacity, iree_arena_allocator_t* arena,
    loom_value_ordinal_t** out_origins);

enum loom_low_storage_content_flag_bits_e {
  // Several names must observe the same version of this register.
  LOOM_LOW_STORAGE_CONTENT_SHARED = 1u << 0,
  // This version crosses a required control-flow edge.
  LOOM_LOW_STORAGE_CONTENT_FORWARDED = 1u << 1,
  // A consuming use ends ownership of this version through one of its names.
  LOOM_LOW_STORAGE_CONTENT_CONSUMED = 1u << 2,
  // A join may rebind the physical register independently of consuming uses.
  LOOM_LOW_STORAGE_REBOUND = 1u << 3,
};
typedef uint8_t loom_low_storage_content_flags_t;

// Refines required physical identities into versions of register contents.
// The caller holds the module's ordinal map for |value_ids|. Returns NULL
// without shared storage. Otherwise optional caller storage |versions|
// receives each shared value's content origin. Independent registers have
// zero flags and LOOM_VALUE_ORDINAL_INVALID versions.
iree_status_t loom_low_storage_contents_classify(
    const loom_cfg_graph_t* graph, const loom_value_id_t* value_ids,
    loom_value_ordinal_t value_count,
    const loom_value_ordinal_t* storage_origins, loom_value_ordinal_t* versions,
    iree_arena_allocator_t* arena,
    const loom_low_storage_content_flags_t** out_flags);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_STORAGE_IDENTITY_H_
