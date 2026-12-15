// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdint.h>

#include "iree/base/api.h"
#include "loom/ops/cache.h"
#include "loom/target/arch/amdgpu/lower/memory.h"
#include "loom/target/arch/amdgpu/lower/memory_coherence.h"
#include "loom/target/arch/amdgpu/target_info.h"

bool loom_amdgpu_memory_cache_policy_is_present(
    const loom_vector_memory_cache_policy_t* policy) {
  return iree_any_bit_set(
      policy->build_flags,
      LOOM_VECTOR_MEMORY_CACHE_POLICY_BUILD_FLAG_SCOPE |
          LOOM_VECTOR_MEMORY_CACHE_POLICY_BUILD_FLAG_TEMPORAL);
}

iree_string_view_t loom_amdgpu_cache_scope_name(uint8_t scope) {
  switch (scope) {
    case LOOM_CACHE_SCOPE_WORKGROUP:
      return IREE_SV("workgroup");
    case LOOM_CACHE_SCOPE_CLUSTER:
      return IREE_SV("cluster");
    case LOOM_CACHE_SCOPE_DEVICE:
      return IREE_SV("device");
    case LOOM_CACHE_SCOPE_SYSTEM:
      return IREE_SV("system");
  }
  return IREE_SV("invalid");
}

iree_string_view_t loom_amdgpu_cache_temporal_name(uint8_t temporal) {
  switch (temporal) {
    case LOOM_CACHE_TEMPORAL_REGULAR:
      return IREE_SV("regular");
    case LOOM_CACHE_TEMPORAL_NON_TEMPORAL:
      return IREE_SV("non_temporal");
    case LOOM_CACHE_TEMPORAL_HIGH_TEMPORAL:
      return IREE_SV("high_temporal");
    case LOOM_CACHE_TEMPORAL_LAST_USE:
      return IREE_SV("last_use");
    case LOOM_CACHE_TEMPORAL_WRITEBACK:
      return IREE_SV("writeback");
    case LOOM_CACHE_TEMPORAL_NON_TEMPORAL_REGULAR:
      return IREE_SV("non_temporal_regular");
    case LOOM_CACHE_TEMPORAL_REGULAR_NON_TEMPORAL:
      return IREE_SV("regular_non_temporal");
    case LOOM_CACHE_TEMPORAL_NON_TEMPORAL_HIGH_TEMPORAL:
      return IREE_SV("non_temporal_high_temporal");
    case LOOM_CACHE_TEMPORAL_NON_TEMPORAL_WRITEBACK:
      return IREE_SV("non_temporal_writeback");
    case LOOM_CACHE_TEMPORAL_BYPASS:
      return IREE_SV("bypass");
  }
  return IREE_SV("invalid");
}

typedef struct loom_amdgpu_memory_cache_policy_encoding_row_t {
  // Stable key naming the encoding.
  iree_string_view_t encoding_key;
  // Stable key naming the selected encoding decision.
  iree_string_view_t selected_key;
  // Bitset of representable temporal hints for each logical scope.
  uint16_t temporal_bits[LOOM_CACHE_SCOPE_COUNT_];
  // Attribute fields materialized by this encoding.
  loom_amdgpu_memory_cache_policy_attr_flags_t attr_flags;
} loom_amdgpu_memory_cache_policy_encoding_row_t;

static const uint8_t kAmdgpuGfx12CacheTemporalTh[LOOM_CACHE_TEMPORAL_COUNT_] = {
#include "loom/target/arch/amdgpu/memory_cache_policy_temporal_th.inl"
};

static const loom_amdgpu_memory_cache_policy_encoding_row_t
    kAmdgpuMemoryCachePolicyEncodingRows[] = {
#include "loom/target/arch/amdgpu/memory_cache_policy_encoding_rows.inl"
};

loom_amdgpu_vector_memory_cache_policy_encoding_t
loom_amdgpu_memory_cache_policy_descriptor_encoding(
    const loom_low_descriptor_set_t* descriptor_set) {
  return loom_amdgpu_target_info_descriptor_set_at(
             descriptor_set->descriptor_set_ordinal)
      ->vector_memory.cache_policy_encoding;
}

static const loom_amdgpu_memory_cache_policy_encoding_row_t*
loom_amdgpu_memory_cache_policy_encoding_row(
    const loom_low_descriptor_set_t* descriptor_set) {
  // Generation requires one row per nonzero encoding and an encoding on
  // every descriptor set, including generic targets.
  return &kAmdgpuMemoryCachePolicyEncodingRows
      [loom_amdgpu_memory_cache_policy_descriptor_encoding(descriptor_set) - 1];
}

iree_string_view_t loom_amdgpu_memory_cache_policy_encoding_key(
    const loom_low_descriptor_set_t* descriptor_set) {
  return loom_amdgpu_memory_cache_policy_encoding_row(descriptor_set)
      ->encoding_key;
}

iree_string_view_t loom_amdgpu_memory_cache_action_name(
    loom_amdgpu_memory_cache_action_t action) {
  switch (action) {
    case LOOM_AMDGPU_MEMORY_CACHE_DEFAULT:
      return IREE_SV("defaulted");
    case LOOM_AMDGPU_MEMORY_CACHE_ENCODED:
      return IREE_SV("selected");
    case LOOM_AMDGPU_MEMORY_CACHE_COHERENT_LOAD:
    case LOOM_AMDGPU_MEMORY_CACHE_COHERENT_STORE:
      return IREE_SV("overridden");
    case LOOM_AMDGPU_MEMORY_CACHE_DROPPED:
      return IREE_SV("dropped");
    default:
      return iree_string_view_empty();
  }
}

iree_string_view_t loom_amdgpu_memory_cache_decision_key(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_amdgpu_memory_cache_action_t action) {
  switch (action) {
    case LOOM_AMDGPU_MEMORY_CACHE_DEFAULT:
      return IREE_SV("memory_cache_policy.default");
    case LOOM_AMDGPU_MEMORY_CACHE_ENCODED:
      return loom_amdgpu_memory_cache_policy_encoding_row(descriptor_set)
          ->selected_key;
    case LOOM_AMDGPU_MEMORY_CACHE_COHERENT_LOAD:
    case LOOM_AMDGPU_MEMORY_CACHE_COHERENT_STORE:
      return IREE_SV("memory_cache_policy.coherence");
    case LOOM_AMDGPU_MEMORY_CACHE_DROPPED:
      return IREE_SV("memory_cache_policy.unsupported");
    default:
      return iree_string_view_empty();
  }
}

loom_amdgpu_memory_cache_plan_t loom_amdgpu_memory_cache_policy_resolve(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_source_memory_access_plan_t* source) {
  const loom_vector_memory_cache_policy_t* policy = &source->cache_policy;
  if (source->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    // LDS participates in ordering but has no global cache controls.
    return (loom_amdgpu_memory_cache_plan_t){
        .action = loom_amdgpu_memory_cache_policy_is_present(policy)
                      ? LOOM_AMDGPU_MEMORY_CACHE_DROPPED
                      : LOOM_AMDGPU_MEMORY_CACHE_NONE};
  }
  if (source->operation_kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_STORE &&
      source->atomic.scope > LOOM_ATOMIC_SCOPE_SUBGROUP) {
    return (loom_amdgpu_memory_cache_plan_t){
        .action = LOOM_AMDGPU_MEMORY_CACHE_COHERENT_STORE,
        .scope = loom_amdgpu_memory_coherence_scope(descriptor_set,
                                                    source->atomic.scope)};
  }
  uint8_t read_scope = source->read_visibility_scope;
  if (source->operation_kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_LOAD) {
    read_scope = iree_max(read_scope, source->atomic.scope);
  }
  if (read_scope > LOOM_ATOMIC_SCOPE_SUBGROUP) {
    return (loom_amdgpu_memory_cache_plan_t){
        .action = LOOM_AMDGPU_MEMORY_CACHE_COHERENT_LOAD,
        .scope =
            loom_amdgpu_memory_coherence_scope(descriptor_set, read_scope)};
  }
  if (!loom_amdgpu_memory_cache_policy_is_present(policy)) {
    return (loom_amdgpu_memory_cache_plan_t){0};
  }

  const loom_amdgpu_memory_cache_policy_encoding_row_t* row =
      loom_amdgpu_memory_cache_policy_encoding_row(descriptor_set);
  if (!iree_any_bit_set(row->temporal_bits[policy->cache_scope],
                        1u << policy->cache_temporal)) {
    return (loom_amdgpu_memory_cache_plan_t){
        .action = LOOM_AMDGPU_MEMORY_CACHE_DROPPED};
  }

  loom_amdgpu_memory_cache_plan_t cache = {
      .action = LOOM_AMDGPU_MEMORY_CACHE_DEFAULT,
      .flags = row->attr_flags,
  };
  if (iree_any_bit_set(cache.flags,
                       LOOM_AMDGPU_MEMORY_CACHE_POLICY_ATTR_SCOPE)) {
    cache.scope = policy->cache_scope;
  }
  if (iree_any_bit_set(cache.flags, LOOM_AMDGPU_MEMORY_CACHE_POLICY_ATTR_TH)) {
    cache.th = kAmdgpuGfx12CacheTemporalTh[policy->cache_temporal];
  }
  if (policy->cache_temporal != LOOM_CACHE_TEMPORAL_NON_TEMPORAL) {
    cache.flags &= ~LOOM_AMDGPU_MEMORY_CACHE_POLICY_ATTR_NT;
  }
  if (cache.scope || cache.th ||
      iree_any_bit_set(cache.flags, LOOM_AMDGPU_MEMORY_CACHE_POLICY_ATTR_NT)) {
    cache.action = LOOM_AMDGPU_MEMORY_CACHE_ENCODED;
  } else {
    cache.flags = 0;
  }
  return cache;
}
