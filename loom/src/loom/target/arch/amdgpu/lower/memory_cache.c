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

typedef struct loom_amdgpu_memory_cache_policy_encoding_row_t {
  // Stable key naming the encoding.
  iree_string_view_t encoding_key;
  // Stable key naming the selected encoding decision.
  iree_string_view_t selected_key;
  // Bitset of representable temporal hints for each logical scope.
  uint16_t temporal_bits[LOOM_CACHE_SCOPE_COUNT_];
  // Descriptor fields selected by each representable temporal hint.
  loom_amdgpu_memory_cache_policy_attr_flags_t
      attr_flags[LOOM_CACHE_TEMPORAL_COUNT_];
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

loom_cache_policy_resolution_t loom_amdgpu_memory_cache_policy_report(
    loom_vector_memory_cache_policy_t policy,
    loom_amdgpu_memory_cache_plan_t cache) {
  return (loom_cache_policy_resolution_t){
      .scope = policy.cache_scope,
      .temporal = policy.cache_temporal,
      .effect = cache.effect,
  };
}

iree_string_view_t loom_amdgpu_memory_cache_action_name(
    loom_cache_policy_effect_t effect) {
  switch (effect) {
    case LOOM_CACHE_POLICY_EFFECT_DEFAULT:
      return IREE_SV("defaulted");
    case LOOM_CACHE_POLICY_EFFECT_ENCODED:
      return IREE_SV("selected");
    case LOOM_CACHE_POLICY_EFFECT_COHERENCE:
      return IREE_SV("overridden");
    case LOOM_CACHE_POLICY_EFFECT_UNSUPPORTED:
      return IREE_SV("dropped");
    default:
      return iree_string_view_empty();
  }
}

iree_string_view_t loom_amdgpu_memory_cache_decision_key(
    const loom_low_descriptor_set_t* descriptor_set,
    loom_cache_policy_effect_t effect) {
  switch (effect) {
    case LOOM_CACHE_POLICY_EFFECT_DEFAULT:
      return IREE_SV("memory_cache_policy.default");
    case LOOM_CACHE_POLICY_EFFECT_ENCODED:
      return loom_amdgpu_memory_cache_policy_encoding_row(descriptor_set)
          ->selected_key;
    case LOOM_CACHE_POLICY_EFFECT_COHERENCE:
      return IREE_SV("memory_cache_policy.coherence");
    case LOOM_CACHE_POLICY_EFFECT_UNSUPPORTED:
      return IREE_SV("memory_cache_policy.unsupported");
    default:
      return iree_string_view_empty();
  }
}

// Select mandatory fields first. An optional hint may add retention controls,
// but must never change the scope or return mode of an atomic operation.
loom_amdgpu_memory_cache_plan_t loom_amdgpu_memory_cache_policy_resolve(
    const loom_low_descriptor_set_t* descriptor_set,
    const loom_low_source_memory_access_plan_t* source) {
  const loom_vector_memory_cache_policy_t* policy = &source->cache_policy;
  const bool requested = loom_amdgpu_memory_cache_policy_is_present(policy);
  loom_amdgpu_memory_cache_plan_t cache = {0};
  // Only ordinary reads carry read_visibility_scope. Only atomics carry a
  // synchronization scope. Both are zero on an ordinary unobserved access.
  const uint8_t visibility =
      iree_max(source->read_visibility_scope, source->atomic.scope);
  if (!requested && visibility <= LOOM_ATOMIC_SCOPE_SUBGROUP) {
    return cache;
  }
  if (source->memory_space == LOOM_VALUE_FACT_MEMORY_SPACE_WORKGROUP) {
    if (requested) {
      cache.effect = LOOM_CACHE_POLICY_EFFECT_UNSUPPORTED;
    }
    return cache;
  }

  const loom_memory_access_operation_kind_t kind = source->operation_kind;
  const bool update = kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_REDUCE ||
                      kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_RMW ||
                      kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_CMPXCHG;
  if (visibility > LOOM_ATOMIC_SCOPE_SUBGROUP) {
    const loom_amdgpu_memory_coherence_rule_t* rule =
        loom_amdgpu_memory_coherence_rule(descriptor_set);
    cache.scope =
        loom_amdgpu_memory_coherence_scope(descriptor_set, visibility);
    if (update) {
      cache.flags = rule->atomic_attrs[cache.scope];
    } else if (kind == LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_STORE) {
      cache.flags = rule->store_attrs[cache.scope];
    } else {
      cache.flags = rule->load_attrs[cache.scope];
    }
  }
  if (!requested) {
    return cache;
  }

  const loom_amdgpu_memory_cache_policy_encoding_row_t* row =
      loom_amdgpu_memory_cache_policy_encoding_row(descriptor_set);
  const uint8_t temporal = policy->cache_temporal;
  if (!iree_any_bit_set(row->temporal_bits[policy->cache_scope],
                        1u << temporal)) {
    cache.effect = LOOM_CACHE_POLICY_EFFECT_UNSUPPORTED;
    return cache;
  }

  uint8_t fields = row->attr_flags[temporal];
  if (iree_any_bit_set(fields, LOOM_AMDGPU_MEMORY_CACHE_POLICY_ATTR_SCOPE)) {
    const bool ordered = loom_memory_access_operation_kind_is_atomic(kind) ||
                         visibility > LOOM_ATOMIC_SCOPE_SUBGROUP;
    if (ordered && policy->cache_scope != cache.scope) {
      cache.effect = LOOM_CACHE_POLICY_EFFECT_COHERENCE;
      return cache;
    }
    if (update) {
      // Atomic TH[1] requests streaming. TH[0] must preserve the descriptor's
      // return mode and TH[2] must remain clear to avoid deferring scope.
      if (temporal == LOOM_CACHE_TEMPORAL_NON_TEMPORAL) {
        cache.th = 2u | (kind != LOOM_MEMORY_ACCESS_OPERATION_ATOMIC_REDUCE);
        fields = LOOM_AMDGPU_MEMORY_CACHE_POLICY_ATTR_TH;
      } else {
        fields = 0;
      }
    } else {
      const uint8_t th = kAmdgpuGfx12CacheTemporalTh[temporal];
      // Last-use, bypass and writeback change discard or writeback behavior.
      // A required coherent observation or publication takes precedence.
      if (ordered && (th == 3 || th == 7)) {
        cache.effect = LOOM_CACHE_POLICY_EFFECT_COHERENCE;
        return cache;
      }
      cache.scope = policy->cache_scope;
      cache.th = th;
      if (!cache.th && (ordered || !cache.scope)) {
        fields = 0;
      }
    }
  }
  cache.flags |= fields;
  cache.effect = fields ? LOOM_CACHE_POLICY_EFFECT_ENCODED
                        : LOOM_CACHE_POLICY_EFFECT_DEFAULT;
  return cache;
}
