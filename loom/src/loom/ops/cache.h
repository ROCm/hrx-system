// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Shared advisory cache-policy vocabulary used by kernel async copies, view
// scalar memory operations, and vector memory operations. Cache policies may
// improve locality or reduce pollution but do not alter memory ordering or
// coherence semantics; targets may ignore policies they cannot encode.
// Generated dialect APIs alias these enum types directly so verification,
// lowering, and builders use one semantic domain.

#ifndef LOOM_OPS_CACHE_H_
#define LOOM_OPS_CACHE_H_

#include "iree/base/api.h"
#include "loom/error/emitter.h"
#include "loom/ir/ir.h"

#ifdef __cplusplus
extern "C" {
#endif

// Logical execution scope at which an advisory cache policy applies. Targets
// map these portable domains to their physical cache hierarchy.
typedef enum loom_cache_scope_e {
  // Cache-policy scope is the current workgroup.
  LOOM_CACHE_SCOPE_WORKGROUP = 0,
  // Cache-policy scope is the current workgroup cluster.
  LOOM_CACHE_SCOPE_CLUSTER = 1,
  // Cache-policy scope is the current device.
  LOOM_CACHE_SCOPE_DEVICE = 2,
  // Cache-policy scope is the full system.
  LOOM_CACHE_SCOPE_SYSTEM = 3,
  LOOM_CACHE_SCOPE_COUNT_,
} loom_cache_scope_t;

// Temporal cache policy for memory operations.
typedef enum loom_cache_temporal_e {
  // Regular temporal caching behavior.
  LOOM_CACHE_TEMPORAL_REGULAR = 0,
  // Data is expected to have little or no temporal reuse.
  LOOM_CACHE_TEMPORAL_NON_TEMPORAL = 1,
  // Data is expected to be reused and should be retained when possible.
  LOOM_CACHE_TEMPORAL_HIGH_TEMPORAL = 2,
  // Data is not expected to be used again after this memory operation.
  LOOM_CACHE_TEMPORAL_LAST_USE = 3,
  // Store-oriented high-temporal write-back policy.
  LOOM_CACHE_TEMPORAL_WRITEBACK = 4,
  // Non-temporal near-cache behavior with regular outer-cache behavior.
  LOOM_CACHE_TEMPORAL_NON_TEMPORAL_REGULAR = 5,
  // Regular near-cache behavior with non-temporal outer-cache behavior.
  LOOM_CACHE_TEMPORAL_REGULAR_NON_TEMPORAL = 6,
  // Non-temporal near-cache behavior with high-temporal outer-cache behavior.
  LOOM_CACHE_TEMPORAL_NON_TEMPORAL_HIGH_TEMPORAL = 7,
  // Store-oriented non-temporal near-cache behavior with write-back outer-cache
  // behavior.
  LOOM_CACHE_TEMPORAL_NON_TEMPORAL_WRITEBACK = 8,
  // Bypass caches at the requested cache scope when the target supports it.
  LOOM_CACHE_TEMPORAL_BYPASS = 9,
  LOOM_CACHE_TEMPORAL_COUNT_,
} loom_cache_temporal_t;

// How a selected access implements an explicit locality preference. Required
// memory ordering is independent of this advisory request.
typedef uint8_t loom_cache_policy_effect_t;
enum loom_cache_policy_effect_e {
  // No explicit policy on the selected access.
  LOOM_CACHE_POLICY_EFFECT_NONE = 0,
  // The preference contributes cache controls to the instruction.
  LOOM_CACHE_POLICY_EFFECT_ENCODED,
  // The ordinary instruction already implements the requested policy.
  LOOM_CACHE_POLICY_EFFECT_DEFAULT,
  // The selected access cannot represent the preference.
  LOOM_CACHE_POLICY_EFFECT_UNSUPPORTED,
  // Required visibility or publication supersedes the preference.
  LOOM_CACHE_POLICY_EFFECT_COHERENCE,
};

typedef struct loom_cache_policy_resolution_t {
  // Requested logical cache scope.
  uint8_t scope;
  // Requested temporal locality.
  uint8_t temporal;
  // Selected effect, or NONE when there is no request to report.
  loom_cache_policy_effect_t effect;
} loom_cache_policy_resolution_t;

// Returns the source spelling of a logical cache scope.
iree_string_view_t loom_cache_scope_name(uint8_t scope);

// Returns the source spelling of a temporal preference.
iree_string_view_t loom_cache_temporal_name(uint8_t temporal);

// Returns the stable report spelling of an effective cache decision.
iree_string_view_t loom_cache_policy_effect_name(
    loom_cache_policy_effect_t effect);

// Memory operation kind used for cache-policy compatibility checks.
typedef enum loom_cache_policy_access_e {
  // Memory operation reads without writing.
  LOOM_CACHE_POLICY_ACCESS_LOAD = 0,
  // Memory operation writes without returning an old value.
  LOOM_CACHE_POLICY_ACCESS_STORE = 1,
  // Memory operation performs an atomic read-modify-write.
  LOOM_CACHE_POLICY_ACCESS_ATOMIC = 2,
} loom_cache_policy_access_t;

// Cache-policy validation result.
typedef enum loom_cache_policy_error_e {
  // Cache policy is valid for the requested access.
  LOOM_CACHE_POLICY_ERROR_NONE = 0,
  // Cache scope is outside the shared cache-scope vocabulary.
  LOOM_CACHE_POLICY_ERROR_INVALID_SCOPE = 1,
  // Cache temporal policy is outside the shared cache-temporal vocabulary.
  LOOM_CACHE_POLICY_ERROR_INVALID_TEMPORAL = 2,
  // Temporal policy is not valid on a read-like operation.
  LOOM_CACHE_POLICY_ERROR_LOAD_TEMPORAL = 3,
  // Temporal policy is not valid on a write-like operation.
  LOOM_CACHE_POLICY_ERROR_STORE_TEMPORAL = 4,
  // Temporal policy is not valid on an atomic read-modify-write operation.
  LOOM_CACHE_POLICY_ERROR_ATOMIC_TEMPORAL = 5,
  // Last-use policy cannot be requested at system scope.
  LOOM_CACHE_POLICY_ERROR_LAST_USE_SYSTEM_SCOPE = 6,
  // Bypass policy requires system scope.
  LOOM_CACHE_POLICY_ERROR_BYPASS_NON_SYSTEM_SCOPE = 7,
} loom_cache_policy_error_t;

// Non-owning view of an operation's advisory cache policy.
typedef struct loom_cache_policy_t {
  // Attribute storage borrowed from the operation. Resolved once when casting
  // so each field query only applies its generated index.
  const loom_attribute_t* attributes;
  // Generated field bindings, or NULL when the interface is absent.
  const loom_cache_policy_vtable_t* vtable;
} loom_cache_policy_t;

// Returns whether the operation implements CachePolicy.
static inline bool loom_cache_policy_isa(loom_cache_policy_t policy) {
  return policy.vtable != NULL;
}

// Returns the operation's CachePolicy view, or an empty view for nonmembers.
loom_cache_policy_t loom_cache_policy_cast(const loom_module_t* module,
                                           const loom_op_t* op);

// Returns the authored scope attribute, preserving optional absence. The
// generated interface owns the slot; verified consumers need no layout checks.
static inline loom_attribute_t loom_cache_policy_scope(
    loom_cache_policy_t policy) {
  return policy.vtable &&
                 policy.vtable->scope_attr_index != LOOM_ATTR_INDEX_NONE
             ? policy.attributes[policy.vtable->scope_attr_index]
             : loom_attr_absent();
}

// Returns the authored temporal attribute, preserving optional absence.
static inline loom_attribute_t loom_cache_policy_temporal(
    loom_cache_policy_t policy) {
  return policy.vtable &&
                 policy.vtable->temporal_attr_index != LOOM_ATTR_INDEX_NONE
             ? policy.attributes[policy.vtable->temporal_attr_index]
             : loom_attr_absent();
}

// Returns true when |scope| is a known loom_cache_scope_t value.
bool loom_cache_scope_is_valid(uint8_t scope);

// Returns true when |temporal| is a known loom_cache_temporal_t value.
bool loom_cache_temporal_is_valid(uint8_t temporal);

// Validates a complete cache policy for a concrete memory operation kind.
loom_cache_policy_error_t loom_cache_policy_validate(
    uint8_t scope, uint8_t temporal, loom_cache_policy_access_t access);

// Verifies the paired presence and compatibility of an operation's CachePolicy
// fields. Called after structural verification has established attribute kinds.
iree_status_t loom_cache_policy_verify(const loom_module_t* module,
                                       const loom_op_t* op,
                                       loom_cache_policy_access_t access,
                                       iree_diagnostic_emitter_t emitter);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_OPS_CACHE_H_
