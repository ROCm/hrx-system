// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target facts owned by one concrete compiler function version.

#ifndef LOOM_TARGET_FUNCTION_VERSION_H_
#define LOOM_TARGET_FUNCTION_VERSION_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/function_version.h"
#include "loom/target/facts.h"
#include "loom/target/loop_pipeline.h"
#include "loom/target/resolved_target.h"

#ifdef __cplusplus
extern "C" {
#endif

// Compilation-local target-context position carried by function versions.
//
// The ordinal has no IR or serialization representation. Equal ordinals in
// one function-version owner identify the same resolved target context.
typedef uint16_t loom_target_context_ordinal_t;
#define LOOM_TARGET_CONTEXT_ORDINAL_INVALID \
  ((loom_target_context_ordinal_t)UINT16_MAX)

typedef struct loom_low_memory_access_map_t loom_low_memory_access_map_t;
typedef struct loom_low_loop_execution_map_t loom_low_loop_execution_map_t;
typedef struct loom_pipeline_entry_binding_t loom_pipeline_entry_binding_t;

typedef enum loom_target_function_representation_flag_bits_e {
  // At least one callable, CFG, or LoopLike boundary carries vector packets
  // materialized by the shared boundary projection driver.
  LOOM_TARGET_FUNCTION_REPRESENTATION_FLAG_VECTOR_PACKET_BOUNDARIES = 1u << 0,
  // The projected call graph enters this version from an independent worker
  // scope. After outlining, that call names the entire strand body.
  LOOM_TARGET_FUNCTION_REPRESENTATION_FLAG_WORKER_CALLEE = 1u << 1,
  // The outliner extracted this body from a lexical worker region.
  LOOM_TARGET_FUNCTION_REPRESENTATION_FLAG_OUTLINED_WORKER = 1u << 2,
  // The named worker's scalar arguments bind before scheduling its loops.
  LOOM_TARGET_FUNCTION_REPRESENTATION_FLAG_BOUND_WORKER = 1u << 3,
} loom_target_function_representation_flag_bits_t;
typedef uint8_t loom_target_function_representation_flags_t;

typedef struct loom_target_function_version_t {
  // Generic compiler function-version base. Must remain the first field.
  loom_function_version_t base;

  // Authored target witness name used for diagnostics and reports. Empty when
  // the function had no authored target.
  iree_string_view_t authored_target_name;

  // Optional fact requirement projected from a concrete authored target.
  // NULL when targetless or authored against a target.decl context.
  const loom_target_facts_t* target_requirement_facts;

  // Exact invocation context inherited by retained semantic callees.
  //
  // The provider remains paired with the profile projection and authored
  // target requirement so artifact boundaries can materialize the target
  // without rediscovering its family. Its facts exclude function-local ABI or
  // export overlays.
  loom_resolved_target_t resolved_target;

  // Stable compilation-local identity of |resolved_target|. Erasing function
  // versions can leave gaps in the ordinal space.
  loom_target_context_ordinal_t target_context_ordinal;

  // Compiler-owned representation facts retained across function replacement.
  loom_target_function_representation_flags_t representation_flags;

  // True when the live function's authored target definition is an exact IR
  // witness for |resolved_target|.
  bool authored_target_is_exact;

  // Non-NULL function target facts used to compile this version, including
  // its function-local ABI and export contract.
  const loom_target_facts_t* function_target_facts;

  // Applied source schedules retained across lowering and separate emit calls.
  loom_source_loop_pipeline_list_t loop_pipelines;

  // Captured source memory proofs bound to current Low packet effects.
  loom_low_memory_access_map_t* memory_accesses;

  // Captured source loop execution proofs bound to current Low controls.
  loom_low_loop_execution_map_t* loop_execution;

  // Source-independent execution lifetime and role of a projected pipeline
  // entry. NULL for ordinary functions. Shared scope storage belongs to this
  // compilation; independent module projection clones it once per scope.
  const loom_pipeline_entry_binding_t* pipeline_entry;
} loom_target_function_version_t;

// Static identity for target-refined function versions.
extern const loom_function_version_type_t loom_target_function_version_type;

// Returns |version| as a target-refined version, or NULL for another type.
static inline loom_target_function_version_t* loom_target_function_version_cast(
    loom_function_version_t* version) {
  return version != NULL && version->type == &loom_target_function_version_type
             ? (loom_target_function_version_t*)version
             : NULL;
}

// Returns |version| as a target-refined version, or NULL for another type.
static inline const loom_target_function_version_t*
loom_target_function_version_const_cast(
    const loom_function_version_t* version) {
  return version != NULL && version->type == &loom_target_function_version_type
             ? (const loom_target_function_version_t*)version
             : NULL;
}

// Returns function target facts carried by |version|, or NULL for another type.
static inline const loom_target_facts_t*
loom_target_function_version_target_facts(
    const loom_function_version_t* version) {
  const loom_target_function_version_t* target_version =
      loom_target_function_version_const_cast(version);
  if (target_version == NULL) {
    return NULL;
  }
  return target_version->function_target_facts;
}

// Finds the target-refined version currently implemented by |function|.
loom_target_function_version_t* loom_target_function_version_list_find(
    const loom_function_version_list_t* list, loom_func_like_t function);

// Target-refined versions observed against one module symbol snapshot.
//
// Entries are indexed directly by module-local symbol ID. The snapshot
// covers the original symbol prefix. Appending symbols leaves its captured
// identities intact. Erasing, replacing, or compacting them invalidates it.
// Compiler version objects remain the semantic identity; this transient vector
// only reconciles them with one mutable module observation boundary.
typedef struct loom_target_function_version_snapshot_t {
  // Arena-owned pointer vector borrowing stable version handles by module
  // symbol ID.
  loom_function_version_t** version_handles_by_symbol;

  // Number of module symbols represented by |version_handles_by_symbol|.
  iree_host_size_t symbol_count;

  // Ordinal-space capacity required to index the surviving target contexts.
  // Includes gaps left by erased versions; zero when no target versions remain.
  iree_host_size_t target_context_capacity;
} loom_target_function_version_snapshot_t;

// Observes |function_versions| against the current |module| symbol table.
//
// Construction is O(symbol_count + version_count). The returned snapshot is
// allocated from |arena| and remains valid while its captured symbols retain
// their identities. Each target-refined version must name a distinct live
// function symbol in |module|; inconsistent version state returns
// IREE_STATUS_FAILED_PRECONDITION.
iree_status_t loom_target_function_version_snapshot_build(
    const loom_module_t* module,
    const loom_function_version_list_t* function_versions,
    iree_arena_allocator_t* arena,
    loom_target_function_version_snapshot_t* out_snapshot);

// Returns the stable generic version handle observed at |symbol_id|, or NULL.
//
// The handle may be transferred to a replacement function after the snapshot
// is no longer used. Target-family facts remain immutable.
static inline loom_function_version_t*
loom_target_function_version_snapshot_handle_at(
    const loom_target_function_version_snapshot_t* snapshot,
    loom_symbol_id_t symbol_id) {
  return snapshot->version_handles_by_symbol != NULL
             ? snapshot->version_handles_by_symbol[symbol_id]
             : NULL;
}

// Returns an immutable target-refined view observed at |symbol_id|, or NULL.
static inline const loom_target_function_version_t*
loom_target_function_version_snapshot_at(
    const loom_target_function_version_snapshot_t* snapshot,
    loom_symbol_id_t symbol_id) {
  return loom_target_function_version_const_cast(
      loom_target_function_version_snapshot_handle_at(snapshot, symbol_id));
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_FUNCTION_VERSION_H_
