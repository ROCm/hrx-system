// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Target-low source legality verification.
//
// This verifier checks the source boundary before planning and executable
// operations against the selected representation before lowering. It gives
// target-family providers a hook to accept, reject, or report on
// target-owned source contracts such as memory-addressing forms, packed dot, or
// matrix ops. Providers are refinement points; table-driven lowering rules are
// still the source of truth for whether a source op can be selected.
// User IR failures are reported through structured backend diagnostics;
// infrastructure and compiler-configuration failures are returned as status.

#ifndef LOOM_TARGET_LOW_LEGALITY_H_
#define LOOM_TARGET_LOW_LEGALITY_H_

#include "iree/base/api.h"
#include "loom/codegen/low/descriptor_scope.h"
#include "loom/error/emitter.h"
#include "loom/error/parameter.h"
#include "loom/ir/ir.h"
#include "loom/ops/op_defs.h"
#include "loom/target/contract.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/target/types.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_target_low_legality_context_t
    loom_target_low_legality_context_t;
typedef struct loom_target_low_legality_provider_t
    loom_target_low_legality_provider_t;
typedef struct loom_local_value_domain_t loom_local_value_domain_t;
typedef struct loom_view_region_table_t loom_view_region_table_t;
typedef struct loom_storage_access_scope_t loom_storage_access_scope_t;

typedef enum loom_target_low_legality_diagnostic_flag_bits_e {
  // Emit target source-memory decision remarks from providers that support
  // them, including access, cache-policy, and prefetch selection.
  LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_MEMORY_ACCESS = 1u << 0,
  // Emit source-to-low operand-form selection remarks from targets that
  // support them.
  LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_OPERAND_FORM = 1u << 1,
  // All target-low legality diagnostic flags known to this header.
  LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_ALL =
      LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_MEMORY_ACCESS |
      LOOM_TARGET_LOW_LEGALITY_DIAGNOSTIC_OPERAND_FORM,
} loom_target_low_legality_diagnostic_flag_bits_t;
typedef uint32_t loom_target_low_legality_diagnostic_flags_t;

typedef enum loom_target_low_structural_legality_flag_bits_e {
  // Source SCF regions are still legal in the caller's current phase. CFG-mode
  // source-to-low leaves this unset and requires an explicit structural
  // lowering pass before executable target-low lowering.
  LOOM_TARGET_LOW_STRUCTURAL_LEGALITY_ALLOW_SOURCE_SCF = 1u << 0,
  // Source CFG may still be transformed before the final source-to-low
  // boundary. Target legalization permits it; source-to-low requires the
  // selected representation to support the remaining control flow.
  LOOM_TARGET_LOW_STRUCTURAL_LEGALITY_ALLOW_SOURCE_CFG = 1u << 1,
  // All structural legality flags known to this header.
  LOOM_TARGET_LOW_STRUCTURAL_LEGALITY_ALL =
      LOOM_TARGET_LOW_STRUCTURAL_LEGALITY_ALLOW_SOURCE_SCF |
      LOOM_TARGET_LOW_STRUCTURAL_LEGALITY_ALLOW_SOURCE_CFG,
} loom_target_low_structural_legality_flag_bits_t;
typedef uint32_t loom_target_low_structural_legality_flags_t;

// Bitset of built-in dialect ids a target-low legality provider can handle.
typedef uint64_t loom_target_low_legality_builtin_dialect_bits_t;

// Returns true if |bits| contains |dialect_id|.
static inline bool loom_target_low_legality_builtin_dialect_bits_contain(
    loom_target_low_legality_builtin_dialect_bits_t bits, uint8_t dialect_id) {
  return dialect_id < 64 && iree_any_bit_set(bits, UINT64_C(1) << dialect_id);
}

typedef iree_status_t (*loom_target_low_legality_try_op_fn_t)(
    const loom_target_low_legality_provider_t* provider,
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    bool* out_handled);

typedef bool (*loom_target_low_legality_type_supported_fn_t)(
    void* user_data, const loom_module_t* module, loom_type_t type);

typedef struct loom_target_low_legality_type_supported_callback_t {
  // Optional callback reporting target-owned source types that can be mapped to
  // target-low values by the selected lowering policy.
  loom_target_low_legality_type_supported_fn_t fn;
  // Caller-owned payload passed to |fn|.
  void* user_data;
} loom_target_low_legality_type_supported_callback_t;

typedef struct loom_target_low_legality_defer_missing_contract_callback_t {
  // Returns whether source planning can defer a missing target recipe until
  // materialization demand is established. This includes unsupported recipes
  // with structured diagnostics; invalid IR and terminal rejections remain
  // immediate errors.
  // The owner retains any structured rejection for a later required value.
  iree_status_t (*fn)(void* user_data, const loom_op_t* op,
                      const loom_target_contract_query_result_t* result,
                      bool* out_deferred);
  // Borrowed source-planning owner passed to |fn|.
  void* user_data;
} loom_target_low_legality_defer_missing_contract_callback_t;

struct loom_target_low_legality_provider_t {
  // Stable provider name available to callbacks when emitting diagnostics.
  iree_string_view_t name;
  // Explicit target applicability enforced before function-local callbacks.
  loom_low_descriptor_scope_t scope;
  // Built-in source dialect ids this provider can answer.
  loom_target_low_legality_builtin_dialect_bits_t builtin_dialect_bits;
  // Attempts to verify one source op within the declared scope. Sets
  // |out_handled| false when the source op does not belong to this provider.
  loom_target_low_legality_try_op_fn_t try_verify_op;
};

typedef struct loom_target_low_legality_provider_list_t {
  // Total number of values in the list.
  iree_host_size_t count;
  // Value list or NULL if no values.
  const loom_target_low_legality_provider_t* const* values;
} loom_target_low_legality_provider_list_t;

// Creates a source legality provider list from borrowed storage.
static inline loom_target_low_legality_provider_list_t
loom_target_low_legality_provider_list_make(
    const loom_target_low_legality_provider_t* const* values,
    iree_host_size_t count) {
  loom_target_low_legality_provider_list_t list = {
      /*.count=*/count,
      /*.values=*/values,
  };
  return list;
}

// Returns an empty source legality provider list.
static inline loom_target_low_legality_provider_list_t
loom_target_low_legality_provider_list_empty(void) {
  loom_target_low_legality_provider_list_t list = {0};
  return list;
}

// Returns true if |list| has no source legality providers.
static inline bool loom_target_low_legality_provider_list_is_empty(
    loom_target_low_legality_provider_list_t list) {
  return list.count == 0;
}

typedef struct loom_target_low_legality_options_t {
  // Caller-owned source query snapshot. Its descriptors, analyses, arena and
  // target state remain valid throughout verification and subsequent queries.
  const loom_target_contract_query_environment_t* environment;
  // Catalog resolving compact diagnostic refs emitted by target contract
  // queries and target-owned legality providers.
  const loom_error_catalog_t* error_catalog;
  // Optional target-specific source legality providers.
  loom_target_low_legality_provider_list_t provider_list;
  // Optional contract query over the selected target lowering policy. This is
  // consulted before target-local providers so table-backed contracts stay the
  // source of truth for table-backed source-to-low emission.
  loom_target_contract_query_callback_t contract_query;
  // Optional source planner that can defer missing recipes until demand is
  // known. Domain, type, structural, and explicit rejection checks still run.
  loom_target_low_legality_defer_missing_contract_callback_t
      defer_missing_contract;
  // Optional target-owned source type mapping predicate. Missing keeps the
  // verifier limited to target-independent low-compatible types and registered
  // type semantics.
  loom_target_low_legality_type_supported_callback_t type_supported;
  // Optional complete admission query for source vector carriers.
  loom_target_vector_carrier_supported_callback_t
      source_vector_carrier_supported;
  // Optional source-vector carrier admission query for function arguments and
  // results. Missing uses |source_vector_carrier_supported|.
  loom_target_vector_carrier_supported_callback_t
      source_function_vector_carrier_supported;
  // Structural source forms permitted by the caller's current phase.
  loom_target_low_structural_legality_flags_t structural_legality_flags;
  // Optional target-specific feedback diagnostics to emit during source
  // legality. Zero keeps legality quiet except for errors and provider-owned
  // mandatory contract remarks.
  loom_target_low_legality_diagnostic_flags_t diagnostic_flags;
  // Structured diagnostic emitter for user legality failures and remarks.
  iree_diagnostic_emitter_t emitter;
  // Maximum number of errors to emit before aborting the walk. Zero means no
  // limit.
  uint32_t max_errors;
} loom_target_low_legality_options_t;

typedef struct loom_target_low_legality_result_t {
  // Number of error diagnostics emitted.
  uint32_t error_count;
  // Number of remark diagnostics emitted.
  uint32_t remark_count;
} loom_target_low_legality_result_t;

typedef enum loom_target_low_legality_scope_e {
  // Checks the signature, control-flow form, and operations together.
  LOOM_TARGET_LOW_LEGALITY_FUNCTION,
  // Checks the signature and control-flow form before representation planning.
  LOOM_TARGET_LOW_LEGALITY_BOUNDARY,
  // Checks operations using the same environment after representation planning.
  LOOM_TARGET_LOW_LEGALITY_BODY,
} loom_target_low_legality_scope_t;

// Checks source legality in |options->environment|. Targets that observe
// representations split verification at the point where observation completes.
// Every executable contract query, including a retained rejection, sees the
// same representation as selection. User errors are emitted and counted in
// |out_result|. Infrastructure failures return a non-OK status.
iree_status_t loom_target_low_verify_function_legality(
    const loom_target_low_legality_options_t* options,
    loom_target_low_legality_scope_t scope,
    loom_target_low_legality_result_t* out_result);

// Borrows the same source snapshot and target state used by contract queries.
const loom_target_contract_query_environment_t*
loom_target_low_legality_environment(
    const loom_target_low_legality_context_t* context);

// Returns the source module being checked.
const loom_module_t* loom_target_low_legality_module(
    const loom_target_low_legality_context_t* context);

// Returns the function being checked.
loom_func_like_t loom_target_low_legality_function(
    const loom_target_low_legality_context_t* context);

// Returns the checked function's symbol name, or a placeholder when the
// checked subject is not a named function-like op.
iree_string_view_t loom_target_low_legality_function_name(
    const loom_target_low_legality_context_t* context);

// Returns the selected target bundle.
const loom_target_bundle_t* loom_target_low_legality_bundle(
    const loom_target_low_legality_context_t* context);

// Returns the typed target facts selected for this legality check.
const loom_target_facts_t* loom_target_low_legality_target_facts(
    const loom_target_low_legality_context_t* context);

// Returns the selected low descriptor set.
const loom_low_descriptor_set_t* loom_target_low_legality_descriptor_set(
    const loom_target_low_legality_context_t* context);

// Returns the machine schedule model selected with the descriptor set.
const loom_low_schedule_model_t* loom_target_low_legality_schedule_model(
    const loom_target_low_legality_context_t* context);

// Returns source value facts available to target-specific legality providers.
const loom_value_fact_table_t* loom_target_low_legality_fact_table(
    const loom_target_low_legality_context_t* context);

// Returns the source snapshot's demand scope for reference/access analysis.
loom_storage_access_scope_t* loom_target_low_legality_storage_access(
    const loom_target_low_legality_context_t* context);

// Returns the active value domain owned by the shared function analysis.
loom_local_value_domain_t* loom_target_low_legality_value_domain(
    const loom_target_low_legality_context_t* context);

// Returns the shared analyzed view-region table.
const loom_view_region_table_t* loom_target_low_legality_view_regions(
    const loom_target_low_legality_context_t* context);

// Returns the source query owner's arena. Analysis storage remains valid for
// the source snapshot, including queries after this legality check returns.
iree_arena_allocator_t* loom_target_low_legality_scratch_arena(
    loom_target_low_legality_context_t* context);

// Returns function-local target state for |key|, allocating zeroed storage on
// first use.
//
// Keys must be target-owned static addresses. Reusing a key with a different
// data length is an internal provider error. The returned storage is shared
// with contract queries and remains valid for the caller's source snapshot.
iree_status_t loom_target_low_legality_get_or_allocate_target_state(
    loom_target_low_legality_context_t* context, const void* key,
    iree_host_size_t data_length, void** out_data);

// Returns the optional feedback diagnostics requested by the caller.
loom_target_low_legality_diagnostic_flags_t
loom_target_low_legality_diagnostic_flags(
    const loom_target_low_legality_context_t* context);

// Emits a generated structured legality diagnostic.
iree_status_t loom_target_low_legality_emit_error_ref(
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    loom_error_ref_t error_ref, const loom_diagnostic_param_t* params,
    iree_host_size_t param_count);

// Emits ERR_BACKEND_017 for a target memory-access selection decision.
iree_status_t loom_target_low_legality_record_memory_access(
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    iree_string_view_t memory_space, iree_string_view_t operation_kind,
    iree_string_view_t packet_key, iree_string_view_t address_form,
    iree_string_view_t dynamic_term_kind, iree_string_view_t fallback_reason,
    iree_string_view_t decision, int64_t static_offset_bytes,
    uint32_t element_bytes, uint32_t vector_lanes,
    uint32_t dynamic_stride_bytes, uint32_t vector_lane_stride_bytes);

// Emits ERR_BACKEND_040 for a source memory cache-policy decision.
iree_status_t loom_target_low_legality_record_memory_cache_policy(
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    iree_string_view_t memory_space, iree_string_view_t operation_kind,
    iree_string_view_t cache_scope, iree_string_view_t cache_temporal,
    iree_string_view_t decision_key, iree_string_view_t decision,
    iree_string_view_t encoding_key, bool scope_attr_present,
    int64_t scope_attr, bool th_attr_present, int64_t th_attr,
    bool nt_attr_present, int64_t nt_attr);

// Emits ERR_BACKEND_041 for a source memory prefetch decision.
iree_status_t loom_target_low_legality_record_memory_prefetch(
    loom_target_low_legality_context_t* context, const loom_op_t* op,
    iree_string_view_t memory_space, iree_string_view_t prefetch_intent,
    iree_string_view_t prefetch_locality, iree_string_view_t decision_key,
    iree_string_view_t decision, iree_string_view_t packet_key,
    int64_t immediate_offset, uint32_t scalar_byte_offset,
    iree_string_view_t dynamic_index_kind, uint32_t count);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_LOW_LEGALITY_H_
