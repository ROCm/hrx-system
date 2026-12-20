// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Source-memory matching and address materialization for generated lowering
// rules.

#ifndef LOOM_CODEGEN_LOW_LOWER_RULE_SOURCE_MEMORY_H_
#define LOOM_CODEGEN_LOW_LOWER_RULE_SOURCE_MEMORY_H_

#include "iree/base/api.h"
#include "loom/codegen/low/lower/rules.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct loom_low_lower_rule_match_context_t
    loom_low_lower_rule_match_context_t;

// Match, demand, and emit the same base. BUFFER constrains the root's type
// without changing which address the canonical displacement is relative to.
static inline loom_value_id_t loom_low_lower_rule_source_memory_address_base(
    const loom_low_lower_source_memory_address_materializer_t* materializer,
    const loom_low_source_memory_access_plan_t* access) {
  return materializer->base_kind ==
                 LOOM_LOW_LOWER_SOURCE_MEMORY_ADDRESS_BASE_VIEW
             ? loom_low_source_memory_access_base_view_value_id(access)
             : loom_low_source_memory_access_address_value_id(access);
}

static inline const loom_low_lower_source_memory_integer_conversion_t*
loom_low_lower_rule_address_conversion(
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_source_memory_address_materializer_t* materializer,
    loom_scalar_type_t type) {
  const uint8_t index = materializer->conversion_index;
  return &rule_set->source_memory_address_conversions[index]
              .integer_conversions[type - LOOM_SCALAR_TYPE_I1];
}

// Each fixed-width input needs the declared conversion into this coordinate.
static inline bool loom_low_lower_rule_address_accepts_integer(
    const loom_low_lower_rule_set_t* rule_set,
    const loom_low_lower_source_memory_address_materializer_t* materializer,
    loom_scalar_type_t type, uint64_t features) {
  const loom_low_lower_source_memory_integer_conversion_t* conversion =
      loom_low_lower_rule_address_conversion(rule_set, materializer, type);
  return conversion->descriptor_ref != LOOM_LOW_LOWER_DESCRIPTOR_REF_NONE &&
         (conversion->required_features & ~features) == 0;
}

// Selects the producer-retained complete byte offset when this recipe accepts
// it and it replaces a multi-term reconstruction. Single canonical terms keep
// their native scale/displacement opportunities. Canonical analysis and memory
// effects are independent of this materialization choice.
static inline bool loom_low_lower_rule_source_memory_reuses_view_base(
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access) {
  return iree_any_bit_set(source_memory->flags,
                          LOOM_LOW_LOWER_SOURCE_MEMORY_FLAG_REUSE_VIEW_BASE) &&
         access->dynamic_term_count > 1 &&
         access->dynamic_term_count == access->dynamic_view_base_term_count &&
         access->dynamic_view_base_value_id != LOOM_VALUE_ID_INVALID;
}

// Returns the static contribution outside the selected SSA view base.
static inline int64_t loom_low_lower_rule_source_memory_residual_byte_offset(
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access) {
  return access->static_byte_offset -
         (loom_low_lower_rule_source_memory_reuses_view_base(source_memory,
                                                             access)
              ? access->dynamic_view_base_value_static_byte_offset
              : 0);
}

// Keep a group that fits around zero free of a base adjustment. Otherwise
// center the base in an aligned window so the instruction uses its whole
// signed range. Memory effects and range proofs use the canonical offset.
static inline int64_t loom_low_lower_rule_source_memory_static_byte_offset(
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access) {
  const int64_t residual =
      loom_low_lower_rule_source_memory_residual_byte_offset(source_memory,
                                                             access);
  if (!source_memory->shared_displacement_bit_count) {
    return residual;
  }
  const int64_t window = INT64_C(1)
                         << source_memory->shared_displacement_bit_count;
  if (residual >= -window / 2 && residual < window / 2 &&
      access->minimum_shared_displacement_bits <
          source_memory->shared_displacement_bit_count) {
    return residual;
  }
  return (residual & (window - 1)) - window / 2;
}

typedef struct loom_low_lower_rule_source_memory_state_t {
  // Source op whose canonical access is retained in this state.
  const loom_op_t* source_op;
  // True after canonical source-memory planning has been attempted.
  bool plan_attempted;
  // Smallest alignment admitting an otherwise eligible transfer, or zero.
  uint16_t required_alignment;
  // Accepted plan, borrowed from observation or resolved in storage.
  const loom_low_source_memory_access_plan_t* access;
  // Caller-owned space for standalone planning or a displaced root.
  loom_low_source_memory_access_plan_t* storage;
  // Optional caller-owned axis storage used by read-only fragment legality.
  loom_low_source_memory_axis_byte_stride_t* axis_byte_strides;
  // Observed access or rejection in selection order, when available.
  const struct loom_low_lower_source_memory_record_t* record;
  // Body legality looks up the exact operation on its first memory guard.
  const struct loom_low_lower_source_graph_node_index_t* memory_records;
  // Exact source-access rejection facts when planning did not succeed.
  loom_low_source_memory_access_diagnostic_t diagnostic;
} loom_low_lower_rule_source_memory_state_t;

// Initializes source-memory match state for one source op.
void loom_low_lower_rule_source_memory_state_initialize(
    const loom_op_t* source_op,
    const struct loom_low_lower_source_memory_record_t* record,
    loom_low_source_memory_access_plan_t* access_plan_storage,
    loom_low_lower_rule_source_memory_state_t* out_state);

typedef struct loom_low_lower_rule_source_memory_match_t {
  // True when at least one emit row carries a source-memory contract.
  bool has_source_memory;
  // True when every source-memory shape constraint matched, independent of
  // complete-address materialization constraints.
  bool constraints_compatible;
  // True when every source-memory and complete-address constraint matched.
  bool all_emits_match;
  // First diagnostic row selected by a rejected source-memory emit.
  uint16_t diagnostic_index;
  // Alignment sufficient for every emit if that is the only miss, or zero.
  uint16_t required_alignment;
} loom_low_lower_rule_source_memory_match_t;

// Returns the source-memory-plan alignment used by generated diagnostics.
iree_status_t loom_low_lower_rule_source_memory_minimum_alignment(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_op_t* source_op, uint32_t* out_alignment);

// Returns true when |memory_space| is present in the generated mask.
bool loom_low_lower_rule_memory_space_matches(
    loom_low_lower_memory_space_mask_t memory_space_mask,
    loom_value_fact_memory_space_t memory_space);

// Returns the first unsatisfied source-memory constraint, or REASON_COUNT.
// Address materialization is checked separately on the selected emit.
loom_low_source_memory_rejection_reason_t
loom_low_lower_rule_source_memory_rejection_reason(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_lower_source_memory_shape_t* source_memory_shape,
    const loom_low_source_memory_access_plan_t* source_memory_access,
    loom_low_source_memory_access_rejection_flags_t access_rejection_bits);

// Matches every source-memory emit attached to |rule|.
iree_status_t loom_low_lower_rule_source_memory_emits_match(
    const loom_low_lower_rule_match_context_t* match_context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_rule_t* rule,
    loom_low_lower_rule_source_memory_match_t* out_match);

// Resolves one canonical dynamic address term in the descriptor-declared byte
// arithmetic carrier. Fixed-width source integers use the selected memory
// contract's numeric conversion before the term is consumed directly by a
// target descriptor.
iree_status_t loom_low_lower_rule_materialize_source_memory_dynamic_term(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* source_memory_access,
    uint8_t term_ordinal, loom_value_id_t* out_value_id);

// One selected carried value replacing an otherwise materialized canonical
// byte term. An invalid value omits the term from a deferred initializer. The
// selected byte-offset binding owns the replacement.
typedef struct loom_low_lower_source_memory_term_replacement_t {
  // Low value equal to the complete canonical term in bytes, or INVALID to
  // omit the term.
  loom_value_id_t value_id;
  // Dynamic-term ordinal replaced by |value_id|.
  uint8_t term_ordinal;
} loom_low_lower_source_memory_term_replacement_t;

// Selects the retained source term used to materialize one canonical term.
// |excluded_mask| prevents a realization containing replaced terms, and
// |retained_mask| prevents overlap with an already selected component.
const loom_low_source_memory_dynamic_term_t*
loom_low_lower_rule_source_memory_select_materialized_term(
    const loom_low_lower_context_t* context,
    const loom_low_source_memory_access_plan_t* source_memory_access,
    uint8_t term_ordinal, uint16_t excluded_mask, uint16_t retained_mask,
    uint16_t* out_materialized_mask);

// Materializes the invariant stride suffix of one canonical byte term in the
// target-selected offset carrier. The term must have at least one stride value.
iree_status_t loom_low_lower_rule_materialize_source_memory_term_stride(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_source_memory_byte_offset_materializer_t* materializer,
    const loom_low_source_memory_dynamic_term_t* term, loom_type_t offset_type,
    loom_value_id_t* out_value_id);

// Materializes the byte offset in the declared carrier. Unless |complete|,
// the selected instruction's static displacement is excluded. This preserves
// both the bias of a retained view base and any shared window adjustment.
iree_status_t loom_low_lower_rule_materialize_source_memory_byte_offset(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* source_memory_access,
    bool complete,
    const loom_low_lower_source_memory_term_replacement_t* replacement,
    loom_value_id_t* out_value_id);

// Resolves a generated source-memory arithmetic descriptor against the active
// target profile. Planning may retain the result for deferred emission.
iree_status_t loom_low_lower_rule_source_memory_resolve_materializer_descriptor(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set,
    loom_low_lower_descriptor_ref_t descriptor_ref,
    loom_low_lower_resolved_descriptor_t* out_descriptor);

// Emits one previously resolved source-memory arithmetic descriptor. The
// generated contract owns result ties; bits in |consumable_operand_mask| allow
// the corresponding operands to be consumed without defensive copies.
iree_status_t loom_low_lower_rule_source_memory_emit_resolved_op(
    loom_low_lower_context_t* context,
    const loom_low_lower_resolved_descriptor_t* descriptor,
    loom_value_id_t* operands, uint16_t operand_count,
    uint16_t consumable_operand_mask, loom_type_t result_type,
    loom_named_attr_slice_t attributes, loom_location_id_t location,
    loom_value_id_t* out_value_id);

// Low values shared within one block by address operands with the same
// canonical dynamic byte sum, arithmetic recipe and coordinate carrier.
typedef struct loom_low_lower_rule_coordinate_binding_t {
  // Smallest static byte contribution among the planned uses.
  int64_t minimum_bias;
  // Bias already present in the mapped prefix, in bytes.
  int64_t prefix_bias;
  // Source SSA prefix, or INVALID for reconstruction from canonical terms.
  loom_value_id_t prefix;
  // Materialized dynamic coordinate including the prefix bias.
  loom_value_id_t dynamic_value;
  // Signed distance in coordinate units, or zero before the first step.
  int64_t displacement;
  // Shifted integer coordinate, or constant step for a typed pointer.
  loom_value_id_t displaced_value;
  // Coordinate at the smallest displacement, shared across typed pointers.
  loom_value_id_t minimum_coordinate;
  // Exact add descriptor including any no-wrap promise, or NONE for a step.
  loom_low_lower_descriptor_ref_t add_descriptor_ref;
} loom_low_lower_rule_coordinate_binding_t;

// A single physical position shared by different pointee types in a block.
typedef struct loom_low_lower_rule_address_origin_t {
  // Static byte contribution to the first materialized pointer.
  int64_t bias;
  // Dominating typed pointer or buffer base, or INVALID before publication.
  loom_value_id_t address;
  // Converts |address| to a buffer base, or NONE after the conversion.
  loom_low_lower_descriptor_ref_t to_base_descriptor_ref;
} loom_low_lower_rule_address_origin_t;

typedef struct loom_low_lower_rule_address_binding_t {
  // Arithmetic shared across storage roots in this block.
  loom_low_lower_rule_coordinate_binding_t* coordinate;
  // Only present when different typed recipes share this buffer root.
  loom_low_lower_rule_address_origin_t* origin;
  // Pointer at the minimum displacement for this root, or INVALID.
  loom_value_id_t address;
  // Advance from a buffer-relative address, or NONE for arithmetic alone.
  loom_low_lower_descriptor_ref_t advance_descriptor_ref;
  // Exact recipe of this typed address, including its coordinate stride.
  uint8_t materializer_ordinal;
} loom_low_lower_rule_address_binding_t;

// Materializes the complete target address using its planned semantic
// coordinate carrier. Descriptor register widths alone do not encode typed
// coordinates. When present, |binding| shares arithmetic with other uses of
// this recipe. Pointer reuse also requires the same storage root. Memory
// effects and the range proof always belong to the access.
iree_status_t loom_low_lower_rule_materialize_source_memory_address(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* source_memory_access,
    loom_low_lower_rule_address_binding_t* binding, loom_type_t coordinate_type,
    loom_value_id_t* out_value_id);

// Materializes a selected view-axis stride in element units, using the same
// integer carrier and conversions as its source-memory address recipe.
iree_status_t loom_low_lower_rule_materialize_source_memory_element_stride(
    loom_low_lower_context_t* context,
    const loom_low_lower_rule_set_t* rule_set, const loom_op_t* source_op,
    const loom_low_lower_source_memory_t* source_memory,
    const loom_low_source_memory_access_plan_t* access, uint8_t axis,
    loom_type_t coordinate_type, loom_value_id_t* out_value_id);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_CODEGEN_LOW_LOWER_RULE_SOURCE_MEMORY_H_
