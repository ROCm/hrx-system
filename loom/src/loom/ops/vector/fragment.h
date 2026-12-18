// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Matrix-fragment interpretation facts for vector values.
//
// vector.fragment keeps the physical vector type intact and records how that
// vector should be interpreted by matrix-contract lowering. The operation is a
// fact boundary: dense fragments carry only role and logical matrix shape,
// while encoded fragments carry their current payload schema and ordinary
// auxiliary SSA operands for scales, tables, sparse metadata, and online state.
// Load-boundary preparation can retain an exact source schema separately from
// the native payload schema consumed by later operations.

#ifndef LOOM_OPS_VECTOR_FRAGMENT_H_
#define LOOM_OPS_VECTOR_FRAGMENT_H_

#include "iree/base/api.h"
#include "loom/ir/attribute.h"
#include "loom/ir/module.h"
#include "loom/ops/encoding/auxiliary.h"
#include "loom/ops/vector/ops.h"
#include "loom/util/fact_table.h"

#ifdef __cplusplus
extern "C" {
#endif

// Raw extension payload tag used for vector fragment facts.
enum loom_vector_fragment_fact_payload_tag_e {
  LOOM_VECTOR_FRAGMENT_FACT_PAYLOAD_TAG_FRAGMENT = 1,
};

// Fragment role bitset values. Keep these in the same order as the generated
// vector.fragment role enum so role -> bit conversion is a shift.
typedef enum loom_vector_fragment_role_flag_bits_e {
  LOOM_VECTOR_FRAGMENT_ROLE_FLAG_LHS = 1u << LOOM_VECTOR_ROLE_LHS,
  LOOM_VECTOR_FRAGMENT_ROLE_FLAG_RHS = 1u << LOOM_VECTOR_ROLE_RHS,
  LOOM_VECTOR_FRAGMENT_ROLE_FLAG_INIT = 1u << LOOM_VECTOR_ROLE_INIT,
  LOOM_VECTOR_FRAGMENT_ROLE_FLAG_RESULT = 1u << LOOM_VECTOR_ROLE_RESULT,
} loom_vector_fragment_role_flag_bits_t;

typedef uint32_t loom_vector_fragment_role_flags_t;

// Fragment fact bitset values.
typedef enum loom_vector_fragment_fact_flag_bits_e {
  // The fragment carries a known current payload schema.
  LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_SCHEMA = 1u << 0,
  // The current payload schema is an exact static storage-schema encoding.
  LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_STATIC_SCHEMA = 1u << 1,
  // The payload is already in native target-fragment storage order.
  LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_NATIVE_STORAGE = 1u << 2,
  // The current payload schema is named by an explicit SSA value.
  LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_SCHEMA_VALUE = 1u << 3,
  // The payload was prepared from an exact static source storage schema.
  LOOM_VECTOR_FRAGMENT_FACT_FLAG_HAS_SOURCE_STATIC_SCHEMA = 1u << 4,
  // Every payload element is integer zero or floating-point positive zero.
  LOOM_VECTOR_FRAGMENT_FACT_FLAG_ALL_ZERO = 1u << 5,
} loom_vector_fragment_fact_flag_bits_t;

typedef uint32_t loom_vector_fragment_fact_flags_t;

// Compact fragment facts attached to the result of vector.fragment. The record
// is intentionally fixed-width and byte-comparable so fact joins can preserve
// equal fragments and drop mismatches without custom deep comparison.
typedef struct loom_vector_fragment_fact_t {
  // Bitset of loom_vector_fragment_fact_flag_bits_t values.
  loom_vector_fragment_fact_flags_t flags;

  // Bitset of loom_vector_fragment_role_flag_bits_t values.
  loom_vector_fragment_role_flags_t role_flags;

  // Schema SSA value when HAS_SCHEMA_VALUE is set.
  loom_value_id_t schema_value_id;

  // One-based static schema encoding ID when HAS_STATIC_SCHEMA is set.
  uint16_t static_schema_encoding_id;

  // One-based source schema encoding ID when HAS_SOURCE_STATIC_SCHEMA is set.
  uint16_t source_static_schema_encoding_id;

  // Number of logical matrix shape values stored in shape_value_ids. A full
  // word keeps the raw interned representation free of alignment padding.
  uint32_t shape_rank;

  // Logical shape SSA value IDs in source order. Rank-2 fragments use
  // [row, column]; rank-3 fragments use [block, row, column].
  loom_value_id_t shape_value_ids[3];

  // Explicit auxiliary SSA values keyed by vector auxiliary enum bits.
  loom_encoding_auxiliary_view_t auxiliary;

  // Static target-independent encoded operand facts when the schema is known.
  loom_value_fact_encoded_operand_schema_t encoded_operand;
} loom_vector_fragment_fact_t;
static_assert(sizeof(loom_vector_fragment_fact_t) <=
                  LOOM_VALUE_FACT_RAW_PAYLOAD_LENGTH_LIMIT,
              "fragment facts must fit in a raw fact payload");

// Resolved vector.fragment parameter dictionary.
typedef struct loom_vector_fragment_parameter_view_t {
  // True when the using dictionary contains a schema key.
  bool has_schema;

  // Schema SSA value associated with the schema key.
  loom_value_id_t schema_value_id;

  // Ordinal of the schema operand within parameter_values.
  uint16_t schema_parameter_ordinal;

  // Native issue interval, or LOOM_VALUE_ID_INVALID when absent.
  loom_value_id_t interval_value_id;

  // Auxiliary SSA values keyed by vector auxiliary enum bits.
  loom_encoding_auxiliary_view_t auxiliary;
} loom_vector_fragment_parameter_view_t;

// Returns the flag bit corresponding to |role|, or zero for invalid values.
loom_vector_fragment_role_flags_t loom_vector_fragment_role_flag(
    loom_vector_role_t role);

// Returns the fact role flags corresponding to |role|. Initial and result
// accumulators share the same physical fragment interpretation, so fact
// propagation canonicalizes both roles to the combined accumulator role set.
loom_vector_fragment_role_flags_t loom_vector_fragment_fact_role_flags(
    loom_vector_role_t role);

// Initializes |out_fact| to the unknown all-zero fragment fact.
void loom_vector_fragment_fact_initialize(
    loom_vector_fragment_fact_t* out_fact);

// Returns true when no fragment facts are known.
bool loom_vector_fragment_fact_is_unknown(loom_vector_fragment_fact_t fact);

// Returns true when |fact| describes an init/result matrix accumulator.
bool loom_vector_fragment_fact_is_accumulator_like(
    loom_vector_fragment_fact_t fact);

// Returns true when |fact| describes any matrix fragment role.
bool loom_vector_fragment_fact_has_matrix_shape(
    loom_vector_fragment_fact_t fact);

// Returns the optional leading block extent, or LOOM_VALUE_ID_INVALID for a
// rank-2 fragment or unsupported shape rank.
loom_value_id_t loom_vector_fragment_fact_block_value(
    loom_vector_fragment_fact_t fact);

// Returns the logical row extent, or LOOM_VALUE_ID_INVALID when the fragment
// shape rank is unsupported.
loom_value_id_t loom_vector_fragment_fact_row_value(
    loom_vector_fragment_fact_t fact);

// Returns the logical column/reduction extent, or LOOM_VALUE_ID_INVALID when
// the fragment shape rank is unsupported.
loom_value_id_t loom_vector_fragment_fact_column_value(
    loom_vector_fragment_fact_t fact);

// Returns true when fragment facts are byte-identical.
bool loom_vector_fragment_fact_equal(loom_vector_fragment_fact_t lhs,
                                     loom_vector_fragment_fact_t rhs);

// Returns true when two fragment facts share the same accumulator contract.
bool loom_vector_fragment_facts_match_accumulator_contract(
    loom_vector_fragment_fact_t lhs, loom_vector_fragment_fact_t rhs);

// Creates value facts carrying |fact| as a compact raw payload.
iree_status_t loom_vector_fragment_fact_make_value_facts(
    loom_fact_context_t* context, loom_vector_fragment_fact_t fact,
    loom_value_facts_t* out_facts);

// Queries compact fragment facts from |facts|.
bool loom_vector_fragment_fact_query_value_facts(
    const loom_fact_context_t* context, loom_value_facts_t facts,
    loom_vector_fragment_fact_t* out_fact);

// Queries the current payload storage schema described by |fact|. This is the
// schema consumed by operations using the fragment after any load-boundary
// preparation.
bool loom_vector_fragment_fact_query_payload_storage_schema(
    loom_vector_fragment_fact_t fact,
    loom_value_fact_storage_schema_t* out_schema);

// Returns the physical payload schema retained by an encoded vector or a
// matrix fragment, independently of the fragment's role and logical shape.
bool loom_vector_facts_query_payload_storage_schema(
    const loom_fact_context_t* context, loom_value_facts_t facts,
    loom_value_fact_storage_schema_t* out_schema);

// Queries the storage schema from which the current payload was prepared. An
// exact source schema is resolved through |module|; otherwise this aliases the
// current payload schema.
bool loom_vector_fragment_fact_query_source_storage_schema(
    const loom_module_t* module, loom_vector_fragment_fact_t fact,
    loom_value_fact_storage_schema_t* out_schema);

// Returns the optional issue interval by its canonical operand-dictionary
// ordinal, or LOOM_VALUE_ID_INVALID. The hint belongs to the defining op.
// Values carrying the same matrix interpretation can join across schedules.
loom_value_id_t loom_vector_fragment_interval(const loom_module_t* module,
                                              const loom_op_t* op);

// Resolves the matrix interpretation in a vector.fragment using dictionary
// into schema and dense auxiliary slots. Returns false and stores any unknown
// key spelling in |out_unknown_key|.
bool loom_vector_fragment_parameter_view_resolve(
    const loom_module_t* module, loom_value_slice_t parameter_values,
    loom_named_attr_slice_t parameter_names,
    loom_vector_fragment_parameter_view_t* out_view,
    iree_string_view_t* out_unknown_key);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_OPS_VECTOR_FRAGMENT_H_
