// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Core type definitions for the loom op infrastructure.
//
// This header defines the types that both hand-written and generated dialect
// code depend on: attributes, format elements, field descriptors, op vtables,
// and supporting enums. Generated per-dialect ops.h files include this header.
// Pass authors include the per-dialect ops.h, which transitively includes this.
//
// The op system is table-driven: each op kind has a vtable in .rodata
// containing format element arrays (4-byte instructions for the printer/parser
// interpreter), field descriptors, trait bits, and a B-string name. Adding ops
// adds .rodata tables, not .text code.

#ifndef LOOM_OPS_OP_DEFS_H_
#define LOOM_OPS_OP_DEFS_H_

#include "iree/base/api.h"
#include "loom/ir/attribute_schema.h"
#include "loom/ir/ir.h"
#include "loom/ir/semantics.h"
#include "loom/ir/type_constraint.h"
#include "loom/ir/types.h"
#include "loom/ops/attribute_accessors.h"
#include "loom/ops/builder.h"
#include "loom/ops/format.h"
#include "loom/ops/mutation.h"
#include "loom/ops/signature_flags.h"
#include "loom/ops/use_list.h"
#include "loom/util/bstring.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Value slices
//===----------------------------------------------------------------------===//

// A typed range of value IDs. Returned by variadic operand/result accessors
// and used by generic pass infrastructure. One type for all variadic fields
// across all ops.
typedef struct loom_value_slice_t {
  loom_value_id_t* values;
  uint16_t count;
} loom_value_slice_t;

// A typed range of region pointers. Returned by variadic region accessors.
typedef struct loom_region_slice_t {
  loom_region_t** regions;
  uint8_t count;
} loom_region_slice_t;

// A typed range of successor block pointers. Returned by variadic successor
// accessors on CFG terminators.
typedef struct loom_successor_slice_t {
  loom_block_t** blocks;
  uint8_t count;
} loom_successor_slice_t;

// Returns the value ID at |index| in the slice. |index| must be less than
// |slice.count|.
static inline loom_value_id_t loom_value_slice_get(loom_value_slice_t slice,
                                                   uint16_t index) {
  IREE_ASSERT(index < slice.count);
  return slice.values[index];
}

// Shared instance flags for fixed-width integer operations whose authored
// result must not wrap. Scalar and vector declarations use the same semantic
// values so generic analyses do not depend on either dialect's generated
// header.
typedef uint8_t loom_integer_overflow_flags_t;

enum loom_integer_overflow_flag_bits_e {
  // The mathematical result fits the signed result type.
  LOOM_INTEGER_OVERFLOW_FLAG_NSW = 1u << 0,
  // The mathematical result fits the unsigned result type.
  LOOM_INTEGER_OVERFLOW_FLAG_NUW = 1u << 1,
};

//===----------------------------------------------------------------------===//
// Semantic constraints
//===----------------------------------------------------------------------===//
//
// Constraints express relationships between an op's fields that the
// verifier checks. Each op's vtable points to an array of constraint
// entries. The verifier walks the array, interpreting each by kind.
//
// Per-op cost: 10 bytes .rodata per constraint, zero .text. Adding constraint
// kinds extends one shared interpreter, not every op's generated code.
//
// Field reference categories.
enum loom_field_category_e {
  LOOM_FIELD_OPERAND = 0,
  LOOM_FIELD_RESULT = 1,
  LOOM_FIELD_ATTR = 2,
  LOOM_FIELD_REGION = 3,
};

// Packs a (category, index) pair into a field reference.
#define LOOM_FIELD_REF(category, index) \
  ((loom_field_ref_t)(((category) << 6) | ((index) & 0x3F)))

// Extracts the category (0-3) from a packed field reference.
#define LOOM_FIELD_REF_CATEGORY(ref) ((ref) >> 6)

// Extracts the index (0-63) from a packed field reference.
#define LOOM_FIELD_REF_INDEX(ref) ((ref) & 0x3F)

// Constraint kinds for the table-driven constraint interpreter.
// Constraint relation: how values are compared.
enum loom_constraint_relation_e {
  // Every element of every listed field has the same property as the
  // first element of the first field. Despite the name, this is "all
  // elements equal the reference", not strict pairwise comparison.
  // Variadic fields are walked elementwise. Args: 1+ value fields.
  // Used by SameType, SameElementType, SameShape, SameEncoding,
  // RanksMatch.
  LOOM_RELATION_PAIRWISE_EQ = 0,

  // All elements of a single variadic value field share the same
  // property. Args: 1 variadic value field. Used by AllShapesMatch.
  LOOM_RELATION_ALL_SAME,

  // Every value in every listed field satisfies a type constraint.
  // The property slot stores a loom_type_constraint_t. Args: 1+ value
  // fields. Used by Has*Element and Has*Vector constraints.
  LOOM_RELATION_FIELD_SATISFIES,

  // Every entry block argument of a region satisfies a type constraint.
  // The property slot stores a loom_type_constraint_t. Args: (region field).
  // Used by BlockArgsSatisfy.
  LOOM_RELATION_REGION_ARGS_SATISFY,

  // An i64 attribute satisfies a relation-specific predicate stored in the
  // property slot. Args: (i64 attr field). Used by PositiveBitWidthAttr.
  LOOM_RELATION_ATTR_I64_PREDICATE,

  // An attribute literal payload kind matches the scalar element type of a
  // value field. Args: (attr field, value field). Used by
  // AttrMatchesElementType.
  LOOM_RELATION_ATTR_MATCHES_ELEMENT_TYPE,

  // The scalar or shaped element bit width of the first value field is
  // strictly ordered against the second value field. The property slot stores
  // the order predicate. Args: (checked value field, reference value field).
  // Used by ElementWidthGreaterThan and ElementWidthLessThan.
  LOOM_RELATION_ELEMENT_WIDTH_ORDER,

  // The scalar or shaped element bit width of the first value field is at least
  // the i64 attribute value. Args: (checked value field, i64 attr field). Used
  // by ElementWidthAtLeastAttr.
  LOOM_RELATION_ELEMENT_WIDTH_AT_LEAST_ATTR,

  // A static bit range described by offset and width i64 attributes fits within
  // the scalar or shaped element bit width of a value field. Args: (checked
  // value field, offset i64 attr field, width i64 attr field). Used by
  // BitRangeWithinElementWidth.
  LOOM_RELATION_BIT_RANGE_WITHIN_ELEMENT_WIDTH,

  // Two value fields have the same total bit count, allowing static and simple
  // symbolic dynamic shaped types. Args: (lhs value field, rhs value field).
  // Used by TotalBitCountEqual.
  LOOM_RELATION_TOTAL_BIT_COUNT_EQUAL,

  // A payload value field with a fixed bit-width attribute has the same static
  // bit count as a storage value field. The fourth arg is the value field used
  // for the mismatch diagnostic. Args: (payload value field, width i64 attr
  // field, storage value field, diagnostic value field). Used by
  // PackedPayloadBitCountMatchesStorage and
  // UnpackedPayloadBitCountMatchesStorage.
  LOOM_RELATION_PAYLOAD_BIT_COUNT_MATCHES_STORAGE,

  // The element count of a variadic value field equals the rank of a
  // shaped value field. Args: (shaped value field, variadic value
  // field). Used by OffsetCountMatchesRank.
  LOOM_RELATION_COUNT_MATCHES_RANK,

  // The element count of a variadic value field equals the static element
  // count of a shaped value field. Args: (shaped value field, variadic value
  // field). Used by ValueCountMatchesStaticElementCount.
  LOOM_RELATION_COUNT_MATCHES_STATIC_ELEMENT_COUNT,

  // An i64 attribute's value falls within [0, rank) of a shaped value
  // field. Args: (shaped value field, i64 attr field). Used by
  // DimIndexInBounds.
  LOOM_RELATION_ATTR_IN_RANGE_RANK,

  // A region's entry block argument count matches the element count of a
  // variadic value field or another region's entry block args. Args: (region
  // field, variadic value field | region field). Used by BlockArgCount.
  LOOM_RELATION_REGION_ARG_COUNT,

  // Each region entry block argument's property matches the corresponding
  // element of a variadic value field or another region's entry block args at
  // the same position. Args: (region field, variadic value field | region
  // field). Used by BlockArgsMatchTypes and BlockArgsMatchElementTypes.
  LOOM_RELATION_REGION_ARG_MATCH,

  // The number of values forwarded after a condition region terminator's
  // leading predicate matches another region's entry block argument count.
  // The third arg names the value field that validates the target block args;
  // malformed target args are diagnosed by their own region constraints.
  // Args: (condition region field, target region field, target variadic value
  // field). Used by ConditionForwardedCountMatchesBlockArgs.
  LOOM_RELATION_CONDITION_FORWARD_COUNT,

  // Each value forwarded after a condition region terminator's leading
  // predicate has the same type as the corresponding entry block argument of
  // another region. The third arg names the value field that validates the
  // target block args. Args: (condition region field, target region field,
  // target variadic value field). Used by
  // ConditionForwardedTypesMatchBlockArgs.
  LOOM_RELATION_CONDITION_FORWARD_MATCH,

  // A region's terminator (yield) operand count matches a value field or
  // region entry tuple. Args: (region field, target value or region field).
  // Used by YieldCountMatches.
  LOOM_RELATION_YIELD_COUNT,

  // Each region terminator (yield) operand's property matches the corresponding
  // element of a value field or region entry tuple. Args: (region field,
  // target value or region field). Used by YieldTypesMatch and
  // YieldElementTypesMatch.
  LOOM_RELATION_YIELD_MATCH,

  // Two variadic value fields agree position-by-position. The two
  // fields must have the same element count, and the property at
  // each position must be equal. Diagnoses a count mismatch with one
  // error and per-position property mismatches with one error each.
  // Args: (variadic value field, variadic value field). Used by
  // IterArgsMatchResults.
  LOOM_RELATION_VARIADIC_MATCH,

  // Result vector shape equals source vector shape with the last axis divided
  // by a small static group size stored in the property slot.
  // Args: (source vector field, result vector field). Used by
  // LastAxisGroupedBy.
  LOOM_RELATION_LAST_AXIS_GROUPED_BY,

  // Register unit counts in the first variadic register field sum to the
  // register unit count of the second register field. Args: (summed register
  // value field, result register value field). Used by RegisterUnitsSumTo.
  LOOM_RELATION_REGISTER_UNIT_COUNT_SUM,

  // A canonical dictionary maps unique names to a permutation of relative
  // operand ordinals. Args: (variadic operand field, optional dict attr field).
  // These rows form the vtable's operand_dictionary_count prefix and run during
  // structural verification, before the ordinary relation interpreter.
  LOOM_RELATION_OPERAND_DICTIONARY,

  // A value field contains the exact SSA-reference closure of its trailing
  // carrier value. Values before the carrier match references embedded in the
  // carrier type in structural order, including repeated references. The
  // property slot stores the carrier's loom_type_constraint_t. Args: (value
  // field). Used by ClosedValueTuple.
  LOOM_RELATION_CLOSED_VALUE_TUPLE,

  LOOM_RELATION_COUNT_,
};
typedef uint8_t loom_constraint_relation_t;

// Constraint property: which aspect of a type to compare.
enum loom_constraint_property_e {
  // Full type equality, including shape, element type, and encoding.
  LOOM_PROPERTY_TYPE = 0,
  // Type kind only: scalar vs tile vs tensor vs vector vs view, etc.
  LOOM_PROPERTY_KIND = 1,
  // Element type only — ignores shape and encoding. For shaped types
  // this lets a constraint compare a tile<...x f32> against a scalar
  // f32 successfully.
  LOOM_PROPERTY_ELEMENT_TYPE = 2,
  // Encoding only — ignores shape and element type. Used to check
  // that two tiles share an encoding regardless of element type.
  LOOM_PROPERTY_ENCODING = 3,
  // Shape only — ignores element type and encoding. Two tiles with
  // identical dimensions but different element types match.
  LOOM_PROPERTY_SHAPE = 4,
  // Rank only — ignores dimension sizes, element type, and encoding.
  // Two shaped types with the same number of dimensions match.
  LOOM_PROPERTY_RANK = 5,
  // Element bit width of the first relation field is strictly greater than the
  // second relation field. Used by ElementWidthGreaterThan.
  LOOM_PROPERTY_ELEMENT_WIDTH_GREATER_THAN = 6,
  // Element bit width of the first relation field is strictly less than the
  // second relation field. Used by ElementWidthLessThan.
  LOOM_PROPERTY_ELEMENT_WIDTH_LESS_THAN = 7,
  // Attribute value is a positive bit width. Used by PositiveBitWidthAttr.
  LOOM_PROPERTY_BIT_WIDTH_POSITIVE = 8,
  // Element bit width is at least an i64 attribute. Used by
  // ElementWidthAtLeastAttr.
  LOOM_PROPERTY_ELEMENT_WIDTH_AT_LEAST_ATTR = 9,
  // Static bit range is contained within an element width. Used by
  // BitRangeWithinElementWidth.
  LOOM_PROPERTY_BIT_RANGE_WITHIN_ELEMENT_WIDTH = 10,
  // Total value bit count. Used by TotalBitCountEqual.
  LOOM_PROPERTY_TOTAL_BIT_COUNT = 11,
  // Packed payload bit count equals storage bit count. Used by
  // PackedPayloadBitCountMatchesStorage.
  LOOM_PROPERTY_PACKED_PAYLOAD_BIT_COUNT_MATCHES_STORAGE = 12,
  // Unpacked payload bit count equals storage bit count. Used by
  // UnpackedPayloadBitCountMatchesStorage.
  LOOM_PROPERTY_UNPACKED_PAYLOAD_BIT_COUNT_MATCHES_STORAGE = 13,
  // Register allocation class, ignoring the number of units. Used by
  // SameRegisterClass.
  LOOM_PROPERTY_REGISTER_CLASS = 14,
  // Register unit count. Used by RegisterUnitsSumTo.
  LOOM_PROPERTY_REGISTER_UNIT_COUNT = 15,
  LOOM_PROPERTY_COUNT_,
};
typedef uint8_t loom_constraint_property_t;

// A table-driven semantic constraint entry. 10 bytes.
//
// Each op's vtable points to an array of these. Operand dictionary rows form
// a prefix checked during structural verification; the remaining rows are
// interpreted by (relation, property) during semantic verification.
// Per-op cost: 10 bytes .rodata per constraint, zero .text code.
typedef struct loom_constraint_t {
  // Relation interpreter opcode.
  loom_constraint_relation_t relation;
  // Property or small data payload interpreted by the relation.
  loom_constraint_property_t property;
  // Number of valid field references in args.
  uint8_t arg_count;
  // Reserved for stable table layout and must be zero.
  uint8_t reserved;
  // Field references consumed by the relation, padded with zero.
  loom_field_ref_t args[4];
  // LOOM_ERROR_REF-packed override, or LOOM_ERROR_REF_NONE for the default.
  uint16_t error_ref;
} loom_constraint_t;

static_assert(sizeof(loom_constraint_t) == 10,
              "loom_constraint_t must be 10 bytes");

//===----------------------------------------------------------------------===//
// Field descriptors
//===----------------------------------------------------------------------===//

// How an operand carries a managed resource into an operation.
enum loom_ownership_carrier_e {
  // Operand has no ownership contract.
  LOOM_OWNERSHIP_CARRIER_NONE = 0,
  // Operand carries the resource handle value itself.
  LOOM_OWNERSHIP_CARRIER_BY_VALUE = 1,
  // Operand carries an addressable slot or object that may contain a resource.
  LOOM_OWNERSHIP_CARRIER_BY_REFERENCE = 2,
};
typedef uint8_t loom_ownership_carrier_t;

// Ownership action applied to an operand field.
enum loom_operand_ownership_effect_e {
  // Operand has no ownership action.
  LOOM_OPERAND_OWNERSHIP_NONE = 0,
  // Operand is observed without transferring ownership.
  LOOM_OPERAND_OWNERSHIP_BORROW = 1,
  // Operand ownership transfers into the operation.
  LOOM_OPERAND_OWNERSHIP_CONSUME = 2,
  // Operation retains the operand resource.
  LOOM_OPERAND_OWNERSHIP_RETAIN = 3,
  // Operation releases one owned reference to the operand resource.
  LOOM_OPERAND_OWNERSHIP_RELEASE = 4,
  // Operation drops compiler ownership without emitting a release.
  LOOM_OPERAND_OWNERSHIP_DISCARD = 5,
  // Operand resource escapes to an untracked owner.
  LOOM_OPERAND_OWNERSHIP_ESCAPE = 6,
  // Transfers the exact owned or borrowed state and invalidates the source.
  LOOM_OPERAND_OWNERSHIP_MOVE = 7,
  // Copies complete state into independent storage without consuming the
  // source. Owners acquire another release obligation; borrows stay borrowed.
  LOOM_OPERAND_OWNERSHIP_COPY = 8,
};
typedef uint8_t loom_operand_ownership_effect_t;

// Ownership action applied to a result field.
enum loom_result_ownership_effect_e {
  // Result has no ownership action.
  LOOM_RESULT_OWNERSHIP_NONE = 0,
  // Result creates a fresh owned resource.
  LOOM_RESULT_OWNERSHIP_FRESH = 1,
  // Result borrows a resource owned elsewhere.
  LOOM_RESULT_OWNERSHIP_BORROWED = 2,
  // Result is an owned retained reference to an existing resource.
  LOOM_RESULT_OWNERSHIP_RETAINED = 3,
  // Result aliases an operand resource without consuming it.
  LOOM_RESULT_OWNERSHIP_ALIAS = 4,
  // Result receives ownership from a tied operand.
  LOOM_RESULT_OWNERSHIP_TIED = 5,
  // Result receives the exact ownership state of a consumed operand.
  LOOM_RESULT_OWNERSHIP_MOVED = 6,
  // Result duplicates the source ownership state without consuming it. An
  // owned source creates an independent owner; a borrowed source stays
  // borrowed.
  LOOM_RESULT_OWNERSHIP_COPIED = 7,
};
typedef uint8_t loom_result_ownership_effect_t;

#define LOOM_RESULT_OWNERSHIP_SOURCE_FIELD_NONE UINT8_MAX

#define LOOM_OWNERSHIP_SOURCE_OPERAND_NONE UINT16_MAX

enum loom_operand_flag_bits_e {
  LOOM_OPERAND_VARIADIC = 1u << 0,
  LOOM_OPERAND_OPTIONAL = 1u << 1,
  LOOM_OPERAND_READS = 1u << 2,
  LOOM_OPERAND_WRITES = 1u << 3,
  // Observes buffer/view metadata without accessing its payload or exposing
  // a usable reference/address through a result or side effect.
  LOOM_OPERAND_OBSERVES_REFERENCE = 1u << 4,
  // Observes a storage position without exposing its address or accessing
  // payload. Storage layout must preserve the position's identity.
  LOOM_OPERAND_OBSERVES_ADDRESS = 1u << 5,
};
typedef uint8_t loom_operand_flags_t;

// Semantic role of an operand field independent of its author-facing name.
enum loom_operand_role_e {
  // Operand has no special cross-op semantic role.
  LOOM_OPERAND_ROLE_NONE = 0,
  // Operand controls a branch or region transfer.
  LOOM_OPERAND_ROLE_CONTROL_CONDITION = 1,
  // Operand selects between value payloads.
  LOOM_OPERAND_ROLE_SELECT_CONDITION = 2,
  // Operand is one arm of a value-selecting operation. For operations with
  // multiple results, payload operands are row-major result tuples: payload
  // operand N selects result N modulo the result count.
  LOOM_OPERAND_ROLE_SELECT_PAYLOAD = 3,
  // Operand is broadcast into every element of a composite result.
  LOOM_OPERAND_ROLE_BROADCAST_SOURCE = 4,
  // Operand contributes one logical element to a composite result.
  LOOM_OPERAND_ROLE_COMPOSITE_ELEMENT = 5,
  // Operand is widened by a floating-point precision extension.
  LOOM_OPERAND_ROLE_FLOAT_EXTENSION_SOURCE = 6,
  // Operand contributes to the logical path selecting a subvalue, resource, or
  // storage range observed or updated by the operation.
  LOOM_OPERAND_ROLE_ACCESS_PATH = 7,
};
typedef uint8_t loom_operand_role_t;

enum loom_operand_role_mask_bits_e {
  LOOM_OPERAND_ROLE_MASK_CONTROL_CONDITION =
      1u << LOOM_OPERAND_ROLE_CONTROL_CONDITION,
  LOOM_OPERAND_ROLE_MASK_SELECT_CONDITION =
      1u << LOOM_OPERAND_ROLE_SELECT_CONDITION,
  LOOM_OPERAND_ROLE_MASK_SELECT_PAYLOAD = 1u
                                          << LOOM_OPERAND_ROLE_SELECT_PAYLOAD,
  LOOM_OPERAND_ROLE_MASK_BROADCAST_SOURCE =
      1u << LOOM_OPERAND_ROLE_BROADCAST_SOURCE,
  LOOM_OPERAND_ROLE_MASK_COMPOSITE_ELEMENT =
      1u << LOOM_OPERAND_ROLE_COMPOSITE_ELEMENT,
  LOOM_OPERAND_ROLE_MASK_FLOAT_EXTENSION_SOURCE =
      1u << LOOM_OPERAND_ROLE_FLOAT_EXTENSION_SOURCE,
  LOOM_OPERAND_ROLE_MASK_ACCESS_PATH = 1u << LOOM_OPERAND_ROLE_ACCESS_PATH,
};
typedef uint8_t loom_operand_role_mask_t;

static inline loom_operand_role_mask_t loom_operand_role_mask_bit(
    loom_operand_role_t role) {
  return role == LOOM_OPERAND_ROLE_NONE || role >= 8
             ? 0
             : (loom_operand_role_mask_t)(1u << role);
}

enum loom_result_flag_bits_e {
  LOOM_RESULT_VARIADIC = 1u << 0,
  LOOM_RESULT_ALLOCATES = 1u << 1,
  // Result values describe a locally scoped operation signature and are not
  // visible as SSA definitions after the operation.
  LOOM_RESULT_SIGNATURE_ONLY = 1u << 2,
  // The execution frame owns this fresh storage allocation. Its result is a
  // borrow with no explicit release obligation; aliases cannot outlive it.
  LOOM_RESULT_FRAME_OWNED = 1u << 3,
};
typedef uint8_t loom_result_flags_t;

enum loom_region_flag_bits_e {
  // Region must contain exactly one block.
  LOOM_REGION_SINGLE_BLOCK = 1u << 0,
  // Region may be absent, including before a present optional sibling.
  LOOM_REGION_OPTIONAL = 1u << 1,
  // Region entry block arguments are projected from the op's FuncArgs
  // signature. Projected values have matching names and types, with type
  // references to signature peers remapped to the corresponding region-owned
  // arguments. Each region owns distinct SSA values.
  LOOM_REGION_PROJECT_FUNC_ARGS = 1u << 2,
  // Buffer entry block arguments seed target-independent global memory facts.
  // This is a region signature contract, not a property of the generic buffer
  // type.
  LOOM_REGION_GLOBAL_BUFFER_ARGS = 1u << 3,
  // Scalar entry block arguments are identical across the workgroup. This is
  // a region signature contract and does not apply to nested region arguments.
  LOOM_REGION_WORKGROUP_UNIFORM_ARGS = 1u << 4,
  // Scalar entry block arguments are identical across every workgroup in a
  // workgroup cluster. This implies workgroup uniformity.
  LOOM_REGION_CLUSTER_UNIFORM_ARGS = 1u << 5,
  // Every directly observable effect in this region or a nested region must
  // be represented by an op carrying LOOM_TRAIT_COMMAND_EFFECT.
  LOOM_REGION_COMMAND_EFFECTS_ONLY = 1u << 6,
  // The parent format declares the entry block arguments before this region.
  // Generated from signature/region syntax so printers need no format scan.
  LOOM_REGION_PARENT_DECLARED_ARGS = 1u << 7,
  // An explicit throw may replace a normal exit without supplying its tuple.
  LOOM_REGION_ALLOWS_THROW = 1u << 8,
  // The enclosing callable's return terminator can exit this nested region.
  // Its owning operation declares LOOM_TRAIT_OBSERVABLE_EFFECT.
  LOOM_REGION_ALLOWS_RETURN = 1u << 9,
  // The declared terminator supplies the complete result tuple of this op.
  LOOM_REGION_YIELDS_RESULTS = 1u << 10,
};
typedef uint16_t loom_region_flags_t;

// Per-operand metadata in the op vtable.
typedef struct loom_operand_descriptor_t {
  // Author-facing DSL operand field name used in diagnostics.
  loom_bstring_t name;
  // Required type category for each operand in this field.
  loom_type_constraint_t type_constraint;
  // Operand representation, effect, and variadic flags.
  loom_operand_flags_t flags;
  // Ownership action applied to each value in this operand field.
  loom_operand_ownership_effect_t ownership_effect;
  // Carrier mode for the operand ownership action.
  loom_ownership_carrier_t ownership_carrier;
  // Semantic role of this operand field.
  loom_operand_role_t role;
} loom_operand_descriptor_t;

static_assert(sizeof(loom_operand_descriptor_t) ==
                  (IREE_PTR_SIZE == 8 ? 16 : 12),
              "loom_operand_descriptor_t must remain compact");

// Per-result metadata in the op vtable.
typedef struct loom_result_descriptor_t {
  // Author-facing DSL result field name used in diagnostics.
  loom_bstring_t name;
  // Required type category for each result in this field.
  loom_type_constraint_t type_constraint;
  // Result representation and variadic flags.
  loom_result_flags_t flags;
  // Ownership action applied to each value in this result field.
  loom_result_ownership_effect_t ownership_effect;
  // Source operand field index for aliasing result effects.
  uint8_t ownership_source_operand_index;
  // One-based operand field index from which this buffer/view derives storage
  // identity, or zero when not declared. Coordinates and carriers may differ;
  // this relation neither transfers ownership nor performs a memory access.
  uint8_t reference_source_operand_index_plus_one;
} loom_result_descriptor_t;

static_assert(sizeof(loom_result_descriptor_t) ==
                  (IREE_PTR_SIZE == 8 ? 16 : 12),
              "loom_result_descriptor_t must remain compact");

typedef uint8_t loom_symbol_definition_flags_t;

enum loom_symbol_definition_flag_bits_e {
  // Symbol op declares a contract that a provider definition may satisfy.
  LOOM_SYMBOL_DEFINITION_FLAG_DECLARATION = 1u << 0,
  // Symbol exists only for test or benchmark tooling.
  LOOM_SYMBOL_DEFINITION_FLAG_TEST_ONLY = 1u << 1,
};

// Generated metadata for an op that defines a module symbol.
typedef struct loom_symbol_definition_descriptor_t {
  // Human-readable symbol class used in diagnostics.
  loom_bstring_t name;
  // Structural symbol interfaces implemented by this definition.
  loom_symbol_interface_flags_t interfaces;
  // Definition roles such as declaration status.
  loom_symbol_definition_flags_t flags;
  // Attribute index of the symbol identity field on the defining op.
  uint8_t name_attr_index;
  // Attribute index plus one for optional public visibility, or 0 if absent.
  uint8_t visibility_attr_index_plus_one;
  // Attribute index plus one for optional definition linkage, or 0 if absent.
  uint8_t linkage_attr_index_plus_one;
  // Attribute index plus one for the optional retain marker, or 0 if absent.
  uint8_t retain_attr_index_plus_one;
  // Attribute index plus one for an enum product carrier, or 0 if this symbol
  // definition has no product-carrier contract.
  uint8_t product_carrier_attr_index_plus_one;
  // Result index plus one for a typed-value contract, or 0 if absent.
  uint8_t value_contract_result_index_plus_one;
  // Attribute index plus one for an exact contract value, or 0 if absent.
  uint8_t value_contract_value_attr_index_plus_one;
  // Attribute index plus one for contract predicates, or 0 if absent.
  uint8_t value_contract_predicates_attr_index_plus_one;
  // Existing bytecode payload kind, or LOOM_SYMBOL_NONE if not serializable
  // through the current SYMBOLS section.
  loom_symbol_kind_t bytecode_kind;
  // Region index plus one containing a kernel workload signature, or 0 when
  // the signature is stored as operands or the symbol is not a kernel.
  uint8_t kernel_workload_region_index_plus_one;
  // Operand field index plus one containing a kernel workload signature, or 0
  // when the signature is stored in a region or the symbol is not a kernel.
  uint8_t kernel_workload_operand_field_index_plus_one;
  // External managed-payload identity, absent when both indices are zero.
  struct {
    // Attribute index plus one for the provider namespace string.
    uint8_t namespace_attr_index_plus_one;
    // Attribute index plus one for the provider's exact payload name string.
    uint8_t name_attr_index_plus_one;
  } type_contract;
  // Optional domain that computes typed facts for symbols defined by this op.
  const loom_symbol_fact_domain_t* fact_domain;
} loom_symbol_definition_descriptor_t;

static_assert(sizeof(loom_symbol_definition_descriptor_t) ==
                  (IREE_PTR_SIZE == 8 ? 40 : 28),
              "loom_symbol_definition_descriptor_t must remain compact");

static inline iree_string_view_t loom_symbol_definition_descriptor_name(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor ? loom_bstring_view(descriptor->name) : IREE_SV("unknown");
}

static inline bool loom_symbol_definition_implements(
    const loom_symbol_definition_descriptor_t* descriptor,
    loom_symbol_interface_flags_t interfaces) {
  return descriptor && interfaces &&
         iree_any_bit_set(descriptor->interfaces, interfaces);
}

static inline bool loom_symbol_definition_satisfies(
    const loom_symbol_definition_descriptor_t* descriptor,
    loom_symbol_interface_flags_t required_interfaces) {
  return descriptor &&
         iree_all_bits_set(descriptor->interfaces, required_interfaces);
}

static inline bool loom_symbol_definition_is_declaration(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor &&
         iree_any_bit_set(descriptor->flags,
                          LOOM_SYMBOL_DEFINITION_FLAG_DECLARATION);
}

static inline bool loom_symbol_definition_is_test_only(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && iree_any_bit_set(descriptor->flags,
                                        LOOM_SYMBOL_DEFINITION_FLAG_TEST_ONLY);
}

static inline uint8_t loom_symbol_definition_visibility_attr_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->visibility_attr_index_plus_one
             ? descriptor->visibility_attr_index_plus_one - 1
             : LOOM_ATTR_INDEX_NONE;
}

static inline uint8_t loom_symbol_definition_linkage_attr_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->linkage_attr_index_plus_one
             ? descriptor->linkage_attr_index_plus_one - 1
             : LOOM_ATTR_INDEX_NONE;
}

static inline uint8_t loom_symbol_definition_retain_attr_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->retain_attr_index_plus_one
             ? descriptor->retain_attr_index_plus_one - 1
             : LOOM_ATTR_INDEX_NONE;
}

// Returns whether |attr_index| carries generic symbol policy serialized in the
// common symbol header rather than a dialect-specific definition payload.
static inline bool loom_symbol_definition_attr_is_policy(
    const loom_symbol_definition_descriptor_t* descriptor, uint8_t attr_index) {
  if (!descriptor) {
    return false;
  }
  return attr_index ==
             loom_symbol_definition_visibility_attr_index(descriptor) ||
         attr_index == loom_symbol_definition_linkage_attr_index(descriptor) ||
         attr_index == loom_symbol_definition_retain_attr_index(descriptor);
}

static inline bool loom_symbol_definition_has_value_contract(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->value_contract_result_index_plus_one != 0;
}

static inline uint8_t loom_symbol_definition_product_carrier_attr_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->product_carrier_attr_index_plus_one
             ? descriptor->product_carrier_attr_index_plus_one - 1
             : LOOM_ATTR_INDEX_NONE;
}

// Projects the product carrier of one symbol-defining operation without
// inspecting its body. An absent optional carrier attribute is enum value 0.
static inline loom_symbol_product_carrier_t
loom_symbol_definition_product_carrier(
    const loom_symbol_definition_descriptor_t* descriptor,
    const loom_op_t* defining_op) {
  const uint8_t attr_index =
      loom_symbol_definition_product_carrier_attr_index(descriptor);
  if (defining_op == NULL || attr_index == LOOM_ATTR_INDEX_NONE) {
    return LOOM_SYMBOL_PRODUCT_CARRIER_UNCLASSIFIED;
  }
  const loom_attribute_t carrier_attr =
      loom_op_const_attrs(defining_op)[attr_index];
  return loom_attr_is_absent(carrier_attr) ? 0
                                           : loom_attr_as_enum(carrier_attr);
}

static inline uint8_t loom_symbol_definition_value_contract_result_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->value_contract_result_index_plus_one
             ? descriptor->value_contract_result_index_plus_one - 1
             : LOOM_RESULT_INDEX_NONE;
}

static inline uint8_t loom_symbol_definition_value_contract_value_attr_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->value_contract_value_attr_index_plus_one
             ? descriptor->value_contract_value_attr_index_plus_one - 1
             : LOOM_ATTR_INDEX_NONE;
}

static inline uint8_t
loom_symbol_definition_value_contract_predicates_attr_index(
    const loom_symbol_definition_descriptor_t* descriptor) {
  return descriptor && descriptor->value_contract_predicates_attr_index_plus_one
             ? descriptor->value_contract_predicates_attr_index_plus_one - 1
             : LOOM_ATTR_INDEX_NONE;
}

static inline bool loom_symbol_implements(
    const loom_symbol_t* symbol, loom_symbol_interface_flags_t interfaces) {
  return symbol &&
         loom_symbol_definition_implements(symbol->definition, interfaces);
}

static inline loom_symbol_kind_t loom_symbol_bytecode_kind(
    const loom_symbol_t* symbol) {
  if (!symbol) {
    return LOOM_SYMBOL_NONE;
  }
  return symbol->definition ? symbol->definition->bytecode_kind : symbol->kind;
}

// Dynamic execution of a region within one invocation of its owning op.
enum loom_region_execution_e {
  // Executes zero or one time, then may continue after the owning op.
  LOOM_REGION_EXECUTION_ONCE = 0,
  // May repeat without reentering the owning op. Each entry recreates local
  // definitions, but captured values retain their original dynamic instance.
  LOOM_REGION_EXECUTION_REPEATED = 1,
  // Executing the region never continues after its owning op. For example,
  // the body of a conditional kernel exit returns from the kernel instead.
  LOOM_REGION_EXECUTION_EXIT = 2,
  // Each entered sibling executes once, in region declaration order.
  LOOM_REGION_EXECUTION_ORDERED = 3,
};
typedef uint8_t loom_region_execution_t;

// Per-region metadata in the op vtable.
typedef struct loom_region_descriptor_t {
  // Required explicit terminator kind. The implicit kind below is also valid.
  // LOOM_OP_KIND_UNKNOWN allows any terminator kind.
  loom_op_kind_t terminator;

  // Op kind that the text parser may synthesize and the text printer may elide,
  // or LOOM_OP_KIND_UNKNOWN when the text form must spell every terminator.
  // In-memory IR must still contain a materialized terminator op.
  loom_op_kind_t implicit_terminator;

  // Region structure flags such as single-block enforcement.
  loom_region_flags_t flags;

  // Recurrence and continuation contract supplied by the region declaration
  // or its owning control-flow interface.
  loom_region_execution_t execution;
  // Target-symbol attribute index plus one for an independently executing
  // region. Zero or an absent attribute inherits the enclosing target. An
  // explicit unresolved target remains independent of that environment.
  uint8_t execution_target_attr_index_plus_one;
} loom_region_descriptor_t;

static_assert(sizeof(loom_region_descriptor_t) == 8,
              "loom_region_descriptor_t must be 8 bytes");

// Ordered execution is declared on all siblings of a capturing operation.
static inline bool loom_op_vtable_has_ordered_regions(
    const loom_op_vtable_t* vtable) {
  return vtable && vtable->region_descriptors &&
         vtable->region_descriptors[0].execution ==
             LOOM_REGION_EXECUTION_ORDERED;
}

// The generator requires the primary region to participate whenever any
// region yields results. Individual siblings may just run cleanup.
static inline bool loom_op_vtable_has_result_yields(
    const loom_op_vtable_t* vtable) {
  return vtable && vtable->region_descriptors &&
         iree_any_bit_set(vtable->region_descriptors[0].flags,
                          LOOM_REGION_YIELDS_RESULTS);
}

// These operations publish values after processing their nested equations.
static inline bool loom_op_vtable_has_nested_results(
    const loom_op_vtable_t* vtable) {
  return vtable && vtable->region_count &&
         (vtable->loop_like || loom_op_vtable_has_result_yields(vtable));
}

// A wildcard admits a terminator but supplies no evidence that its operands
// form a local tuple. Only positively identified kinds establish value edges.
static inline bool loom_region_descriptor_declares_terminator(
    const loom_region_descriptor_t* descriptor, loom_op_kind_t kind) {
  return kind != LOOM_OP_KIND_UNKNOWN &&
         (kind == descriptor->terminator ||
          kind == descriptor->implicit_terminator);
}

// Matches a materialized terminator against a region's declared kinds. Whether
// authored or synthesized, an implicit terminator obeys the same yield tuple
// constraints as the explicit kind. The caller establishes the Terminator
// trait.
static inline bool loom_region_descriptor_matches_terminator(
    const loom_region_descriptor_t* descriptor, loom_op_kind_t kind) {
  return descriptor->terminator == LOOM_OP_KIND_UNKNOWN ||
         loom_region_descriptor_declares_terminator(descriptor, kind);
}

// Generated structural placement metadata for an op kind.
typedef struct loom_op_placement_descriptor_t {
  // Op kinds that must be the direct parent op.
  const loom_op_kind_t* required_parents;
  // Op kinds that must appear somewhere in the parent-op chain.
  const loom_op_kind_t* required_ancestors;
  // Alternative op kinds, at least one of which must appear in the parent-op
  // chain.
  const loom_op_kind_t* required_any_ancestors;
  // Op kinds that must not appear anywhere in the parent-op chain.
  const loom_op_kind_t* forbidden_ancestors;
  // Human-readable alternative ancestor names used in diagnostics.
  const char* required_any_ancestor_names;
  // Number of entries in |required_parents|.
  uint8_t required_parent_count;
  // Number of entries in |required_ancestors|.
  uint8_t required_ancestor_count;
  // Number of entries in |required_any_ancestors|.
  uint8_t required_any_ancestor_count;
  // Number of entries in |forbidden_ancestors|.
  uint8_t forbidden_ancestor_count;
} loom_op_placement_descriptor_t;

// Returns a dialect vtable array and writes |vtable_count| to |out_count| when
// requested. Generated dialect accessors use this so the count-output contract
// is owned by the op-definition runtime instead of duplicated in generated C.
const loom_op_vtable_t* const* loom_dialect_vtable_array(
    const loom_op_vtable_t* const* vtables, iree_host_size_t vtable_count,
    iree_host_size_t* out_count);

// Returns a dense dialect semantic metadata array and writes |semantic_count|
// to |out_count| when requested.
const loom_op_semantics_t* loom_dialect_semantics_array(
    const loom_op_semantics_t* semantics, iree_host_size_t semantic_count,
    iree_host_size_t* out_count);

// Returns semantic metadata for |kind| within |dialect_id| from a dense
// dialect-local semantic table, or empty metadata when the kind belongs to a
// different dialect or has no row in |semantics|.
loom_op_semantics_t loom_dialect_semantics_lookup(
    loom_op_kind_t kind, loom_dialect_id_t dialect_id,
    const loom_op_semantics_t* semantics, iree_host_size_t semantic_count);

// Returns the descriptor for an actual region slot. For ops with a trailing
// variadic region field, fixed slots use their exact descriptor and every
// variadic slot reuses the final descriptor entry.
const loom_region_descriptor_t* loom_op_vtable_region_descriptor(
    const loom_op_vtable_t* vtable, uint8_t region_index);

// Returns the owning op's static contract for |region|, or NULL for the module
// body and detached regions.
const loom_region_descriptor_t* loom_region_descriptor(
    const loom_module_t* module, const loom_region_t* region);

// Returns a block's explicitly declared or materialized implicit terminator.
static inline loom_op_t* loom_block_normal_terminator(
    const loom_region_descriptor_t* descriptor, const loom_block_t* block) {
  loom_op_t* exit = block->last_op;
  return exit && loom_region_descriptor_declares_terminator(descriptor,
                                                            exit->kind)
             ? exit
             : NULL;
}

// The actual normal exit of a single-block region. Absent clauses, unfinished
// blocks, and nonlocal exits supply no tuple. A zero-operand yield still does.
static inline loom_op_t* loom_region_normal_terminator(
    const loom_region_descriptor_t* descriptor, const loom_region_t* region) {
  if (!region || region->block_count != 1) {
    return NULL;
  }
  return loom_block_normal_terminator(descriptor,
                                      loom_region_const_entry_block(region));
}

// A region shell under construction has no exit yet. Either a local or
// nonlocal terminator completes a single-block region.
static inline bool loom_single_block_region_is_terminated(
    const loom_region_t* region) {
  if (!region || region->block_count != 1) {
    return false;
  }
  const loom_op_t* exit = loom_region_const_entry_block(region)->last_op;
  return exit && iree_any_bit_set(exit->traits, LOOM_TRAIT_TERMINATOR);
}

// Returns the local result producer in the given slot of a verified owner.
static inline loom_op_t* loom_op_region_result_yield(
    const loom_op_vtable_t* vtable, const loom_op_t* op, uint8_t region_index) {
  // Slots beyond the fixed prefix share the last, variadic descriptor.
  const loom_region_descriptor_t* descriptor =
      &vtable->region_descriptors[iree_min(region_index,
                                           vtable->region_count - 1)];
  if (!iree_any_bit_set(descriptor->flags, LOOM_REGION_YIELDS_RESULTS)) {
    return NULL;
  }
  return loom_region_normal_terminator(descriptor,
                                       loom_op_regions(op)[region_index]);
}

// Returns the module-local symbol ID defined by |op| using its already-resolved
// |vtable| metadata. Returns LOOM_SYMBOL_ID_INVALID for non-symbol ops,
// cross-module refs, or refs outside the module symbol table.
loom_symbol_id_t loom_op_defining_symbol_id(const loom_module_t* module,
                                            const loom_op_t* op,
                                            const loom_op_vtable_t* vtable);

// Returns true when operand descriptors name independent operand segments
// stored over the op's flat operand array.
static inline bool loom_op_vtable_has_segmented_operands(
    const loom_op_vtable_t* vtable) {
  return vtable && iree_any_bit_set(vtable->vtable_flags,
                                    LOOM_OP_VTABLE_SEGMENTED_OPERANDS);
}

// Returns true when the op's result values describe a locally scoped
// signature instead of defining SSA values in the surrounding block.
static inline bool loom_op_vtable_has_signature_only_results(
    const loom_op_vtable_t* vtable) {
  return vtable && vtable->result_descriptors &&
         (vtable->fixed_result_count > 0 ||
          iree_any_bit_set(vtable->vtable_flags,
                           LOOM_OP_VTABLE_VARIADIC_RESULTS)) &&
         iree_any_bit_set(vtable->result_descriptors[0].flags,
                          LOOM_RESULT_SIGNATURE_ONLY);
}

// Returns whether this result borrows a fresh frame-owned allocation. The
// result index belongs to a verified instance of this operation descriptor.
static inline bool loom_op_vtable_result_is_frame_owned(
    const loom_op_vtable_t* vtable, uint16_t result_index) {
  if (!vtable || !vtable->result_descriptors) {
    return false;
  }
  const uint16_t field_index =
      iree_min(result_index, vtable->fixed_result_count);
  return iree_any_bit_set(vtable->result_descriptors[field_index].flags,
                          LOOM_RESULT_FRAME_OWNED);
}

// Returns the number of operand segment counts stored on an instance of this
// op kind, or zero for non-segmented ops.
static inline uint8_t loom_op_vtable_operand_segment_count(
    const loom_op_vtable_t* vtable) {
  return loom_op_vtable_has_segmented_operands(vtable)
             ? loom_op_vtable_operand_descriptor_count(vtable)
             : 0;
}

// Resolves an author-facing operand field to its flat operand span. For
// non-segmented ops this preserves the historical fixed-plus-trailing-variadic
// layout. For segmented ops, |field_index| indexes the operand descriptor array
// and the returned span is derived from the op's segment-count tail storage.
loom_value_slice_t loom_op_operand_field_span(const loom_op_vtable_t* vtable,
                                              const loom_op_t* op,
                                              uint8_t field_index);

// Returns true when an operand field has at least one value.
bool loom_op_operand_field_present(const loom_op_vtable_t* vtable,
                                   const loom_op_t* op, uint8_t field_index);

// Resolves an author-facing result field to its flat result span. For
// variadic result fields the returned span covers the trailing variadic tail.
loom_value_slice_t loom_op_result_field_span(const loom_op_vtable_t* vtable,
                                             const loom_op_t* op,
                                             uint8_t field_index);

// Maps a flat operand index back to the operand descriptor that owns it.
// Returns false if the index is out of range or the op kind has no descriptor
// metadata.
bool loom_op_operand_descriptor_at(
    const loom_op_vtable_t* vtable, const loom_op_t* op, uint16_t operand_index,
    const loom_operand_descriptor_t** out_descriptor, uint8_t* out_field_index,
    uint16_t* out_element_index);

// Returns the semantic role for a flat operand index, or
// LOOM_OPERAND_ROLE_NONE when the op has no descriptor metadata or the operand
// has no declared role.
loom_operand_role_t loom_op_operand_role_at(const loom_op_vtable_t* vtable,
                                            const loom_op_t* op,
                                            uint16_t operand_index);

// Returns the semantic role for a flat operand index using the op's module
// vtable, or LOOM_OPERAND_ROLE_NONE when unavailable.
loom_operand_role_t loom_op_operand_role(const loom_module_t* module,
                                         const loom_op_t* op,
                                         uint16_t operand_index);

// Returns true when the op operand at |operand_index| has |role|.
bool loom_op_operand_has_role(const loom_module_t* module, const loom_op_t* op,
                              uint16_t operand_index, loom_operand_role_t role);

// Returns the first operand value with |role|, if present.
bool loom_op_first_operand_with_role(const loom_module_t* module,
                                     const loom_op_t* op,
                                     loom_operand_role_t role,
                                     loom_value_id_t* out_value_id);

// Returns true when |op| defines |value_id| as one of its results.
bool loom_op_defines_value(const loom_op_t* op, loom_value_id_t value_id);

//===----------------------------------------------------------------------===//
// Effect query helpers
//===----------------------------------------------------------------------===//

// Returns the cached effective trait flags for |op|.
//
// IR constructors initialize this word from the op vtable construction default.
// Descriptor-backed and callback-backed ops stamp richer per-instance traits at
// construction or mutation boundaries so generic passes can query effects with
// one op-local load.
loom_trait_flags_t loom_op_effective_traits(const loom_module_t* module,
                                            const loom_op_t* op);

// Refreshes callback-backed effective traits for |op| after attributes,
// instance flags, or types have changed. Ops with no effective-traits callback
// keep their current trait word; descriptor-backed ops are stamped explicitly
// by target-low construction helpers.
void loom_op_refresh_effective_traits(const loom_module_t* module,
                                      loom_op_t* op);

// Returns true if |op| may write to a resource or has unknown effects.
bool loom_op_may_write(const loom_module_t* module, const loom_op_t* op);

//===----------------------------------------------------------------------===//
// CallLike interface helpers
//===----------------------------------------------------------------------===//

// Returns true when source expansion must retain |op|'s control-flow context.
// This includes CONTEXTUAL operations and semantic calls whose callsite or
// callee requires inlining. It reads the direct symbol's declared policy, never
// its body. Runtime calls and Low calls do not require source context merely
// because their arguments may later become more precise. This classification
// does not prevent erasing unused pure work or expanding a selected body.
bool loom_op_requires_source_context(const loom_module_t* module,
                                     const loom_op_t* op);

// Returns true if |call| refers to a valid direct call-like op. A cast via
// loom_call_like_cast() returns {NULL, NULL} on failure. All accessors below
// tolerate a NULL vtable and return safe defaults.
static inline bool loom_call_like_isa(loom_call_like_t call) {
  return call.op != NULL;
}

// Casts |op| to loom_call_like_t if it implements the CallLike interface.
// Returns {NULL, NULL} if |op| is NULL or does not implement it.
loom_call_like_t loom_call_like_cast(const loom_module_t* module,
                                     loom_op_t* op);

// Casts const |op| to loom_call_like_t if it implements the CallLike
// interface. The returned interface view does not encode transitive constness;
// callers must preserve the access discipline of the input operation.
static inline loom_call_like_t loom_call_like_const_cast(
    const loom_module_t* module, const loom_op_t* op) {
  return loom_call_like_cast(module, (loom_op_t*)op);
}

// Returns true when |call| is an ordinary semantic call whose callable
// operands and results occupy the complete flat operation boundary. Such calls
// can be lowered without dialect-specific prefix or region semantics.
bool loom_call_like_is_direct_semantic(loom_call_like_t call);

// Returns the direct callee symbol ref, or {0, 0} if |call| is not valid.
loom_symbol_ref_t loom_call_like_callee(loom_call_like_t call);

// Retargets a verified direct call to |callee|.
//
// The call and symbol reference must belong to |module|. This refreshes
// callback-backed effective traits and transitive effect summaries;
// callers remain responsible for invalidating any higher-level analyses.
void loom_call_like_set_callee(loom_module_t* module, loom_call_like_t call,
                               loom_symbol_ref_t callee);

// Returns the trailing call argument slice, or an empty slice if |call| is not
// valid or the recorded field is malformed for the op instance.
loom_value_slice_t loom_call_like_operands(loom_call_like_t call);

// Returns the trailing call result slice, or an empty slice if |call| is not
// valid or the recorded offset is malformed for the op instance.
loom_value_slice_t loom_call_like_results(loom_call_like_t call);

// Resolves the flat operand offset where call arguments begin.
uint16_t loom_call_like_operand_offset(loom_call_like_t call);

// Returns the result offset where call results begin.
uint16_t loom_call_like_result_offset(loom_call_like_t call);

// Returns the callable effect contract, or zero when unspecified.
loom_callable_effect_contract_t loom_call_like_effect_contract(
    loom_call_like_t call);

// Sets the callable effect contract on a direct call.
//
// The call must expose an effect-contract attribute. This refreshes the
// operation's effective traits and its containing-region effect summaries.
void loom_call_like_set_effect_contract(
    loom_module_t* module, loom_call_like_t call,
    loom_callable_effect_contract_t effect_contract);

// Returns the temperature attr value (0 = unspecified).
uint8_t loom_call_like_temperature(loom_call_like_t call);

// Returns the authored inline policy.
loom_inline_policy_t loom_call_like_inline_policy(loom_call_like_t call);

// Returns the semantic class of the call-like op.
loom_call_like_kind_t loom_call_like_kind(loom_call_like_t call);

// Returns true for calls that transfer runtime arguments and results, rather
// than requests for compile-time expansion.
static inline bool loom_call_like_kind_is_runtime(loom_call_like_kind_t kind) {
  return kind == LOOM_CALL_LIKE_KIND_SEMANTIC ||
         kind == LOOM_CALL_LIKE_KIND_LOW_INTERNAL ||
         kind == LOOM_CALL_LIKE_KIND_LOW_INVOKE;
}

//===----------------------------------------------------------------------===//
// FuncLike interface helpers
//===----------------------------------------------------------------------===//

// Returns true if |func| refers to a valid func-like op. A cast via
// loom_func_like_cast() returns {NULL, NULL} on failure. All accessor
// helpers below tolerate a NULL vtable and return safe defaults (NULL,
// 0, or empty) so callers do not need to check loom_func_like_isa()
// before every call.
static inline bool loom_func_like_isa(loom_func_like_t func) {
  return func.op != NULL;
}

// Casts |op| to loom_func_like_t if it implements the FuncLike interface.
// Returns {NULL, NULL} if |op| is NULL or does not implement it. Safe to
// call unconditionally — callers check the result with loom_func_like_isa().
loom_func_like_t loom_func_like_cast(const loom_module_t* module,
                                     loom_op_t* op);

// Casts const |op| to loom_func_like_t if it implements the FuncLike
// interface. Returns {NULL, NULL} if |op| is NULL or does not implement it.
// The returned interface view does not encode transitive constness; callers
// must preserve the access discipline of the input operation.
static inline loom_func_like_t loom_func_like_const_cast(
    const loom_module_t* module, const loom_op_t* op) {
  return loom_func_like_cast(module, (loom_op_t*)op);
}

// Returns the body region of a func-like op, or NULL for bodyless ops
// (func.decl, template.ukernel) or if |func| is not valid.
loom_region_t* loom_func_like_body(loom_func_like_t func);

// Returns the structural descriptor for the body region, or NULL for bodyless
// ops or invalid func-like references.
const loom_region_descriptor_t* loom_func_like_body_region_descriptor(
    const loom_module_t* module, loom_func_like_t func);

// Whether the region can return to an enclosing callable. A protected body
// may also yield locally or raise. Its terminator kind selects the destination.
static inline bool loom_region_allows_return(const loom_module_t* module,
                                             const loom_region_t* region) {
  const loom_region_descriptor_t* descriptor =
      loom_region_descriptor(module, region);
  return descriptor &&
         iree_any_bit_set(descriptor->flags, LOOM_REGION_ALLOWS_RETURN);
}

// Within |func|, recognizes its result-bearing terminator in the body and in
// nested regions that admit returns. A configuration or local yield can use
// the very same kind. Match the kind first so ordinary ops need no lookup.
static inline bool loom_func_like_op_is_return(const loom_module_t* module,
                                               loom_func_like_t func,
                                               const loom_op_t* op) {
  if (op->kind != func.vtable->return_terminator) {
    return false;
  }
  const loom_region_t* region = op->parent_block->parent_region;
  if (region->parent_op == func.op) {
    return region->parent_index == func.vtable->body_region_index;
  }
  return loom_region_allows_return(module, region);
}

// Returns the body region index, or LOOM_REGION_INDEX_NONE for bodyless ops or
// invalid func-like references.
uint8_t loom_func_like_body_region_index(loom_func_like_t func);

// Returns the number of root regions owned by a func-like op.
uint8_t loom_func_like_region_count(loom_func_like_t func);

// Returns the root region at |region_index|, or NULL for invalid inputs.
loom_region_t* loom_func_like_region(loom_func_like_t func,
                                     uint8_t region_index);

// Returns true when |region_index| names the body region.
bool loom_func_like_region_is_body(loom_func_like_t func, uint8_t region_index);

// Returns true when |region_index| projects the function signature arguments
// into a distinct root-region entry block.
bool loom_func_like_region_projects_args(const loom_module_t* module,
                                         loom_func_like_t func,
                                         uint8_t region_index);

// Returns the callable effect contract, or zero when unspecified.
loom_callable_effect_contract_t loom_func_like_effect_contract(
    loom_func_like_t func);

// Returns the callable that declares the raise contract. An implementation
// inherits it from its template family, which may still be a forward reference
// during construction. All other callables own their contract.
loom_func_like_t loom_func_like_raise_boundary(const loom_module_t* module,
                                               loom_func_like_t func);

// True when this declaration or definition permits an implicit raise to escape.
// A raised result already exposes the outcome as part of the ordinary tuple.
static inline bool loom_func_like_declares_throws(loom_func_like_t func) {
  return func.vtable &&
         func.vtable->raise_contract_attr_index < func.op->attribute_count &&
         !loom_attr_is_absent(loom_op_const_attrs(
             func.op)[func.vtable->raise_contract_attr_index]);
}

// Sets the callable effect contract on a function-like operation.
//
// The operation must expose an effect-contract attribute. This refreshes the
// operation's effective traits and its containing-region effect summaries.
void loom_func_like_set_effect_contract(
    loom_module_t* module, loom_func_like_t func,
    loom_callable_effect_contract_t effect_contract);

// Returns the temperature attr value (0 = unspecified).
uint8_t loom_func_like_temperature(loom_func_like_t func);

// Returns the authored inline policy.
loom_inline_policy_t loom_func_like_inline_policy(loom_func_like_t func);

// Returns the visibility attr value (0 = private, nonzero = public).
uint8_t loom_func_like_visibility(loom_func_like_t func);

// Returns the calling convention attr value (0 = default/host).
uint8_t loom_func_like_cc(loom_func_like_t func);

// Returns the callee symbol ref for a func-like op, or {0, 0} if
// |func| is not valid.
loom_symbol_ref_t loom_func_like_callee(loom_func_like_t func);

// Returns the import module string ID for a func-like op, or
// LOOM_STRING_ID_INVALID if absent.
loom_string_id_t loom_func_like_import_module(loom_func_like_t func);

// Returns the import symbol string ID for a func-like op, or
// LOOM_STRING_ID_INVALID if absent.
loom_string_id_t loom_func_like_import_symbol(loom_func_like_t func);

// Returns the target record symbol ref for a func-like op, or null if
// |func| has no target contract.
loom_symbol_ref_t loom_func_like_target(loom_func_like_t func);

// Retargets a verified target-assignable function to |target|.
//
// The function and symbol reference must belong to |module|. This refreshes
// callback-backed effective traits and transitive effect summaries; callers
// remain responsible for invalidating any higher-level analyses.
void loom_func_like_set_target(loom_module_t* module, loom_func_like_t func,
                               loom_symbol_ref_t target);

// Sets whether |func| survives symbol pruning as a module-boundary root.
//
// The function must define a symbol with a retain attribute. This updates both
// the operation contract and the module's maintained symbol flags.
void loom_func_like_set_retained(loom_module_t* module, loom_func_like_t func,
                                 bool retained);

// Returns the authored representation-contract key for a func-like op, or
// LOOM_STRING_ID_INVALID when none is present.
loom_string_id_t loom_func_like_repr_contract(loom_func_like_t func);

// Returns the target ABI enum value, or 0 if |func| has no explicit ABI.
uint8_t loom_func_like_abi(loom_func_like_t func);

// Returns the retained source-language ABI contract, or an absent attribute
// when the callable has no source boundary contract.
loom_attribute_t loom_func_like_source_signature(loom_func_like_t func);

// Returns the target ABI payload attrs, or an empty slice if absent.
loom_named_attr_slice_t loom_func_like_abi_attrs(loom_func_like_t func);

// Returns the artifact export name override, or LOOM_STRING_ID_INVALID to use
// the source symbol name. An override does not change visibility or entry
// roles.
loom_string_id_t loom_func_like_export_symbol(loom_func_like_t func);

// Returns the export payload attrs, or an empty slice if absent.
loom_named_attr_slice_t loom_func_like_export_attrs(loom_func_like_t func);

// Returns true when |func| is a source-level or target-low kernel entry.
// Kernel entries are exported by symbol name even without an explicit export
// symbol attribute.
bool loom_func_like_is_kernel_entry(loom_func_like_t func);

// Returns true for dispatchable kernels and entries, including declarations.
bool loom_func_like_is_kernel(loom_func_like_t func);

// Returns true for kernels and public functions that are not imports.
// Export name and payload attributes do not make a private function public.
bool loom_func_like_is_exported(loom_func_like_t func);

// Returns true when all possible callers and references to |func| are owned by
// the current module. Imports, public functions, and kernels are
// externally reachable.
bool loom_func_like_is_module_internal(loom_func_like_t func);

// Returns true and assigns the export linkage enum value when present.
bool loom_func_like_export_linkage(loom_func_like_t func, uint8_t* out_linkage);

// Returns the function argument value IDs and their count. For ops
// with a body region, args are the entry block's block arguments.
// For declaration-style ops, args are stored as the op's operands.
// Returns NULL and sets |out_count| to 0 if |func| is not valid.
const loom_value_id_t* loom_func_like_arg_ids(loom_func_like_t func,
                                              uint16_t* out_count);

// Returns the workload signature value IDs for a kernel definition or
// declaration. Definitions source the signature from their configuration
// region and declarations source it from their designated operand field.
// Returns an empty slice for non-kernel symbols.
loom_value_slice_t loom_kernel_workload_arg_ids(const loom_module_t* module,
                                                const loom_op_t* op);

// Returns the predicate list and count for a func-like op. Sets |out_count|
// to 0 and returns NULL for ops with no predicate list attr or if |func| is
// not valid.
const loom_predicate_t* loom_func_like_predicates(loom_func_like_t func,
                                                  uint16_t* out_count);

// Returns the authored target requirements for a function-like operation.
// Returns an empty slice when the operation exposes no requirements field or
// when that field is absent or explicitly empty.
loom_parameterized_attr_array_t loom_func_like_requires(loom_func_like_t func);

// Returns true when |func| has one or more authored target requirements.
// Absent and explicitly empty requirement arrays are equivalent.
bool loom_func_like_has_requires(loom_func_like_t func);

// Returns the number of leading function arguments consumed while
// materializing the function-like artifact. Returns zero when the function
// has no distinct specialization arguments or |func| is invalid.
int64_t loom_func_like_specialization_count(loom_func_like_t func);

// Returns the template family implemented by |func|, or an invalid reference
// when the function-like symbol is not a template provider.
loom_symbol_ref_t loom_func_like_template_family(loom_func_like_t func);

// Returns the dispatch priority for concrete providers. Returns 0 for ops with
// no priority attr or if |func| is not valid.
int64_t loom_func_like_priority(loom_func_like_t func);

//===----------------------------------------------------------------------===//
// TargetLike interface helpers
//===----------------------------------------------------------------------===//

// Returns true if |target| refers to a valid target-like op. A cast via
// loom_target_like_cast() returns {NULL, NULL} on failure. All accessor helpers
// below tolerate a NULL vtable and return safe defaults.
static inline bool loom_target_like_isa(loom_target_like_t target) {
  return target.op != NULL;
}

// Casts |op| to loom_target_like_t if it implements the TargetLike interface.
// Returns {NULL, NULL} if |op| is NULL or does not implement it. Safe to call
// unconditionally; callers check the result with loom_target_like_isa().
loom_target_like_t loom_target_like_cast(const loom_module_t* module,
                                         const loom_op_t* op);

// Returns the symbol ref naming a target-like op, or null if |target| is not
// valid.
loom_symbol_ref_t loom_target_like_symbol(loom_target_like_t target);

// Returns the typed selector attr that chooses the target row used as the
// projection base, or an absent attr if |target| is not valid.
loom_attribute_t loom_target_like_selector(loom_target_like_t target);

// Returns the target-specific extension attrs, or an empty slice if absent.
loom_named_attr_slice_t loom_target_like_extension_attrs(
    loom_target_like_t target);

// Returns the opaque target-family projection descriptor, or NULL if absent.
const loom_target_like_descriptor_t* loom_target_like_descriptor(
    loom_target_like_t target);

//===----------------------------------------------------------------------===//
// LoopLike interface
//===----------------------------------------------------------------------===//

// Returns true if |loop| refers to a valid loop-like op.
static inline bool loom_loop_like_isa(loom_loop_like_t loop) {
  return loop.op != NULL;
}

// Casts |op| to loom_loop_like_t if it implements the LoopLike interface.
// Returns {NULL, NULL} if |op| is NULL or does not implement it. Safe to
// call unconditionally — callers check the result with loom_loop_like_isa().
loom_loop_like_t loom_loop_like_cast(const loom_module_t* module,
                                     loom_op_t* op);

// Returns the primary body region of a loop-like op, or NULL if |loop|
// is not valid.
loom_region_t* loom_loop_like_body(loom_loop_like_t loop);

// Returns the condition region of a loop-like op, or NULL for loops
// without a separate condition region (scf.for) or if |loop| is not
// valid. For scf.while this returns the "before" region.
loom_region_t* loom_loop_like_condition_region(loom_loop_like_t loop);

// The two local payloads of a loop. A nonlocal exit or an unfinished
// region supplies no payload. The LoopLike interface still identifies the
// header and body independently of these edges.
typedef struct loom_loop_like_exits_t {
  // Body yield carrying the next iteration's state, or NULL.
  loom_op_t* yield;
  // Predicate followed by the body/result tuple, or NULL.
  loom_op_t* condition;
} loom_loop_like_exits_t;

// Resolves the edges once from the verified loop owner's region contracts.
static inline loom_loop_like_exits_t loom_loop_like_exits(
    const loom_op_vtable_t* vtable, const loom_op_t* op) {
  const uint8_t body = vtable->loop_like->body_region_index;
  const uint8_t condition = vtable->loop_like->condition_region_index;
  loom_loop_like_exits_t exits;
  exits.yield = loom_region_normal_terminator(&vtable->region_descriptors[body],
                                              loom_op_regions(op)[body]);
  exits.condition = condition == LOOM_REGION_INDEX_NONE
                        ? NULL
                        : loom_region_normal_terminator(
                              &vtable->region_descriptors[condition],
                              loom_op_regions(op)[condition]);
  return exits;
}

// Returns the induction variable value ID for a loop-like op, or
// LOOM_VALUE_ID_INVALID for loops without an induction variable
// (scf.while) or if |loop| is not valid. The IV is a block argument
// on the body region's entry block.
loom_value_id_t loom_loop_like_iv(loom_loop_like_t loop);

// Returns the initial values for loop-carried state. The LoopLike vtable names
// the author-facing operand field; this accessor resolves that field through
// the op layout so segmented policy operands do not leak into analyses.
loom_value_slice_t loom_loop_like_iter_args(loom_loop_like_t loop);

// Returns the lower-bound operand value ID for counted loops, or
// LOOM_VALUE_ID_INVALID for non-counted loops or malformed op instances.
loom_value_id_t loom_loop_like_lower_bound(loom_loop_like_t loop);

// Returns the upper-bound operand value ID for counted loops, or
// LOOM_VALUE_ID_INVALID for non-counted loops or malformed op instances.
loom_value_id_t loom_loop_like_upper_bound(loom_loop_like_t loop);

// Returns the step operand value ID for counted loops, or
// LOOM_VALUE_ID_INVALID for non-counted loops or malformed op instances.
loom_value_id_t loom_loop_like_step(loom_loop_like_t loop);

// LoopLike declares either one body with three required range operands or
// a condition region plus a body. No operand decoding is needed to tell.
static inline bool loom_loop_like_has_counted_range(loom_loop_like_t loop) {
  return loop.vtable &&
         loop.vtable->condition_region_index == LOOM_REGION_INDEX_NONE;
}

//===----------------------------------------------------------------------===//
// DirectBranch interface
//===----------------------------------------------------------------------===//

// Returns true if |op| implements the generated DirectBranch interface.
// Interface membership is cached on the operation during construction, while
// generation proves the fixed one-successor/all-operands-payload shape.
static inline bool loom_direct_branch_isa(const loom_op_t* op) {
  return op && iree_any_bit_set(op->flags, LOOM_OP_FLAG_DIRECT_BRANCH);
}

// Returns the sole destination of a direct branch.
static inline loom_block_t* loom_direct_branch_dest(const loom_op_t* op) {
  IREE_ASSERT(loom_direct_branch_isa(op));
  return loom_op_const_successors(op)[0];
}

// Returns the complete positional payload forwarded by a direct branch.
static inline loom_value_slice_t loom_direct_branch_args(const loom_op_t* op) {
  IREE_ASSERT(loom_direct_branch_isa(op));
  return (loom_value_slice_t){
      .values = loom_op_operands(op),
      .count = op->operand_count,
  };
}

// Returns whether the complete payload may be rebuilt without remapping
// operation-specific metadata. DirectBranch guarantees positional forwarding;
// the variadic shape permits cardinality changes. Attributed branches may
// qualify payload positions and therefore retain dialect-owned mutation.
static inline bool loom_direct_branch_can_rebuild_payload(const loom_op_t* op) {
  return op &&
         iree_any_bit_set(op->flags, LOOM_OP_FLAG_REBUILDABLE_DIRECT_BRANCH);
}

//===----------------------------------------------------------------------===//
// ValueDuplication interface
//===----------------------------------------------------------------------===//

// Returns true if |op| implements the generated ValueDuplication interface.
// Generation proves that the complete operand and result lists are equally
// sized positional tuples whose result types remap source-tuple references to
// the corresponding result identities.
// Each result copies the source ownership state without consuming it: an owner
// creates an independent owner, while a borrow remains borrowed.
// StorageRelation implementations have no execution effects beyond copying
// the carrier. ObservableEffect preserves any ownership acquisition performed
// by that transport.
bool loom_value_duplication_isa(const loom_module_t* module,
                                const loom_op_t* op);

// Returns the complete source tuple of a verified value-duplication op.
loom_value_slice_t loom_value_duplication_sources(const loom_module_t* module,
                                                  const loom_op_t* op);

// Returns the complete result tuple of a verified value-duplication op.
loom_value_slice_t loom_value_duplication_duplicates(
    const loom_module_t* module, const loom_op_t* op);

// Transfers each source fact tuple to its corresponding duplicate result.
iree_status_t loom_value_duplication_facts(
    loom_fact_context_t* context, const loom_module_t* module,
    const loom_op_t* op, const loom_value_facts_t* operand_facts,
    loom_value_facts_t* result_facts);

//===----------------------------------------------------------------------===//
// RegionBranch interface
//===----------------------------------------------------------------------===//

// Returns true if |branch| refers to a valid region-branch op. All
// accessor helpers below tolerate a NULL vtable and return safe defaults.
static inline bool loom_region_branch_isa(loom_region_branch_t branch) {
  return branch.op != NULL;
}

// Casts |op| to loom_region_branch_t if it implements the RegionBranch
// interface. Returns {NULL, NULL} if |op| is NULL or does not implement
// it. Safe to call unconditionally — callers check the result with
// loom_region_branch_isa().
loom_region_branch_t loom_region_branch_cast(const loom_module_t* module,
                                             loom_op_t* op);

// Returns the selector operand value ID for a region-branch op, or
// LOOM_VALUE_ID_INVALID if |branch| is not valid. For scf.if this is
// the i1 condition; for scf.switch this is the index selector.
loom_value_id_t loom_region_branch_selector(loom_region_branch_t branch);

// Returns the Boolean selector truth established by entering |region_index|.
// Keyed and selector-only branches return UNKNOWN.
loom_region_branch_truth_t loom_region_branch_region_truth(
    loom_region_branch_t branch, uint8_t region_index);

// Returns the branch region at |region_index|, or NULL for malformed inputs.
// Region 0 is the first physical region on the op; dialect-specific accessors
// define whether that is a default, then, or other semantic branch.
loom_region_t* loom_region_branch_region(const loom_module_t* module,
                                         loom_region_branch_t branch,
                                         uint8_t region_index);

// Returns the single-block terminator for a branch region when it matches the
// region descriptor's required terminator kind. Returns NULL for malformed
// inputs, multi-block regions, missing terminators, or wrong terminator kinds.
loom_op_t* loom_region_branch_region_terminator(const loom_module_t* module,
                                                loom_region_branch_t branch,
                                                uint8_t region_index);

// Returns true when a branch region consists only of its terminator and that
// terminator forwards exactly |expected_count| operands. The returned slice
// aliases the terminator operands and is valid until the op is rewritten.
bool loom_region_branch_region_yield_only_operands(
    const loom_module_t* module, loom_region_branch_t branch,
    uint8_t region_index, uint16_t expected_count,
    loom_value_slice_t* out_values);

// Builds the declared operand-only result yield at the builder's insertion
// point. The containing region must have LOOM_REGION_YIELDS_RESULTS.
iree_status_t loom_region_build_result_yield(loom_builder_t* builder,
                                             const loom_value_id_t* values,
                                             uint16_t value_count,
                                             loom_location_id_t location,
                                             loom_op_t** out_op);

//===----------------------------------------------------------------------===//
// MemoryAccess interface
//===----------------------------------------------------------------------===//

// Per-instance semantic modifiers for memory-access operations.
enum loom_memory_access_flag_bits_e {
  // Requires every dynamic access to execute as an independently observable
  // operation and preserves its order relative to other volatile accesses. A
  // target may decompose one logical access into multiple physical accesses.
  // This does not provide atomicity, synchronization, or a cache-coherence
  // guarantee.
  LOOM_MEMORY_ACCESS_FLAG_VOLATILE = 1u << 0,
  // Requires floating-point atomic addition to preserve subnormal inputs and
  // results. Without this flag the target may flush subnormals. Selection
  // consumes this numerical requirement; it is not a physical Low access flag.
  LOOM_MEMORY_ACCESS_FLAG_NOFTZ = 1u << 1,
  // A physical Low load/store is one indivisible atomic observation. Every
  // dynamic access remains observable and same-location issue order is
  // preserved. The selected instruction and alignment supply atomicity;
  // explicit fences/cache controls supply synchronization and visibility.
  // Unlike volatile, independent addresses do not require ordered completion.
  LOOM_MEMORY_ACCESS_FLAG_ATOMIC = 1u << 2,
  // Promises that the complete physical access lies within its allocation
  // root. Logical view indices remain subject to ordinary footprint proof.
  // This is a source contract and has no target execution semantics.
  LOOM_MEMORY_ACCESS_FLAG_ROOT_IN_BOUNDS = 1u << 3,
  // Permits this observation to be proven disjoint from another observation
  // carrying the same promise when their logical view element types differ.
  // Omission is type-universal. This changes no accessed bytes or execution
  // semantics and is consumed before physical Low memory flags are formed.
  LOOM_MEMORY_ACCESS_FLAG_TYPE_DISJOINT = 1u << 4,
  // A selected Low memory packet requests low retention. This physical
  // modifier adds no observability, ordering, or visibility requirement.
  LOOM_MEMORY_ACCESS_FLAG_NON_TEMPORAL = 1u << 5,
};
typedef uint8_t loom_memory_access_flags_t;

// Derives effective traits for a memory-access operation from its instance
// flags. Volatile accesses carry ObservableEffect in addition to their static
// read or write effects.
loom_trait_flags_t loom_memory_access_effective_traits(
    const loom_module_t* module, const loom_op_t* op);

// Returns true if |access| refers to a valid memory-access op. All accessor
// helpers below tolerate a NULL op vtable and return safe defaults.
static inline bool loom_memory_access_isa(loom_memory_access_t access) {
  return access.op != NULL && access.op_vtable != NULL &&
         access.op_vtable->memory_access != NULL;
}

// Casts |op| to loom_memory_access_t if it implements the MemoryAccess
// interface. Returns {NULL, NULL} if |op| is NULL or does not implement it.
// Safe to call unconditionally; callers check the result with
// loom_memory_access_isa().
loom_memory_access_t loom_memory_access_cast(const loom_module_t* module,
                                             const loom_op_t* op);

// Returns the memory operation family represented by the op shape.
loom_memory_access_operation_kind_t loom_memory_access_operation_kind(
    loom_memory_access_t access);

// Returns the per-access semantics. MemoryAccess operations use the shared
// memory-access vocabulary for their instance flags; the op generator
// enforces that contract even for operations without optional flags.
loom_memory_access_flags_t loom_memory_access_flags(
    loom_memory_access_t access);

// Returns true when the operand at |operand_index| is a written value,
// compare-exchange expected value, or compare-exchange replacement value.
bool loom_memory_access_operand_index_is_payload(loom_memory_access_t access,
                                                 uint16_t operand_index);

// Returns the accessed view or memory-object operand.
loom_value_id_t loom_memory_access_view(loom_memory_access_t access);

// Returns the logical view element type used for type-disjoint aliasing, or
// NONE when the access is type-universal. The operation and module are trusted
// verified compiler state.
loom_scalar_type_t loom_memory_access_alias_type(const loom_module_t* module,
                                                 loom_memory_access_t access);

// Returns whether two access alias types may describe overlapping storage.
// NONE is universal; two concrete types may alias only when equal.
static inline bool loom_memory_access_alias_types_may_alias(
    loom_scalar_type_t left, loom_scalar_type_t right) {
  return left == LOOM_SCALAR_TYPE_NONE || right == LOOM_SCALAR_TYPE_NONE ||
         left == right;
}

// Returns the compact-set member for one alias type. Bit zero represents a
// type-universal access; the remaining bits use loom_scalar_type_t ordinals
// directly.
static inline loom_scalar_type_set_t loom_memory_access_alias_type_set(
    loom_scalar_type_t type) {
  return (loom_scalar_type_set_t)(1u << type);
}

// Returns whether any member of |set| may alias |type|. An empty set describes
// no observations. A universal member or query aliases every nonempty set.
static inline bool loom_memory_access_alias_type_set_may_alias(
    loom_scalar_type_set_t set, loom_scalar_type_t type) {
  if (!set) {
    return false;
  }
  return type == LOOM_SCALAR_TYPE_NONE ||
         iree_any_bit_set(
             set, loom_memory_access_alias_type_set(LOOM_SCALAR_TYPE_NONE)) ||
         iree_any_bit_set(set, loom_memory_access_alias_type_set(type));
}

// Returns the physical byte-offset operand, or INVALID for logical accesses.
loom_value_id_t loom_memory_access_byte_offset(loom_memory_access_t access);

// Returns the written value or atomic update contribution operand.
loom_value_id_t loom_memory_access_value(loom_memory_access_t access);

// Returns the compare-exchange expected-value operand.
loom_value_id_t loom_memory_access_expected(loom_memory_access_t access);

// Returns the compare-exchange replacement-value operand.
loom_value_id_t loom_memory_access_replacement(loom_memory_access_t access);

// Returns the lane/activity mask operand.
loom_value_id_t loom_memory_access_mask(loom_memory_access_t access);

// Returns the passthrough operand for inactive result lanes.
loom_value_id_t loom_memory_access_passthrough(loom_memory_access_t access);

// Returns the per-lane offsets operand.
loom_value_id_t loom_memory_access_offsets(loom_memory_access_t access);

// Returns the dynamic logical-origin index operand slice.
loom_value_slice_t loom_memory_access_dynamic_indices(
    loom_memory_access_t access);

// Returns the static logical-origin indices attr.
loom_attribute_t loom_memory_access_static_indices(loom_memory_access_t access);

// Returns the atomic update-kind attr.
loom_attribute_t loom_memory_access_atomic_kind(loom_memory_access_t access);

// Returns the single atomic memory-ordering attr.
loom_attribute_t loom_memory_access_atomic_ordering(
    loom_memory_access_t access);

// Returns the compare-exchange success memory-ordering attr.
loom_attribute_t loom_memory_access_atomic_success_ordering(
    loom_memory_access_t access);

// Returns the compare-exchange failure memory-ordering attr.
loom_attribute_t loom_memory_access_atomic_failure_ordering(
    loom_memory_access_t access);

// Returns the atomic synchronization-scope attr.
loom_attribute_t loom_memory_access_atomic_scope(loom_memory_access_t access);

//===----------------------------------------------------------------------===//
// Op definition macros
//===----------------------------------------------------------------------===//
//
// Generated per-dialect ops.h files use these macros to define typed
// inline accessor functions for each op.
//
// Usage in generated ops.h:
//
//   // LOOM_OP_TEST_ADDI: Test binary integer op.
//   // %result = test.addi %lhs, %rhs : type
//   LOOM_DEFINE_ISA(loom_test_addi_isa, LOOM_OP_TEST_ADDI)
//   LOOM_DEFINE_OPERAND(loom_test_addi_lhs, 0)
//   LOOM_DEFINE_OPERAND(loom_test_addi_rhs, 1)
//   LOOM_DEFINE_RESULT(loom_test_addi_result, 0)

// Defines a function that checks if an op is of a specific kind.
#define LOOM_DEFINE_ISA(func_name, kind_enum)         \
  static inline bool func_name(const loom_op_t* op) { \
    return op != NULL && op->kind == (kind_enum);     \
  }

// Defines a function that reads a fixed operand by index.
#define LOOM_DEFINE_OPERAND(func_name, index)                    \
  static inline loom_value_id_t func_name(const loom_op_t* op) { \
    return loom_op_operands(op)[(index)];                        \
  }

// Defines functions that query and read an optional fixed operand by index.
#define LOOM_DEFINE_OPTIONAL_OPERAND(func_name, index)                \
  enum { func_name##_OPERAND_INDEX = (index) };                       \
  static inline bool func_name##_is_present(const loom_op_t* op) {    \
    return op->operand_count > (index);                               \
  }                                                                   \
  static inline loom_value_id_t func_name(const loom_op_t* op) {      \
    return func_name##_is_present(op) ? loom_op_operands(op)[(index)] \
                                      : LOOM_VALUE_ID_INVALID;        \
  }

// Defines a function that reads a fixed result by index.
#define LOOM_DEFINE_RESULT(func_name, index)                     \
  static inline loom_value_id_t func_name(const loom_op_t* op) { \
    return loom_op_results(op)[(index)];                         \
  }

// Defines a function that returns the variadic operand tail as a value
// slice. |fixed_count| is the number of non-variadic operands before
// the variadic tail.
#define LOOM_DEFINE_VARIADIC_OPERANDS(func_name, fixed_count)       \
  static inline loom_value_slice_t func_name(const loom_op_t* op) { \
    loom_value_slice_t slice;                                       \
    slice.values = loom_op_operands(op) + (fixed_count);            \
    slice.count = (uint16_t)(op->operand_count - (fixed_count));    \
    return slice;                                                   \
  }

// Defines a function that reads a single segmented operand field. The op kind
// must store operand segment counts in trailing storage.
#define LOOM_DEFINE_SEGMENTED_OPERAND(func_name, field_index)            \
  static inline loom_value_id_t func_name(const loom_op_t* op) {         \
    const uint16_t* counts = loom_op_const_operand_segment_counts(op);   \
    uint16_t start = 0;                                                  \
    for (uint8_t _i = 0; _i < (field_index); ++_i) {                     \
      start += counts[_i];                                               \
    }                                                                    \
    return counts[(field_index)] > 0 ? loom_op_const_operands(op)[start] \
                                     : LOOM_VALUE_ID_INVALID;            \
  }

// Defines functions that query and read an optional segmented operand field.
#define LOOM_DEFINE_SEGMENTED_OPTIONAL_OPERAND(func_name, field_index)  \
  enum { func_name##_OPERAND_FIELD_INDEX = (field_index) };             \
  static inline bool func_name##_is_present(const loom_op_t* op) {      \
    return loom_op_const_operand_segment_counts(op)[(field_index)] > 0; \
  }                                                                     \
  static inline loom_value_id_t func_name(const loom_op_t* op) {        \
    const uint16_t* counts = loom_op_const_operand_segment_counts(op);  \
    if (counts[(field_index)] == 0) return LOOM_VALUE_ID_INVALID;       \
    uint16_t start = 0;                                                 \
    for (uint8_t _i = 0; _i < (field_index); ++_i) {                    \
      start += counts[_i];                                              \
    }                                                                   \
    return loom_op_const_operands(op)[start];                           \
  }

// Defines a function that returns a segmented operand field as a value slice.
#define LOOM_DEFINE_SEGMENTED_OPERANDS(func_name, field_index)         \
  static inline loom_value_slice_t func_name(const loom_op_t* op) {    \
    const uint16_t* counts = loom_op_const_operand_segment_counts(op); \
    uint16_t start = 0;                                                \
    for (uint8_t _i = 0; _i < (field_index); ++_i) {                   \
      start += counts[_i];                                             \
    }                                                                  \
    return (loom_value_slice_t){                                       \
        /*.values=*/loom_op_operands(op) + start,                      \
        /*.count=*/counts[(field_index)],                              \
    };                                                                 \
  }

// Defines a function that returns the variadic result tail as a value
// slice. |fixed_count| is the number of non-variadic results before
// the variadic tail.
#define LOOM_DEFINE_VARIADIC_RESULTS(func_name, fixed_count)        \
  static inline loom_value_slice_t func_name(const loom_op_t* op) { \
    loom_value_slice_t slice;                                       \
    slice.values = loom_op_results(op) + (fixed_count);             \
    slice.count = (uint16_t)(op->result_count - (fixed_count));     \
    return slice;                                                   \
  }

// Defines a function that reads a region by index.
#define LOOM_DEFINE_REGION(func_name, index)                    \
  static inline loom_region_t* func_name(const loom_op_t* op) { \
    return loom_op_regions(op)[(index)];                        \
  }

// Defines a function that reads an optional region by index.
#define LOOM_DEFINE_OPTIONAL_REGION(func_name, index)                        \
  enum { func_name##_REGION_INDEX = (index) };                               \
  static inline loom_region_t* func_name(const loom_op_t* op) {              \
    return (index) < op->region_count ? loom_op_regions(op)[(index)] : NULL; \
  }

// Defines a function that reads a successor block by index.
#define LOOM_DEFINE_SUCCESSOR(func_name, index)                \
  static inline loom_block_t* func_name(const loom_op_t* op) { \
    return loom_op_successors(op)[(index)];                    \
  }

// Defines a function that returns the variadic region tail as a slice.
// |fixed_count| is the number of non-variadic regions before the tail.
#define LOOM_DEFINE_VARIADIC_REGIONS(func_name, fixed_count)         \
  static inline loom_region_slice_t func_name(const loom_op_t* op) { \
    loom_region_slice_t slice;                                       \
    slice.regions = loom_op_regions(op) + (fixed_count);             \
    slice.count = (uint8_t)(op->region_count - (fixed_count));       \
    return slice;                                                    \
  }

// Defines a function that returns the variadic successor tail as a slice.
// |fixed_count| is the number of non-variadic successors before the tail.
#define LOOM_DEFINE_VARIADIC_SUCCESSORS(func_name, fixed_count)         \
  static inline loom_successor_slice_t func_name(const loom_op_t* op) { \
    loom_successor_slice_t slice;                                       \
    slice.blocks = loom_op_successors(op) + (fixed_count);              \
    slice.count = (uint8_t)(op->successor_count - (fixed_count));       \
    return slice;                                                       \
  }

// Defines a function that reads the per-instance flags byte.
// Used for fast-math flags (float ops) and overflow flags (integer ops).
#define LOOM_DEFINE_INSTANCE_FLAGS(func_name)            \
  static inline uint8_t func_name(const loom_op_t* op) { \
    return op->instance_flags;                           \
  }

//===----------------------------------------------------------------------===//
// Use-def list maintenance
//===----------------------------------------------------------------------===//
//
// These functions keep value use lists always-correct. All operand
// mutations must go through these functions (or the builder finalize
// path) to maintain the invariant that every operand has a corresponding
// use entry on the referenced value.

// Replaces an attribute on a constructed operation, maintaining exact SSA
// attribute uses, operand ownership, effective traits, and direct summaries.
// After finalization, raw attribute writes must preserve these properties.
iree_status_t loom_op_set_attr(loom_module_t* module, loom_op_t* op,
                               uint8_t attribute_index,
                               loom_attribute_t attribute);

// Links a symbol-defining op to its symbol table entry using the op's generated
// symbol definition descriptor. Sets the symbol's defining op, definition
// descriptor, and legacy bytecode kind. Idempotent.
void loom_module_link_symbol_defining_op(loom_module_t* module, loom_op_t* op,
                                         const loom_op_vtable_t* vtable);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_OPS_OP_DEFS_H_
