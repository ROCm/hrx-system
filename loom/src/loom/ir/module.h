// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Module construction: create modules, define values, intern strings and
// types, create blocks and regions, insert ops into blocks.
//
// Allocations use module-owned arenas backed by a shared block pool. Persistent
// dependency facts are independent of speculative payload checkpoints.
// Module values, locations, types and string views use stable fixed-capacity
// segments. Hints size interner buckets and remaining contiguous metadata
// tables when available.
//
// Thread safety: modules are single-owner. No locks. Parallel compilation
// uses separate modules with separate arenas.

#ifndef LOOM_IR_MODULE_H_
#define LOOM_IR_MODULE_H_

#include "iree/base/api.h"
#include "iree/base/internal/arena.h"
#include "loom/ir/attribute_schema.h"
#include "loom/ir/ir.h"
#include "loom/ir/module_source.h"
#include "loom/ir/type_dependencies.h"
#include "loom/ir/value_refs.h"
#include "loom/ir/value_replacement.h"

#ifdef __cplusplus
extern "C" {
#endif

// Capacity hints from bytecode header or source module (for cloning).
// NULL = use defaults (text parsing, test construction).
typedef struct loom_module_size_hints_t {
  // Expected interned string count, sizing content-interner buckets only.
  iree_host_size_t string_count;
  // Expected interned type count.
  iree_host_size_t type_count;
  // Expected interned encoding count.
  iree_host_size_t encoding_count;
  // Expected source identifier count.
  iree_host_size_t source_count;
  // Expected module symbol count.
  iree_host_size_t symbol_count;
} loom_module_size_hints_t;

// Growth factor applied to row-table and intern-bucket size hints at creation:
//   actual_capacity = (iree_host_size_t)(count * LOOM_MODULE_GROWTH_FACTOR)
// Provides headroom for passes that add values/ops during compilation.
// Tunable: profile real compilation pipelines to find the right value.
#define LOOM_MODULE_GROWTH_FACTOR 1.5f

// Creates a new empty module. Its arenas allocate from |block_pool| and own all
// IR created through the module. Destruction releases arena storage, returning
// pooled blocks in batches without individually freeing IR nodes. The module
// struct is stored in its arena. |host_allocator| is retained for compiler
// operations that derive modules or associated host objects.
//
// |hints| may be NULL for default capacities (text parsing, tests). When
// non-NULL, hints size contiguous tables and intern buckets with growth
// headroom. Value, location, canonical type and string-view rows remain lazy.
iree_status_t loom_module_allocate(loom_context_t* context,
                                   iree_string_view_t name,
                                   iree_arena_block_pool_t* block_pool,
                                   const loom_module_size_hints_t* hints,
                                   iree_allocator_t host_allocator,
                                   loom_module_t** out_module);

// Destroys a module and releases its arena blocks to the shared pool.
void loom_module_free(loom_module_t* module);

// Returns the module's body block. All top-level ops (function
// definitions, globals, executables) live in this block.
static inline loom_block_t* loom_module_block(loom_module_t* module) {
  return loom_region_entry_block(module->body);
}

// Returns true when |op| is a direct child of |module|'s body. This checks
// structural ownership rather than the cached parent_op link so that malformed
// or partially constructed IR cannot appear module-scoped merely because its
// ancestry link is absent.
static inline bool loom_op_is_direct_module_child(const loom_module_t* module,
                                                  const loom_op_t* op) {
  return module && op && op->parent_block &&
         op->parent_block->parent_region == module->body;
}

// Sets the type of a value by ID and replaces its active dependency ownership.
// Failure leaves the value's type and active ownership unchanged.
iree_status_t loom_module_set_value_type(loom_module_t* module,
                                         loom_value_id_t value_id,
                                         loom_type_t type);

// Sets the optional SSA display name for |value_id|. The name must be invalid
// or reference an existing module string. This does not update parser scopes or
// any other name lookup side table; callers own the lookup structure they use
// while constructing IR.
iree_status_t loom_module_set_value_name(loom_module_t* module,
                                         loom_value_id_t value_id,
                                         loom_string_id_t name_id);

// Copies the optional SSA display name from |source_value_id| to
// |target_value_id| when the source is named and the target is still unnamed.
iree_status_t loom_module_copy_value_name(loom_module_t* module,
                                          loom_value_id_t source_value_id,
                                          loom_value_id_t target_value_id);

// Copies the optional SSA display name from |source_value_id| to
// |target_value_id| even when the target already has a display name.
iree_status_t loom_module_overwrite_value_name(loom_module_t* module,
                                               loom_value_id_t source_value_id,
                                               loom_value_id_t target_value_id);

// Moves the optional SSA display name from |source_value_id| to
// |target_value_id|, clearing the source. If the source is unnamed this leaves
// both values unchanged.
iree_status_t loom_module_move_value_name(loom_module_t* module,
                                          loom_value_id_t source_value_id,
                                          loom_value_id_t target_value_id);

// Clears the optional SSA display name on |value_id|.
iree_status_t loom_module_clear_value_name(loom_module_t* module,
                                           loom_value_id_t value_id);

// Derives |target_value_id|'s display name from |source_value_id| by appending
// "_<suffix>" when the source is explicitly named and the target is unnamed.
// Anonymous source values stay anonymous so compiler-generated IR does not
// intern names in bulk. |suffix| is a snake_case word without a leading
// underscore. Temporary concatenation storage comes from |scratch_arena|; the
// final interned string is owned by |module|.
iree_status_t loom_module_try_set_derived_value_name(
    loom_module_t* module, loom_value_id_t source_value_id,
    loom_value_id_t target_value_id, iree_string_view_t suffix,
    iree_arena_allocator_t* scratch_arena);

// Removes active dependency ownership while retaining the stored type and its
// declared membership. Used when the carrier no longer keeps referenced values
// alive, such as after op erasure. A later refresh can restore ownership.
void loom_module_drop_value_type_uses(loom_module_t* module,
                                      loom_value_id_t value_id);

// Reactivates one value's retained declared dependencies.
//
// References to values that do not exist yet remain inactive; a later refresh
// after defining those values includes them. Failure preserves active
// ownership. Structural validation remains the verifier's job.
iree_status_t loom_module_refresh_value_type_uses(loom_module_t* module,
                                                  loom_value_id_t value_id);

// Returns the type of a block argument by index.
static inline loom_type_t loom_block_arg_type(const loom_module_t* module,
                                              const loom_block_t* block,
                                              uint16_t arg_index) {
  IREE_ASSERT(arg_index < block->arg_count);
  return loom_module_value_type(module, block->arg_ids[arg_index]);
}

// Defines a fresh SSA value in the module's value table with the given type.
// The stored type is canonicalized through the module type interner unless it
// is NONE. Returns the value ID in the module value table. The
// value's def pointer is unset; the builder fills it when finalizing the
// defining op or loom_block_add_arg fills it for block arguments.
iree_status_t loom_module_define_value(loom_module_t* module, loom_type_t type,
                                       loom_value_id_t* out_value_id);

// Defines a contiguous range of fresh SSA values with NONE types. Every value
// is unnamed and has no defining operation. Decoders may use the returned base
// ID to reserve forward references before assigning types and definitions.
// Returns LOOM_VALUE_ID_INVALID when |count| is zero.
iree_status_t loom_module_define_untyped_values(
    loom_module_t* module, iree_host_size_t count,
    loom_value_id_t* out_base_value_id);

// Acquires the module value-ordinal scratch table for one compiler frame.
//
// Mutable modules are single-owner, so only one active local value mapping is
// allowed at a time. The scratch entries are initialized to
// LOOM_VALUE_ORDINAL_INVALID when storage grows. Callers register touched
// value IDs, use the mapping while their frame is active, clear exactly those
// touched value IDs, and release the table before the frame ends.
void loom_module_value_ordinal_scratch_acquire(loom_module_t* module);

// Releases the module value-ordinal scratch table after the owning compiler
// frame has cleared all value IDs it registered.
void loom_module_value_ordinal_scratch_release(loom_module_t* module);

// Acquires |scratch| as a value-id indexed zeroed u32 table. Entries in the
// caller-specified active value range are reset to zero. Callers must release
// before any other scratch mode can acquire the same storage.
void loom_value_u32_scratch_acquire_zeroed(loom_value_u32_scratch_t* scratch,
                                           iree_host_size_t value_count);

// Releases |scratch| from zeroed u32 payload use.
void loom_value_u32_scratch_release_zeroed(loom_value_u32_scratch_t* scratch);

// Loads one row from an acquired value-id indexed u32 scratch table.
static inline uint32_t loom_value_u32_scratch_load(
    const loom_value_u32_scratch_t* scratch, loom_value_id_t value_id) {
  IREE_ASSERT(value_id < scratch->value_table->count);
  return *loom_value_table_const_u32_scratch(scratch->value_table, value_id);
}

// Stores one row in an acquired value-id indexed u32 scratch table.
static inline void loom_value_u32_scratch_store(
    loom_value_u32_scratch_t* scratch, loom_value_id_t value_id,
    uint32_t value) {
  IREE_ASSERT(value_id < scratch->value_table->count);
  *loom_value_table_u32_scratch(scratch->value_table, value_id) = value;
}

// Returns true while a compiler frame owns the module value-ordinal scratch
// map.
static inline bool loom_module_value_ordinal_scratch_is_active(
    const loom_module_t* module) {
  return module->scratch.values.state ==
         LOOM_VALUE_U32_SCRATCH_STATE_ACQUIRED_ORDINALS;
}

// Registers |value_id| with |ordinal| in the active value-ordinal scratch map.
static inline void loom_module_value_ordinal_scratch_set(
    loom_module_t* module, loom_value_id_t value_id,
    loom_value_ordinal_t ordinal) {
  loom_value_u32_scratch_t* scratch = &module->scratch.values;
  IREE_ASSERT_EQ(scratch->state,
                 LOOM_VALUE_U32_SCRATCH_STATE_ACQUIRED_ORDINALS);
  IREE_ASSERT(value_id < module->values.count);
  IREE_ASSERT(ordinal != LOOM_VALUE_ORDINAL_INVALID);
  IREE_ASSERT_EQ(loom_value_u32_scratch_load(scratch, value_id),
                 LOOM_VALUE_ORDINAL_INVALID);
  loom_value_u32_scratch_store(scratch, value_id, ordinal);
}

// Clears a previously-registered |value_id| from the active value-ordinal
// scratch map.
static inline void loom_module_value_ordinal_scratch_clear(
    loom_module_t* module, loom_value_id_t value_id) {
  loom_value_u32_scratch_t* scratch = &module->scratch.values;
  IREE_ASSERT_EQ(scratch->state,
                 LOOM_VALUE_U32_SCRATCH_STATE_ACQUIRED_ORDINALS);
  IREE_ASSERT(value_id < module->values.count);
  loom_value_u32_scratch_store(scratch, value_id, LOOM_VALUE_ORDINAL_INVALID);
}

// Returns the active local ordinal for |value_id|, or INVALID when the active
// frame did not register that value.
static inline loom_value_ordinal_t loom_module_value_ordinal_scratch_lookup(
    const loom_module_t* module, loom_value_id_t value_id) {
  const loom_value_u32_scratch_t* scratch = &module->scratch.values;
  IREE_ASSERT_EQ(scratch->state,
                 LOOM_VALUE_U32_SCRATCH_STATE_ACQUIRED_ORDINALS);
  if (value_id >= module->values.count) {
    return LOOM_VALUE_ORDINAL_INVALID;
  }
  return loom_value_u32_scratch_load(scratch, value_id);
}

// Attaches the file header to |module|. Each line omits the leading // and its
// conventional single separating space; additional indentation remains part
// of the payload. An optional trailing LF retains a blank line between header
// paragraphs, distinct from an empty payload representing a bare // line.
// The final paragraph has no trailing LF. The payloads are copied into
// |module|. A module has at most one file header attachment.
iree_status_t loom_module_attach_file_header(loom_module_t* module,
                                             const iree_string_view_t* lines,
                                             iree_host_size_t line_count);

// Attaches leading source comments to |op|. Lines use the same normalized
// payload convention as loom_module_attach_file_header, without paragraph LFs.
iree_status_t loom_module_attach_op_comments(loom_module_t* module,
                                             const loom_op_t* op,
                                             const iree_string_view_t* comments,
                                             iree_host_size_t comment_count);

// Attaches leading source comments to |block| using normalized line payloads.
// Only explicit block labels need comments; unlabeled entry blocks leave
// comments attached to the following op.
iree_status_t loom_module_attach_block_comments(
    loom_module_t* module, const loom_block_t* block,
    const iree_string_view_t* comments, iree_host_size_t comment_count);

// Looks up the file header attached to |module|. Returns NULL when absent and
// sets |out_line_count| to zero.
const iree_string_view_t* loom_module_file_header(
    const loom_module_t* module, iree_host_size_t* out_line_count);

// Looks up leading source comments attached to |op|. Returns NULL when |op| has
// no comments and sets |out_comment_count| to zero.
const iree_string_view_t* loom_module_op_comments(
    const loom_module_t* module, const loom_op_t* op,
    iree_host_size_t* out_comment_count);

// Looks up leading source comments attached to |block|. Returns NULL when
// |block| has no comments and sets |out_comment_count| to zero.
const iree_string_view_t* loom_module_block_comments(
    const loom_module_t* module, const loom_block_t* block,
    iree_host_size_t* out_comment_count);

// Refreshes active type ownership from retained declared dependencies,
// including bodyless signature arguments retained by their declaration's
// operand uses. Dependent types must be installed through the module setters.
// This operation restores dropped ownership and includes newly defined forward
// references; it does not rediscover dependencies from raw payload writes.
// Allocation failure preserves all active ownership so the refresh can be
// retried.
iree_status_t loom_module_recompute_type_uses(loom_module_t* module);

// Returns true if |value_id| is referenced by any currently-active value type.
bool loom_module_value_has_type_uses(const loom_module_t* module,
                                     loom_value_id_t value_id);

// Returns true if |value_id| has an operand use or is referenced by an active
// type or operation attribute. All three use kinds retain the value.
static inline bool loom_module_value_has_uses(const loom_module_t* module,
                                              loom_value_id_t value_id) {
  const loom_value_t* value = loom_module_value(module, value_id);
  return !loom_value_has_no_uses(value) ||
         loom_value_has_attribute_uses(value) ||
         loom_module_value_has_type_uses(module, value_id);
}

// Returns true if any currently-active value type embeds an SSA reference.
static inline bool loom_module_has_active_type_uses(
    const loom_module_t* module) {
  return module->type_uses.active_carrier_count > 0;
}

// Begins iterating distinct active carriers referencing |value_id|.
// Mutation invalidates the cursor; order is deterministic but unspecified.
static inline void loom_module_value_type_users(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_type_use_iterator_t* out_iterator) {
  loom_type_users_begin(&module->type_uses, value_id, out_iterator);
}

// Begins iterating distinct active dependencies of |value_id|'s type in
// increasing provider-ID order. Mutation invalidates the cursor.
static inline void loom_module_value_type_dependencies(
    const loom_module_t* module, loom_value_id_t value_id,
    loom_type_use_iterator_t* out_iterator) {
  loom_type_dependencies_begin(&module->type_uses, value_id, out_iterator);
}

// Interns a string in the module's string table. If an identical string
// already exists, returns its ID. Otherwise, arena-allocates a copy of
// the string data and appends a new entry.
iree_status_t loom_module_intern_string(loom_module_t* module,
                                        iree_string_view_t string,
                                        loom_string_id_t* out_string_id);

// Looks up a string in the module's intern table without inserting a new entry.
// Returns LOOM_STRING_ID_INVALID if |string| has not been interned.
loom_string_id_t loom_module_lookup_string(const loom_module_t* module,
                                           iree_string_view_t string);

// Canonicalizes a trusted mutable symbol-reference array in place.
//
// Every reference must name a module-local symbol. Exact symbol-name bytes
// define ordering and identity. Returns one duplicate reference when two
// symbols have the same name or a null reference when the set is unique. The
// array remains caller-owned and is not retained by |module|.
loom_symbol_ref_t loom_module_canonicalize_symbol_set(
    const loom_module_t* module, loom_symbol_ref_t* refs, uint16_t ref_count);

// Tries to build a symbol-set attribute in |module|.
//
// The input may be in any order and may point to temporary storage. Every
// reference must name a module-local symbol. Exact symbol-name bytes define
// ordering and identity. A duplicate name is reported through
// |out_duplicate_ref| without constructing an error status so text parsers can
// attach a structured diagnostic to the authored occurrences; |out_attr| is
// absent in that case. Otherwise the sorted immutable payload is copied into
// the module arena and |out_duplicate_ref| is null.
iree_status_t loom_module_try_make_symbol_set(
    loom_module_t* module, loom_symbol_ref_array_t refs,
    loom_symbol_ref_t* out_duplicate_ref, loom_attribute_t* out_attr);

// Canonicalizes one attribute value into module-owned storage.
//
// Pointer-backed payloads in |value| may use temporary storage and are copied
// recursively. String, type, encoding, symbol, and SSA value references must
// already use |module| identities. |descriptor| supplies the field contract
// for descriptor-backed kinds and may be NULL for a generic attribute value.
iree_status_t loom_module_make_canonical_attribute(
    loom_module_t* module, const loom_attr_descriptor_t* descriptor,
    loom_attribute_t value, loom_attribute_t* out_value);

// Sorts mutable dictionary entries by their module-interned key spelling.
// All keys must already be valid string IDs in |module|. Values move with their
// keys and are otherwise unchanged; duplicate keys remain adjacent. Ordering
// uses linear comparisons for ordered input and O(n log n) comparisons in the
// worst case, without allocating scratch storage.
void loom_module_sort_attr_dict_entries(const loom_module_t* module,
                                        loom_named_attr_t* entries,
                                        iree_host_size_t count);

// Builds a canonical DICT attribute in |module| from |entries|.
//
// The input entries may be in any order and may point to temporary storage.
// Each name_id must refer to a string interned in |module|. The builder
// recursively canonicalizes nested DICT values, sorts entries by key spelling,
// rejects duplicate keys, arena-copies the resulting immutable entry array,
// and stores the canonical wrapper in |out_attr|. Ordering uses linear key
// comparisons for sorted input and O(n log n) comparisons in the worst case,
// with no scratch allocation beyond the owned entries and payload copies.
iree_status_t loom_module_make_canonical_attr_dict(
    loom_module_t* module, loom_named_attr_slice_t entries,
    loom_attribute_t* out_attr);

// Builds a descriptor-backed PARAMETERIZED attribute in |module|.
//
// |parameters| is indexed by the registered family descriptor and may point to
// temporary storage. Required fields must be present and optional fields use
// LOOM_ATTR_ABSENT. Aggregate payloads are recursively copied and canonicalized
// into the module arena before the immutable value is returned in |out_attr|.
iree_status_t loom_module_make_parameterized_attr(
    loom_module_t* module, loom_parameterized_attr_kind_t family_kind,
    const loom_attribute_t* parameters, iree_host_size_t parameter_count,
    loom_attribute_t* out_attr);

// Builds a descriptor-backed PARAMETERIZED_ARRAY attribute in |module|.
//
// |attributes| may point to temporary storage. Every element must be a
// registered PARAMETERIZED attribute. Element slots and nested aggregate
// payloads are recursively copied and canonicalized into the module arena.
// Exact-family constraints belong to the field descriptor and are checked by
// construction/parsing paths that own that descriptor.
iree_status_t loom_module_make_parameterized_attr_array(
    loom_module_t* module, loom_parameterized_attr_array_t attributes,
    loom_attribute_t* out_attr);

// Builds a descriptor-backed type in |module|.
//
// |parameters| is indexed by |descriptor| and may point to temporary storage.
// The explicit descriptor is borrowed, is not rebound through the context,
// and must outlive the module. Generated constructors use the keyed entry
// below. Required fields must be present and optional fields use
// LOOM_ATTR_ABSENT. Generic parameter arrays are recursively copied and
// interned. A compact inline enum is packed directly into the returned type
// without allocating when |out_type_id| is NULL. When |out_type_id| is
// provided, both representations are interned and their canonical module ID is
// returned alongside |out_type|.
iree_status_t loom_module_make_parameterized_type(
    loom_module_t* module,
    const loom_parameterized_type_descriptor_t* descriptor,
    const loom_attribute_t* parameters, iree_host_size_t parameter_count,
    loom_type_t* out_type, loom_type_id_t* out_type_id);

// Constructs and interns a generated indirect type using the module context's
// registered descriptor. Parameter and output conventions match explicit
// descriptor construction above. An absent family is an invalid API request;
// construction never substitutes a caller-local descriptor.
iree_status_t loom_module_make_parameterized_type_by_kind(
    loom_module_t* module, loom_parameterized_type_kind_t kind,
    const loom_attribute_t* parameters, iree_host_size_t parameter_count,
    loom_type_t* out_type, loom_type_id_t* out_type_id);

// Builds a fresh canonical DICT attribute from |base_entries| plus |updates|.
//
// |base_entries| is the existing dict content to patch, usually from a
// generated AttrDict accessor. |updates| may be in any order. Each update
// either inserts/replaces one key or removes it. Duplicate keys in |updates|
// are rejected so patch semantics stay order-independent. Replacement values
// are recursively canonicalized, unchanged base values are reused by value, and
// the resulting entry array is arena-owned by |module|. Input arrays remain
// unchanged; temporary update ordering is released before returning. The entry
// limit applies to the actual result, including removals and replacements,
// rather than the sum of the two input counts. Failures leave |*out_attr|
// absent.
iree_status_t loom_module_replace_canonical_attr_dict(
    loom_module_t* module, loom_named_attr_slice_t base_entries,
    loom_named_attr_update_slice_t updates, loom_attribute_t* out_attr);

// Verifies that |attr| is a canonical DICT attribute relative to |module|.
// Non-empty entries must be sorted by key spelling, duplicate-free, and
// recursively canonical. Returns INVALID_ARGUMENT for malformed dict attrs.
iree_status_t loom_module_verify_canonical_attr_dict(
    const loom_module_t* module, loom_attribute_t attr);

// Adds an encoding instance to the module's encoding table.
// Deduplicates by family name and parameter equality: if an identical encoding
// already exists, returns its 1-based ID without adding a new entry. Alias
// names are display-only, but they must remain unique across structurally
// distinct encodings so text output can emit unambiguous alias definitions.
// `name_id` and `alias_id` must be pre-interned in the module's string table.
// Parameters may point to temporary storage; they are recursively
// canonicalized into module-owned arena storage. Duplicate candidates release
// their copied parameters. Failure preserves existing encoding rows and their
// index; family-alias expansion may still intern string names before failing.
iree_status_t loom_module_add_encoding(loom_module_t* module,
                                       const loom_encoding_t* encoding,
                                       uint16_t* out_encoding_id);

// Looks up a canonical display alias without modifying the module. Returns
// the encoding's 1-based ID, or zero when the name has no canonical owner.
// Alternate source spellings are owned by the parser, not this index.
uint16_t loom_module_find_encoding_alias(const loom_module_t* module,
                                         loom_string_id_t alias_id);

// Returns the encoding at a 1-based index, or NULL if out of range.
static inline const loom_encoding_t* loom_module_encoding(
    const loom_module_t* module, uint16_t encoding_id) {
  if (encoding_id == 0 || encoding_id > module->encodings.count) {
    return NULL;
  }
  return &module->encodings.entries[encoding_id - 1];
}

// Returns the registered family vtable for |encoding|, or NULL when the
// encoding belongs to a permissive context with no registered families.
const loom_encoding_vtable_t* loom_module_encoding_vtable(
    const loom_module_t* module, const loom_encoding_t* encoding);

// Returns the registered descriptor for |encoding|, or NULL when a permissive
// context has no registered family. |encoding| must be a valid module entry.
static inline const loom_encoding_family_descriptor_t*
loom_module_encoding_family_descriptor(const loom_module_t* module,
                                       const loom_encoding_t* encoding) {
  const loom_encoding_vtable_t* vtable =
      loom_module_encoding_vtable(module, encoding);
  return vtable ? vtable->descriptor : NULL;
}

// Interns a type in the module's type table. If a structurally identical type
// already exists, returns the existing entry by value. Otherwise appends a new
// entry. Structural dependencies such as shaped element types, function
// argument/result types, and dialect type parameters are interned first so the
// type table always contains the closure required by serializers. Static
// encodings referenced by the type or its dependencies must already
// exist in the module. Encoding parameters likewise reference only existing
// types and encodings, keeping the combined dependency graph acyclic.
// Pointer-backed payload owned by |type| may be temporary or foreign-allocated.
// Import processes each distinct compound payload once and retains canonical
// immediate children, preserving shared structure instead of expanding it.
// Exact module-owned payload identities resolve without a structural walk.
iree_status_t loom_module_intern_type(loom_module_t* module, loom_type_t type,
                                      loom_type_t* out_interned_type);

// Looks up a structurally identical type without modifying the module.
// Returns LOOM_TYPE_ID_INVALID when |type| is not already canonical in
// |module|. Pointer-backed payload may be temporary or foreign-owned for the
// duration of the call.
loom_type_id_t loom_module_lookup_type_id(const loom_module_t* module,
                                          loom_type_t type);

// Interns a type and returns its canonical type-table ID.
iree_status_t loom_module_intern_type_id(loom_module_t* module,
                                         loom_type_t type,
                                         loom_type_id_t* out_type_id);

// Interns one type with pre-interned explicit structural dependencies.
//
// |structural_dependency_ids| lists function arguments/results, dialect type
// parameters, or a typed register's value type in representation order. It is
// empty for all other type kinds. The IDs supply the canonical child
// identities; |type| supplies the parent metadata (function counts, dialect
// name, register carrier). Its child payload entries are not read. Parent
// metadata may be temporary; only its top-level payload is copied because
// nested payloads are retained by the canonical dependency entries. Shaped
// scalar element types are interned implicitly to preserve the module's
// serializer closure even when a selective reader has not reached a separate
// scalar type-table entry.
// All static encoding attachments must already exist in the module.
//
// This is the shared construction path for type import and validated serialized
// type tables. General callers with arbitrary recursive type values use
// loom_module_intern_type_id instead.
iree_status_t loom_module_intern_topological_type_id(
    loom_module_t* module, loom_type_t type,
    const loom_type_id_t* structural_dependency_ids,
    iree_host_size_t structural_dependency_count, loom_type_id_t* out_type_id);

// Looks up one type assembled over existing canonical immediate dependencies
// without modifying the module. The representation and dependency ordering
// follow loom_module_intern_topological_type_id. Returns
// LOOM_TYPE_ID_INVALID when the assembled type is absent.
loom_type_id_t loom_module_lookup_topological_type_id(
    const loom_module_t* module, loom_type_t type,
    const loom_type_id_t* structural_dependency_ids,
    iree_host_size_t structural_dependency_count);

// Interns a function type directly from argument and result type arrays. If a
// structurally identical function type already exists, returns the canonical
// module-owned entry without cloning. Otherwise, imports signature
// dependencies, retains their canonical entries in a new module-owned signature
// payload, and appends a new interned type.
//
// |arg_types| and |result_types| may point to temporary parser scratch as long
// as they remain valid for the duration of this call.
iree_status_t loom_module_intern_function_type(loom_module_t* module,
                                               const loom_type_t* arg_types,
                                               uint16_t arg_count,
                                               const loom_type_t* result_types,
                                               uint16_t result_count,
                                               loom_type_t* out_interned_type);

// Interns a register type carrying a semantic value type. Carrier payload
// interpretation remains target-owned. The semantic value type is imported once
// and retained canonically when constructing a new register payload.
iree_status_t loom_module_intern_register_type(loom_module_t* module,
                                               uint64_t carrier_payload0,
                                               uint64_t carrier_payload1,
                                               loom_type_t value_type,
                                               loom_type_t* out_interned_type);

// Adds a location entry to the module's location table and returns
// its ID. The entry is arena-allocated. Entry 0 is always
// LOOM_LOCATION_NONE (reserved automatically on first call).
iree_status_t loom_module_add_location(loom_module_t* module,
                                       loom_location_entry_t entry,
                                       loom_location_id_t* out_location_id);

// Attaches compact parser-captured field spans to a file location entry.
//
// |location_id| must reference an existing LOOM_LOCATION_FILE entry owned by
// |module|, and |field_spans| must contain |field_span_count| nonzero entries.
// The spans are copied into module-owned arena storage, so the caller may pass
// parser scratch storage. This compiler-internal fixed-representation entry
// point consumes parser-established invariants and keeps compact text parsing
// free of physical-format dispatch.
iree_status_t loom_module_attach_location_compact_field_spans(
    loom_module_t* module, loom_location_id_t location_id,
    const loom_location_compact_field_span_t* field_spans,
    uint16_t field_span_count);

// Attaches parser-captured field spans to a file location entry.
//
// |location_id| must reference an existing LOOM_LOCATION_FILE entry owned by
// |module|. |field_spans.data| is copied into module-owned arena storage, so
// the caller may pass parser scratch storage. Returns INVALID_ARGUMENT if the
// location is not a file range, the location ID is out of range, the physical
// span array is malformed, or spans were already attached to that location.
iree_status_t loom_module_attach_location_field_spans(
    loom_module_t* module, loom_location_id_t location_id,
    loom_location_field_span_array_t field_spans);

// Looks up a symbol by name. Returns the symbol index (0-based) or
// LOOM_SYMBOL_ID_INVALID if not found. O(n) linear scan — suitable
// for diagnostics and ad-hoc queries, not hot paths. For bulk
// lookups during parsing, use loom_symbol_map_t instead.
uint16_t loom_module_find_symbol(const loom_module_t* module,
                                 loom_string_id_t name_id);

// Adds a symbol to the module's symbol table. The name_id must be
// pre-interned via loom_module_intern_string. The symbol is zero-
// initialized except for the name_id. Returns the 0-based symbol
// index. Fails with RESOURCE_EXHAUSTED if the symbol count would
// exceed LOOM_SYMBOL_ID_INVALID (the symbol_id field width).
//
// Does NOT check for duplicates — callers should use
// loom_module_find_symbol first if deduplication is needed.
iree_status_t loom_module_add_symbol(loom_module_t* module,
                                     loom_string_id_t name_id,
                                     uint16_t* out_symbol_id);

// Validates the structural contract of the flat module symbol table.
//
// Every symbol name must reference the module string table and every linked
// definition must be a direct child of the module body. Invalid IR remains
// representable for diagnostics, but consumers that publish or index the flat
// symbol table must call this before treating its entries as module-level
// identities.
iree_status_t loom_module_validate_symbol_definitions(
    const loom_module_t* module);

// Removes symbol-table tombstones and rewrites module-local symbol references.
//
// Symbol-defining op erasure leaves an unlinked LOOM_SYMBOL_NONE entry behind
// so transient refs can still produce useful verifier diagnostics. This
// compacts entries that are both unlinked and no longer referenced by live op
// attributes or encoding attributes. Referenced unlinked entries are preserved;
// callers should not expect invalid modules with dangling symbol refs to
// serialize.
//
// |scratch_arena| is used only for temporary bookkeeping. Rewritten nested
// DICT payloads are copied into |module|'s arena because op attributes and
// encoding records keep owning those payloads after the call returns.
iree_status_t loom_module_compact_symbols(loom_module_t* module,
                                          iree_arena_allocator_t* scratch_arena,
                                          iree_host_size_t* out_removed_count);

// Removes symbol-table tombstones while preserving external symbol ref
// ordinals.
//
// Module-local symbol refs stored in op and encoding attributes are rewritten
// during compaction. Symbol refs held outside the module cannot be discovered
// or rewritten by the module, so callers that carry such refs across compaction
// must pass them here. Empty slots before the greatest preserved symbol id are
// retained as anonymous tombstones so every preserved ref continues to identify
// the same symbol table entry.
iree_status_t loom_module_compact_symbols_preserving_symbol_refs(
    loom_module_t* module, const loom_symbol_ref_t* preserved_symbol_refs,
    iree_host_size_t preserved_symbol_ref_count,
    iree_arena_allocator_t* scratch_arena, iree_host_size_t* out_removed_count);

// Allocates a block in the module's arena with initial op capacity.
iree_status_t loom_module_allocate_block(loom_module_t* module,
                                         loom_block_t** out_block);

// Allocates a region with |block_count| blocks in the module's arena.
// The entry block is embedded in the region object and additional blocks
// are arena-allocated individually. |block_count| may be 0; in that case the
// embedded entry block is initialized and becomes block 0 on the first append.
iree_status_t loom_module_allocate_region(loom_module_t* module,
                                          uint16_t block_count,
                                          loom_region_t** out_region);

// Ensures that |region|'s block pointer table can hold at least
// |minimum_capacity| blocks without allocating any block objects. Existing
// block pointers and ordinals are preserved.
iree_status_t loom_region_reserve_block_capacity(
    loom_module_t* module, loom_region_t* region,
    iree_host_size_t minimum_capacity);

// Appends a new block to |region| and returns it in |*out_block|. Existing
// block objects are never relocated; only the region's block pointer table may
// grow.
iree_status_t loom_region_append_block(loom_module_t* module,
                                       loom_region_t* region,
                                       loom_block_t** out_block);

// Inserts a new block at |block_index| in |region| and returns it in
// |*out_block|. Existing block objects are never relocated; only the region's
// block pointer table is shifted. Passing region->block_count appends.
// Inserting before an existing entry block is rejected because block 0 is the
// region entry contract.
iree_status_t loom_region_insert_block(loom_module_t* module,
                                       loom_region_t* region,
                                       uint16_t block_index,
                                       loom_block_t** out_block);

// Reserves incoming identity counts for a branch payload, including forward
// edges whose destination signature has not yet been read.
iree_status_t loom_block_reserve_arg_identities(loom_module_t* module,
                                                loom_block_t* block,
                                                uint16_t payload_count);

// Adds a block argument. The value_id must already be defined in the
// module's value table (via loom_module_define_value). Sets
// LOOM_VALUE_FLAG_BLOCK_ARG on the value and records the block
// relationship.
iree_status_t loom_block_add_arg(loom_module_t* module, loom_block_t* block,
                                 loom_value_id_t value_id);

// Inserts a block argument at |arg_index|. The value_id must already be
// defined in the module's value table (via loom_module_define_value). Following
// block arguments keep their value IDs and receive updated definition indices.
// Passing block->arg_count appends.
iree_status_t loom_block_insert_arg(loom_module_t* module, loom_block_t* block,
                                    uint16_t arg_index,
                                    loom_value_id_t value_id);

// Removes an unused block argument and compacts following argument slots.
//
// |arg_index| must identify a live argument of |block|. The removed value must
// have no operand, attribute, or incoming type uses; callers must replace or
// drop all references before changing the block signature. The removed value
// remains in the module value table but no longer carries block-argument
// identity or active type dependencies. Following block arguments keep their
// value IDs and receive updated definition indices.
iree_status_t loom_block_remove_arg(loom_module_t* module, loom_block_t* block,
                                    uint16_t arg_index);

// Removes a closed set of unused block arguments and compacts the remaining
// arguments once. |remove_args| has |remove_arg_count| entries matching the
// current block signature. Removed values may have type uses from other
// removed arguments and must have no operand, attribute, or retained-argument
// type uses. Returns the number of removed arguments.
uint16_t loom_block_remove_args(loom_module_t* module, loom_block_t* block,
                                const bool* remove_args,
                                uint16_t remove_arg_count);

// Appends an op to the end of a block. Returns RESOURCE_EXHAUSTED if the block
// has reached its sparse ordinal capacity.
iree_status_t loom_block_append_op(loom_module_t* module, loom_block_t* block,
                                   loom_op_t* op);

// Inserts an op before |before_op| in |block|. |before_op| must be a live op
// in the block. Passing NULL appends. Returns RESOURCE_EXHAUSTED if the block
// has reached its sparse ordinal capacity.
iree_status_t loom_block_insert_before_op(loom_module_t* module,
                                          loom_block_t* block,
                                          loom_op_t* before_op, loom_op_t* op);

// Inserts an op at |index| in the block. This is a cold indexed helper for
// diagnostics and tests; hot mutation paths should carry an op pointer and use
// loom_block_insert_before_op.
// If index == block->op_count, equivalent to append. Returns RESOURCE_EXHAUSTED
// if the block has reached its sparse ordinal capacity.
iree_status_t loom_block_insert_op(loom_module_t* module, loom_block_t* block,
                                   iree_host_size_t index, loom_op_t* op);

// Moves |op| immediately before |before_op| and returns whether order changed.
// Both operations must be live and linked in the same block. The caller proves
// SSA and effect ordering. Only links and sparse ordinals change. A forward
// sweep moving at most one earlier op to each cursor is linear in block size,
// including at most one redistribution of exhausted ordinals.
bool loom_block_move_before(loom_op_t* op, loom_op_t* before_op);

// Records |op|'s direct semantic summaries on its containing and ancestor
// regions. The op must be fully constructed: operands, results, attributes,
// and instance flags must already carry their final initial values.
// Effect summaries retain exact transitive counts; hint summaries propagate
// only region presence transitions. Repeated recording is idempotent.
void loom_module_record_op_summaries(loom_module_t* module, loom_op_t* op);

// Propagates an already-counted detached region's summaries when it joins
// |parent_op|. The region's children must now name |parent_op|, and their
// summaries must not yet contribute to its ancestors. Uses retained aggregate
// counts without visiting the region's operations.
void loom_module_record_region_summaries(loom_op_t* parent_op,
                                         const loom_region_t* region);

// Removes |op|'s previously recorded direct summaries and all nested op
// summaries from their region inventories.
void loom_module_drop_op_summaries(loom_module_t* module, loom_op_t* op);

// Updates maintained summaries after an already-counted op changes the direct
// effective traits reported by its attributes or instance flags. Child region
// summaries are unchanged by this helper.
void loom_module_update_op_direct_summaries(loom_module_t* module,
                                            loom_op_t* op,
                                            loom_trait_flags_t old_traits,
                                            loom_trait_flags_t new_traits);

// Refines a published operation's direct reads with an operand-independent
// upper bound. Every enclosing region retains its aggregate read spaces.
void loom_module_refine_op_read_spaces(loom_op_t* op,
                                       loom_memory_space_mask_t spaces);

// Unlinks a live op from its parent block while preserving the op object for
// arena lifetime and diagnostics. The op's parent_block remains set so dead-op
// diagnostics can still report where it came from.
void loom_block_unlink_op(loom_module_t* module, loom_op_t* op);

// Finds the index of |op| in |block|'s op list by pointer comparison.
// Returns IREE_HOST_SIZE_MAX if not found. O(n) cold helper.
iree_host_size_t loom_block_find_op(const loom_block_t* block,
                                    const loom_op_t* op);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_IR_MODULE_H_
