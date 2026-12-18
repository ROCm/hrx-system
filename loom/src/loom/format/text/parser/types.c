// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/format/text/parser/types.h"

#include <string.h>

#include "loom/error/error_catalog.h"
#include "loom/format/text/parser/aliases.h"
#include "loom/format/text/parser/attrs.h"
#include "loom/format/text/parser/context.h"
#include "loom/format/text/parser/diagnostics.h"
#include "loom/format/text/parser/regions.h"
#include "loom/format/text/parser/scope.h"
#include "loom/ir/context.h"
#include "loom/ops/reference_type.h"
#include "loom/ops/type_registry.h"

//===----------------------------------------------------------------------===//
// Encoding parameter parsing
//===----------------------------------------------------------------------===//

static void loom_parser_encoding_params_initialize(
    loom_parser_encoding_params_t* params) {
  memset(params, 0, sizeof(*params));
  params->attrs = params->inline_attrs;
  params->capacity = LOOM_PARSER_ENCODING_PARAMS_INLINE_ATTRS;
}

static void loom_parser_encoding_params_reset(
    loom_parser_encoding_params_t* params) {
  params->count = 0;
}

static iree_status_t loom_parser_acquire_encoding_params(
    loom_parser_t* parser, loom_parser_encoding_params_t** out_params) {
  loom_parser_encoding_params_t* params = parser->encoding_params_free_list;
  if (params) {
    parser->encoding_params_free_list = params->next_free;
    params->next_free = NULL;
    loom_parser_encoding_params_reset(params);
    *out_params = params;
    return iree_ok_status();
  }

  IREE_RETURN_IF_ERROR(iree_arena_allocate(&parser->parser_arena,
                                           sizeof(*params), (void**)&params));
  loom_parser_encoding_params_initialize(params);
  *out_params = params;
  return iree_ok_status();
}

static void loom_parser_release_encoding_params(
    loom_parser_t* parser, loom_parser_encoding_params_t* params) {
  if (!params) {
    return;
  }
  params->next_free = parser->encoding_params_free_list;
  parser->encoding_params_free_list = params;
}

static iree_status_t loom_parse_encoding_params_emit_static_ssa_value(
    loom_parser_t* parser, loom_token_t name_token, loom_token_t value_token) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(name_token.text),
  };
  return loom_parser_emit(parser, LOOM_ERR_PARSE_028, params,
                          IREE_ARRAYSIZE(params), value_token);
}

static iree_status_t loom_parse_encoding_params_emit_duplicate_name(
    loom_parser_t* parser, loom_token_t name_token) {
  loom_diagnostic_param_t params[] = {
      loom_param_string(name_token.text),
  };
  return loom_parser_emit(parser, LOOM_ERR_PARSE_029, params,
                          IREE_ARRAYSIZE(params), name_token);
}

// Parses encoding parameters from the token stream. Called after LANGLE
// has been consumed. Consumes tokens through the closing RANGLE
// (inclusive). Grammar: key=value [, key=value]* >.
static iree_status_t loom_parse_encoding_params(
    loom_parser_t* parser,
    const loom_encoding_family_descriptor_t* family_descriptor,
    loom_parser_encoding_params_t* params) {
  while (!loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_RANGLE) &&
         !loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_EOF)) {
    if (params->count > 0) {
      LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_COMMA, NULL);
    }

    if (params->count == UINT8_MAX) {
      loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
      return loom_parser_emit_token_text_error(parser, LOOM_ERR_PARSE_004,
                                               peek);
    }
    if (params->count >= params->capacity) {
      IREE_RETURN_IF_ERROR(iree_arena_grow_array(
          &parser->parser_arena, params->count,
          /*minimum_capacity=*/LOOM_PARSER_ENCODING_PARAMS_INLINE_ATTRS,
          sizeof(loom_named_attr_t), &params->capacity,
          (void**)&params->attrs));
    }

    // Parameter name.
    loom_token_t name_token = loom_token_none();
    LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_BARE_IDENT, &name_token);

    // Separator.
    LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_EQUALS, NULL);

    loom_string_id_t param_name_id = 0;
    IREE_RETURN_IF_ERROR(loom_module_intern_string(
        parser->module, name_token.text, &param_name_id));
    for (uint8_t i = 0; i < params->count; ++i) {
      if (params->attrs[i].name_id == param_name_id) {
        return loom_parse_encoding_params_emit_duplicate_name(parser,
                                                              name_token);
      }
    }
    params->attrs[params->count].name_id = param_name_id;
    params->attrs[params->count].reserved = 0;

    uint32_t errors_before = parser->error_count;
    if (loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_SSA_VALUE)) {
      loom_token_t value_token = loom_tokenizer_peek(&parser->tokenizer);
      IREE_RETURN_IF_ERROR(loom_parse_encoding_params_emit_static_ssa_value(
          parser, name_token, value_token));
    } else {
      const loom_attr_descriptor_t* parameter_descriptor = NULL;
      if (family_descriptor) {
        uint8_t parameter_index = 0;
        parameter_descriptor = loom_attr_descriptor_find_by_name(
            family_descriptor->parameter_descriptors,
            family_descriptor->parameter_count, name_token.text,
            &parameter_index);
      }
      if (parameter_descriptor) {
        IREE_RETURN_IF_ERROR(loom_parse_attr_value(
            parser, parameter_descriptor, &params->attrs[params->count].value));
      } else {
        IREE_RETURN_IF_ERROR(loom_parse_generic_attr_value(
            parser, /*nesting_depth=*/0, &params->attrs[params->count].value));
      }
    }
    if (parser->error_count > errors_before) {
      return iree_ok_status();
    }
    ++params->count;
  }

  // Consume closing '>'.
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RANGLE, NULL);
  return iree_ok_status();
}

iree_status_t loom_parse_static_encoding(loom_parser_t* parser,
                                         loom_string_id_t alias_id,
                                         uint16_t* out_encoding_id) {
  loom_token_t token = loom_token_none();
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_HASH_ATTR, &token);

  uint16_t aliased_id =
      loom_alias_table_lookup(&parser->aliases, parser->module, token.text);
  if (aliased_id != 0) {
    *out_encoding_id = aliased_id;
    return iree_ok_status();
  }

  const loom_encoding_name_resolution_t name_resolution =
      loom_context_resolve_encoding_name(parser->context, token.text);
  if (parser->context->encodings.vtables.count > 0 &&
      name_resolution.family_id == LOOM_ENCODING_FAMILY_ID_INVALID) {
    loom_diagnostic_param_t params[] = {
        loom_param_string(token.text),
    };
    return loom_parser_emit(parser, LOOM_ERR_PARSE_008, params,
                            IREE_ARRAYSIZE(params), token);
  }
  const loom_encoding_vtable_t* family_vtable =
      loom_context_resolve_encoding_vtable(parser->context,
                                           name_resolution.family_id);
  const loom_encoding_family_descriptor_t* family_descriptor =
      family_vtable ? family_vtable->descriptor : NULL;

  loom_encoding_t encoding = {
      .name_id = LOOM_STRING_ID_INVALID,
      .alias_id = alias_id,
  };
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(parser->module, token.text, &encoding.name_id));

  loom_parser_encoding_params_t* params_scratch = NULL;
  if (loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_LANGLE)) {
    IREE_RETURN_IF_ERROR(
        loom_parser_acquire_encoding_params(parser, &params_scratch));

    uint32_t errors_before = parser->error_count;
    iree_status_t status =
        loom_parse_encoding_params(parser, family_descriptor, params_scratch);
    if (iree_status_is_ok(status) && parser->error_count > errors_before) {
      loom_parser_release_encoding_params(parser, params_scratch);
      return iree_ok_status();
    }
    if (!iree_status_is_ok(status)) {
      loom_parser_release_encoding_params(parser, params_scratch);
      return status;
    }
    encoding.attribute_count = params_scratch->count;
    encoding.attributes = params_scratch->attrs;
  }

  iree_status_t status =
      loom_module_add_encoding(parser->module, &encoding, out_encoding_id);
  loom_parser_release_encoding_params(parser, params_scratch);
  return status;
}

//===----------------------------------------------------------------------===//
// Composite type list parsing
//===----------------------------------------------------------------------===//

// Allocates a fresh parser-owned FAM type list with at least
// |minimum_capacity| elements.
static iree_status_t loom_parser_allocate_type_list(
    loom_parser_t* parser, iree_host_size_t minimum_capacity,
    loom_parser_type_list_t** out_list) {
  iree_host_size_t capacity = LOOM_PARSER_TYPE_LIST_MIN_CAPACITY;
  if (capacity < minimum_capacity) {
    capacity = minimum_capacity;
  }

  iree_host_size_t alloc_size = 0;
  IREE_RETURN_IF_ERROR(
      IREE_STRUCT_LAYOUT(sizeof(loom_parser_type_list_t), &alloc_size,
                         IREE_STRUCT_FIELD_FAM(capacity, loom_type_t)));

  loom_parser_type_list_t* list = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&parser->parser_arena, alloc_size, (void**)&list));
  list->next_free = NULL;
  list->count = 0;
  list->capacity = capacity;
  *out_list = list;
  return iree_ok_status();
}

// Leases one parser-owned type-list frame for an active composite type parse.
// Reused frames keep their previous FAM capacity and only reset count.
static iree_status_t loom_parser_acquire_type_list(
    loom_parser_t* parser, loom_parser_type_list_t** out_list) {
  loom_parser_type_list_t* list = parser->type_list_free_list;
  if (list) {
    parser->type_list_free_list = list->next_free;
    list->next_free = NULL;
    list->count = 0;
    *out_list = list;
    return iree_ok_status();
  }
  return loom_parser_allocate_type_list(
      parser, LOOM_PARSER_TYPE_LIST_MIN_CAPACITY, out_list);
}

// Returns a type-list frame to parser->type_list_free_list while preserving
// its retained FAM capacity for later sibling parses.
static void loom_parser_release_type_list(loom_parser_t* parser,
                                          loom_parser_type_list_t* list) {
  if (!list) {
    return;
  }
  list->next_free = parser->type_list_free_list;
  parser->type_list_free_list = list;
}

// Appends one type to a leased type-list frame, growing to a larger retained
// FAM allocation if this parse exceeds the current high-water capacity.
static iree_status_t loom_parser_type_list_append(
    loom_parser_t* parser, loom_parser_type_list_t** inout_list,
    loom_type_t type) {
  loom_parser_type_list_t* list = *inout_list;
  if (list->count >= list->capacity) {
    iree_host_size_t new_capacity = list->capacity * 2;
    if (new_capacity < list->count + 1) {
      new_capacity = list->count + 1;
    }

    loom_parser_type_list_t* new_list = NULL;
    IREE_RETURN_IF_ERROR(
        loom_parser_allocate_type_list(parser, new_capacity, &new_list));
    new_list->count = list->count;
    memcpy(new_list->types, list->types, list->count * sizeof(loom_type_t));
    loom_parser_release_type_list(parser, list);
    *inout_list = new_list;
    list = new_list;
  }

  list->types[list->count++] = type;
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Type reference resolution
//===----------------------------------------------------------------------===//

// Resolves an SSA value reference in a type context. |name_token| is
// an SSA_VALUE token whose text is the bare name (e.g., "M" for %M)
// and whose line/column point to the '%' sigil for diagnostics.
//
// If the name is already in scope, returns its value_id.
//
// In definition context (ARG mode), creates a new NONE-typed placeholder value
// and defines it in scope. The surrounding Scope(...) format element controls
// that mode for signatures/globals, so BODY-mode tied result annotations still
// reject unknown names even inside a signature scope. Whether an inferred use
// resolves that placeholder immediately or waits for a later explicit
// `%name: type` binder is a property of the active declaration scope.
//
// In body context (BODY mode), emits PARSE/001 for undefined names.
iree_status_t loom_resolve_type_reference(loom_parser_t* parser,
                                          loom_token_t name_token,
                                          loom_type_parse_mode_t mode,
                                          loom_value_id_t* out_value_id) {
  loom_string_id_t name_id =
      loom_module_lookup_string(parser->module, name_token.text);
  loom_value_id_t value_id = loom_parser_lookup_value(parser, name_id);
  if (value_id != LOOM_VALUE_ID_INVALID) {
    *out_value_id = value_id;
    return iree_ok_status();
  }

  if (mode == LOOM_TYPE_PARSE_ARG) {
    // Forward reference in definition context — create placeholder.
    IREE_RETURN_IF_ERROR(
        loom_module_define_value(parser->module, loom_type_none(), &value_id));
    IREE_RETURN_IF_ERROR(
        loom_parser_define_value_name(parser, name_token, value_id));
    IREE_RETURN_IF_ERROR(
        loom_parser_add_unresolved_placeholder(parser, value_id, name_token));
    *out_value_id = value_id;
    return iree_ok_status();
  }

  // Body mode: undefined name is an error.
  return loom_parser_resolve_value(parser, name_token, out_value_id);
}

// Resolves a type-binding SSA reference and bails out of the enclosing parse
// function if BODY-mode resolution emits a parser diagnostic.
#define LOOM_PARSE_RESOLVE_TYPE_REFERENCE(parser, name_token, mode,            \
                                          out_value_id)                        \
  do {                                                                         \
    uint32_t _resolve_errors = (parser)->error_count;                          \
    IREE_RETURN_IF_ERROR(loom_resolve_type_reference((parser), (name_token),   \
                                                     (mode), (out_value_id))); \
    if ((parser)->error_count > _resolve_errors) return iree_ok_status();      \
  } while (0)

// Returns the unresolved-placeholder record for a declaration-local binding
// value, or NULL if `value_id` was not created by ARG-mode parsing in the
// active Scope(...).
static loom_parser_unresolved_placeholder_t*
loom_type_binding_lookup_placeholder(loom_parser_t* parser,
                                     loom_value_id_t value_id) {
  if (!loom_parser_in_definition_scope(parser)) {
    return NULL;
  }
  for (iree_host_size_t i = parser->definition_scope.placeholder_start;
       i < parser->unresolved_placeholders.count; ++i) {
    loom_parser_unresolved_placeholder_t* placeholder =
        &parser->unresolved_placeholders.entries[i];
    if (placeholder->value_id == value_id) {
      return placeholder;
    }
  }
  return NULL;
}

// Assigns `binding_type` to one dim/encoding binding value when that value is
// still NONE-typed. Declaration-local placeholders follow the active
// Scope(...) policy: globals resolve by first inferred use, while func-like
// signatures wait for a later explicit binder.
static iree_status_t loom_assign_type_binding_value_type(
    loom_parser_t* parser, loom_value_id_t value_id, loom_type_t binding_type) {
  // Explicit block argument binders own their types. Forward references remain
  // NONE-typed until their binder is parsed; resolved binders are checked by
  // the verifier once the complete block is available.
  if (loom_parser_in_block_arg_scope(parser) &&
      value_id >= parser->block_arg_scope.value_start) {
    return iree_ok_status();
  }
  loom_parser_unresolved_placeholder_t* placeholder =
      loom_type_binding_lookup_placeholder(parser, value_id);
  loom_value_t* value = loom_module_value(parser->module, value_id);

  if (placeholder) {
    if (!placeholder->resolved &&
        !iree_any_bit_set(
            parser->definition_scope.flags,
            LOOM_PARSER_DEFINITION_SCOPE_FLAG_RESOLVE_PLACEHOLDERS_FROM_USE)) {
      return iree_ok_status();
    }
    if (loom_type_kind(value->type) != LOOM_TYPE_NONE &&
        !loom_type_equal(value->type, binding_type)) {
      return loom_parser_emit_duplicate_value_name(parser,
                                                   placeholder->name_token);
    }
    IREE_RETURN_IF_ERROR(
        loom_module_set_value_type(parser->module, value_id, binding_type));
    placeholder->resolved = true;
    return iree_ok_status();
  }

  if (loom_type_kind(value->type) == LOOM_TYPE_NONE) {
    IREE_RETURN_IF_ERROR(
        loom_module_set_value_type(parser->module, value_id, binding_type));
  }
  return iree_ok_status();
}

// Assigns types to binding values referenced by a parsed type. Dim binding
// values get index type, and SSA encoding bindings get encoding type.
static iree_status_t loom_assign_type_binding_types(loom_parser_t* parser,
                                                    loom_type_t type) {
  // Dim bindings.
  uint8_t rank = loom_type_rank(type);
  for (uint8_t i = 0; i < rank; ++i) {
    if (loom_type_dim_is_dynamic_at(type, i)) {
      loom_value_id_t value_id = loom_type_dim_value_id_at(type, i);
      IREE_RETURN_IF_ERROR(loom_assign_type_binding_value_type(
          parser, value_id, loom_type_scalar(LOOM_SCALAR_TYPE_INDEX)));
    }
  }

  // Encoding binding (SSA encoding).
  if (loom_type_has_ssa_encoding(type)) {
    loom_value_id_t enc_id = loom_type_encoding_value_id(type);
    IREE_RETURN_IF_ERROR(loom_assign_type_binding_value_type(
        parser, enc_id, loom_type_encoding()));
  }
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Dimension parsing
//===----------------------------------------------------------------------===//

// Parses a single dimension: INTEGER (static) or [ SSA_VALUE ] (dynamic).
// Returns the packed dim value. The caller has already peeked the token
// and confirmed it is INTEGER or LBRACKET.
static iree_status_t loom_parse_dim(loom_parser_t* parser,
                                    loom_type_parse_mode_t mode,
                                    uint64_t* out_dim) {
  loom_token_t token = loom_tokenizer_peek(&parser->tokenizer);
  if (token.kind == LOOM_TOKEN_INTEGER) {
    loom_tokenizer_next(&parser->tokenizer);
    int64_t size = 0;
    if (!iree_string_view_atoi_int64(token.text, &size) || size < 0) {
      loom_diagnostic_param_t params[] = {
          loom_param_string(token.text),
      };
      return loom_parser_emit(parser, LOOM_ERR_PARSE_015, params,
                              IREE_ARRAYSIZE(params), token);
    }
    *out_dim = loom_dim_pack_static(size);
    return iree_ok_status();
  }
  // [SSA_VALUE]
  loom_tokenizer_next(&parser->tokenizer);  // consume [
  loom_token_t name_token;
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_SSA_VALUE, &name_token);
  loom_value_id_t value_id = LOOM_VALUE_ID_INVALID;
  LOOM_PARSE_RESOLVE_TYPE_REFERENCE(parser, name_token, mode, &value_id);
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RBRACKET, NULL);
  *out_dim = loom_dim_pack_dynamic(value_id);
  return iree_ok_status();
}

//===----------------------------------------------------------------------===//
// Type encoding parsing
//===----------------------------------------------------------------------===//

// Parses a type encoding after the comma in a shaped type interior.
// Called after COMMA has been consumed, with in_dim_list already false.
// Handles SSA encodings (`%enc`), static encoding aliases (`#enc`), and
// canonical family spellings (`#test.schema` or
// `#encoding.operand<element_format=i8, payload_elements=32,
// payload_packing=dense_lanes>`).
static iree_status_t loom_parse_type_encoding(
    loom_parser_t* parser, loom_type_parse_mode_t mode,
    uint16_t* out_encoding_id, loom_encoding_flags_t* out_encoding_flags) {
  loom_token_t token = loom_tokenizer_peek(&parser->tokenizer);
  if (token.kind == LOOM_TOKEN_SSA_VALUE) {
    // SSA encoding: %enc.
    loom_tokenizer_next(&parser->tokenizer);
    loom_value_id_t enc_value_id = LOOM_VALUE_ID_INVALID;
    LOOM_PARSE_RESOLVE_TYPE_REFERENCE(parser, token, mode, &enc_value_id);
    *out_encoding_id = (uint16_t)enc_value_id;
    *out_encoding_flags = LOOM_ENCODING_FLAG_SSA;
    return iree_ok_status();
  }

  if (token.kind == LOOM_TOKEN_HASH_ATTR) {
    IREE_RETURN_IF_ERROR(loom_parse_static_encoding(
        parser, LOOM_STRING_ID_INVALID, out_encoding_id));
    *out_encoding_flags = 0;
    return iree_ok_status();
  }

  loom_diagnostic_param_t params[] = {
      loom_param_string(token.text),
  };
  return loom_parser_emit(parser, LOOM_ERR_PARSE_008, params,
                          IREE_ARRAYSIZE(params), token);
}

//===----------------------------------------------------------------------===//
// Shaped type construction
//===----------------------------------------------------------------------===//

// Constructs, interns, and assigns binding types for a shaped type from
// its parsed components. Handles inline dims (rank 0-2) and overflow
// allocation (rank > 2).
static iree_status_t loom_intern_shaped_type(
    loom_parser_t* parser, loom_type_kind_t kind,
    loom_scalar_type_t element_type, const uint64_t* dims, uint8_t rank,
    uint16_t encoding_id, loom_encoding_flags_t encoding_flags,
    uint8_t alignment, loom_type_t* out_type) {
  loom_type_t type = {0};
  if (rank == 0) {
    type = loom_type_shaped_0d(kind, element_type, encoding_id);
  } else if (rank == 1) {
    type = loom_type_shaped_1d(kind, element_type, dims[0], encoding_id);
  } else if (rank == 2) {
    type =
        loom_type_shaped_2d(kind, element_type, dims[0], dims[1], encoding_id);
  } else {
    loom_overflow_dim_t* overflow = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(&parser->module->arena, rank,
                                                   sizeof(loom_overflow_dim_t),
                                                   (void**)&overflow));
    memcpy(overflow, dims, rank * sizeof(uint64_t));

    uint8_t flags = 0;
    bool all_static = true;
    for (uint8_t i = 0; i < rank; ++i) {
      if (loom_dim_is_dynamic(dims[i])) {
        all_static = false;
        break;
      }
    }
    if (all_static) {
      flags |= LOOM_TYPE_FLAG_ALL_STATIC;
    }

    type.header = loom_type_make_header(kind, element_type, rank, flags);
    type.encoding_id = encoding_id;
    type.encoding_flags = encoding_flags;
    type.dims[0] = (uint64_t)(uintptr_t)overflow;
    // Precompute hash for fast inequality rejection.
    uint64_t hash = 0;
    for (uint8_t i = 0; i < rank; ++i) {
      hash = hash * 31 + dims[i];
    }
    type.dims[1] = hash;
  }

  if (rank <= 2) {
    type.encoding_flags = encoding_flags;
  }

  if (kind == LOOM_TYPE_VIEW) {
    type = loom_type_view_with_alignment(type, alignment);
  }
  IREE_RETURN_IF_ERROR(loom_module_intern_type(parser->module, type, out_type));
  return loom_assign_type_binding_types(parser, *out_type);
}

// Constructs and interns a dimension-only type. Groups share the compact
// dimension representation with shaped values without acquiring an element
// type or encoding attachment.
static iree_status_t loom_intern_dimension_type(loom_parser_t* parser,
                                                loom_type_kind_t kind,
                                                const uint64_t* dims,
                                                uint8_t rank,
                                                loom_type_t* out_type) {
  IREE_ASSERT(rank > 0 && rank <= LOOM_TYPE_MAX_RANK);
  uint8_t flags = rank <= 2 ? LOOM_TYPE_FLAG_INLINE_DIMS : 0;
  bool all_static = true;
  for (uint8_t i = 0; i < rank; ++i) {
    if (loom_dim_is_dynamic(dims[i])) {
      all_static = false;
      break;
    }
  }
  if (all_static) {
    flags |= LOOM_TYPE_FLAG_ALL_STATIC;
  }

  loom_type_t type = {0};
  type.header = loom_type_make_raw_header(kind, 0, rank, flags);
  if (rank <= 2) {
    memcpy(type.dims, dims, rank * sizeof(*dims));
  } else {
    loom_overflow_dim_t* overflow = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate_array(
        &parser->module->arena, rank, sizeof(*overflow), (void**)&overflow));
    memcpy(overflow, dims, rank * sizeof(*dims));
    type.dims[0] = (uint64_t)(uintptr_t)overflow;
    uint64_t hash = 0;
    for (uint8_t i = 0; i < rank; ++i) {
      hash = hash * 31 + dims[i];
    }
    type.dims[1] = hash;
  }
  IREE_RETURN_IF_ERROR(loom_module_intern_type(parser->module, type, out_type));
  return loom_assign_type_binding_types(parser, *out_type);
}

//===----------------------------------------------------------------------===//
// Shaped type parsing
//===----------------------------------------------------------------------===//

// Parses the dimension prefix of a shaped type while keeping the tokenizer in
// dimension mode. The token after a DIM_X separator must be scanned in that
// mode to distinguish a zero extent from the start of a hexadecimal literal.
// The element-type token may be cached by the final lookahead, but dimension
// mode is always cleared before returning so parser recovery cannot inherit it.
static iree_status_t loom_parse_shaped_dims(loom_parser_t* parser,
                                            loom_type_parse_mode_t mode,
                                            uint64_t* dims, uint8_t* out_rank) {
  iree_status_t status = iree_ok_status();
  uint8_t rank = 0;
  const uint32_t errors_before = parser->error_count;

  parser->tokenizer.in_dim_list = true;
  loom_token_t token = loom_tokenizer_peek(&parser->tokenizer);
  if (token.kind == LOOM_TOKEN_INTEGER || token.kind == LOOM_TOKEN_LBRACKET) {
    status = loom_parse_dim(parser, mode, &dims[rank]);
    if (iree_status_is_ok(status) && parser->error_count == errors_before) {
      ++rank;
    }

    while (iree_status_is_ok(status) && parser->error_count == errors_before &&
           loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_DIM_X)) {
      loom_tokenizer_next(&parser->tokenizer);  // consume 'x'

      token = loom_tokenizer_peek(&parser->tokenizer);
      if (token.kind != LOOM_TOKEN_INTEGER &&
          token.kind != LOOM_TOKEN_LBRACKET) {
        break;  // element type follows
      }
      if (rank >= LOOM_TYPE_MAX_RANK) {
        status = loom_parser_emit_token_text_error(parser, LOOM_ERR_PARSE_004,
                                                   token);
        break;
      }
      status = loom_parse_dim(parser, mode, &dims[rank]);
      if (iree_status_is_ok(status) && parser->error_count == errors_before) {
        ++rank;
      }
    }
  }
  parser->tokenizer.in_dim_list = false;
  *out_rank = rank;
  return status;
}

// Parses a shaped type (tile, tensor, vector, or view) from the token stream.
// Called after LANGLE has been consumed. Consumes tokens through RANGLE.
//
// Grammar: dim (x dim)* x element_type [, encoding] [, align(integer)] >
// The alignment clause is permitted only on views.
static iree_status_t loom_parse_shaped_type(
    loom_parser_t* parser, const loom_type_descriptor_t* descriptor,
    loom_type_parse_mode_t mode, loom_type_t* out_type) {
  const loom_type_kind_t kind = descriptor->ir_kind;
  uint64_t dims[LOOM_TYPE_MAX_RANK];
  uint8_t rank = 0;
  const uint32_t errors_before = parser->error_count;
  IREE_RETURN_IF_ERROR(loom_parse_shaped_dims(parser, mode, dims, &rank));
  if (parser->error_count > errors_before) {
    return iree_ok_status();
  }

  if (kind == LOOM_TYPE_VECTOR && rank == 0) {
    loom_token_t token = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(
        parser, token, IREE_SV("vector types must have rank >= 1"));
  }

  // Parse element type.
  loom_token_t element_token = loom_tokenizer_peek(&parser->tokenizer);
  loom_scalar_type_t element_type = LOOM_SCALAR_TYPE_NONE;
  loom_type_t reference_element = loom_type_none();
  if (loom_scalar_type_parse(element_token.text, &element_type)) {
    loom_tokenizer_next(&parser->tokenizer);
  } else if (kind == LOOM_TYPE_VIEW) {
    IREE_RETURN_IF_ERROR(loom_parse_type(parser, mode, &reference_element));
    if (parser->error_count > errors_before) {
      return iree_ok_status();
    }
    if (!loom_type_is_reference(reference_element)) {
      return loom_parser_emit_unexpected_token(
          parser, element_token, IREE_SV("a scalar or ref/ptr view element"));
    }
  } else {
    loom_diagnostic_param_t params[] = {
        loom_param_string(element_token.text),
    };
    return loom_parser_emit(parser, LOOM_ERR_PARSE_007, params,
                            IREE_ARRAYSIZE(params), element_token);
  }

  // Parse optional encoding.
  uint16_t encoding_id = 0;
  loom_encoding_flags_t encoding_flags = 0;
  if (descriptor->param_count == 2 &&
      loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_COMMA)) {
    loom_token_t comma_token = loom_tokenizer_peek(&parser->tokenizer);
    loom_diagnostic_param_t params[] = {
        loom_param_string(IREE_SV(
            "vector types must not carry encoding or layout attachments")),
    };
    return loom_parser_emit(parser, LOOM_ERR_PARSE_004, params,
                            IREE_ARRAYSIZE(params), comma_token);
  }
  uint8_t alignment = 0;
  if (loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_COMMA)) {
    bool has_alignment =
        loom_tokenizer_at_keyword(&parser->tokenizer, IREE_SV("align"));
    if (!has_alignment) {
      IREE_RETURN_IF_ERROR(loom_parse_type_encoding(parser, mode, &encoding_id,
                                                    &encoding_flags));
      has_alignment =
          loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_COMMA);
    }
    if (has_alignment) {
      loom_token_t token = loom_tokenizer_peek(&parser->tokenizer);
      if (kind != LOOM_TYPE_VIEW) {
        return loom_parser_emit_unexpected_token(
            parser, token,
            IREE_SV("alignment is only permitted on view types"));
      }
      if (loom_type_is_reference(reference_element)) {
        return loom_parser_emit_unexpected_token(
            parser, token,
            IREE_SV("reference views have target-selected cell alignment"));
      }
      if (!loom_tokenizer_try_consume_keyword(&parser->tokenizer,
                                              IREE_SV("align"))) {
        return loom_parser_emit_unexpected_token(parser, token,
                                                 IREE_SV("align"));
      }
      LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_LPAREN, NULL);
      LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_INTEGER, &token);
      int64_t parsed_alignment = 0;
      if (!iree_string_view_atoi_int64(token.text, &parsed_alignment) ||
          !loom_type_view_alignment_is_valid(element_type, parsed_alignment)) {
        return loom_parser_emit_unexpected_token(
            parser, token,
            IREE_SV("a positive power-of-two alignment no greater than natural "
                    "element alignment"));
      }
      alignment = (uint8_t)parsed_alignment;
      LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RPAREN, NULL);
    }
  }

  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RANGLE, NULL);

  if (loom_type_is_reference(reference_element)) {
    const loom_type_t type = loom_type_reference_view(
        &reference_element, rank, dims, encoding_id, encoding_flags);
    IREE_RETURN_IF_ERROR(
        loom_module_intern_type(parser->module, type, out_type));
    return loom_assign_type_binding_types(parser, *out_type);
  }
  return loom_intern_shaped_type(parser, kind, element_type, dims, rank,
                                 encoding_id, encoding_flags, alignment,
                                 out_type);
}

// Parses a shaped communication group with one or more dimensions and no
// element type or encoding attachment.
static iree_status_t loom_parse_group_type(loom_parser_t* parser,
                                           loom_type_parse_mode_t mode,
                                           loom_type_t* out_type) {
  uint64_t dims[LOOM_TYPE_MAX_RANK];
  uint8_t rank = 0;
  const uint32_t errors_before = parser->error_count;
  IREE_RETURN_IF_ERROR(loom_parse_shaped_dims(parser, mode, dims, &rank));
  if (parser->error_count > errors_before) {
    return iree_ok_status();
  }
  if (rank == 0) {
    return loom_parser_emit_unexpected_token(
        parser, loom_tokenizer_peek(&parser->tokenizer),
        IREE_SV("group dimension"));
  }
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RANGLE, NULL);
  return loom_intern_dimension_type(parser, LOOM_TYPE_GROUP, dims, rank,
                                    out_type);
}

//===----------------------------------------------------------------------===//
// Dialect type parsing
//===----------------------------------------------------------------------===//

// Parses the comma-separated parameter list in a parameterized dialect type.
// Called after '<' has been consumed and consumes through the closing '>'.
static iree_status_t loom_parse_dialect_type_params(
    loom_parser_t* parser, loom_type_parse_mode_t mode,
    loom_parser_type_list_t** inout_param_types) {
  uint32_t errors_before = parser->error_count;
  while (!loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_RANGLE) &&
         !loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_EOF)) {
    if ((*inout_param_types)->count > 0) {
      if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_COMMA)) {
        break;
      }
    }
    if ((*inout_param_types)->count == UINT16_MAX) {
      loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
      return loom_parser_emit_token_text_error(parser, LOOM_ERR_PARSE_004,
                                               peek);
    }

    loom_type_t param_type = {0};
    IREE_RETURN_IF_ERROR(loom_parse_type(parser, mode, &param_type));
    if (parser->error_count > errors_before) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_parser_type_list_append(parser, inout_param_types, param_type));
  }
  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_RANGLE)) {
    loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("'>'"));
  }
  return iree_ok_status();
}

// Parses a dialect type (e.g., hal.buffer, test.ref<i32>) from the
// token stream. Called after the OP_NAME token has been consumed.
static iree_status_t loom_parse_dialect_type(loom_parser_t* parser,
                                             loom_token_t name_token,
                                             loom_type_parse_mode_t mode,
                                             loom_type_t* out_type) {
  loom_string_id_t name_id = 0;
  IREE_RETURN_IF_ERROR(
      loom_module_intern_string(parser->module, name_token.text, &name_id));

  if (!loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_LANGLE)) {
    *out_type = loom_type_dialect_opaque(name_id);
    return iree_ok_status();
  }

  // Parameterized: name<type, type, ...>.
  loom_tokenizer_next(&parser->tokenizer);  // consume '<'
  uint32_t errors_before = parser->error_count;
  loom_parser_type_list_t* param_types = NULL;
  IREE_RETURN_IF_ERROR(loom_parser_acquire_type_list(parser, &param_types));
  iree_status_t status =
      loom_parse_dialect_type_params(parser, mode, &param_types);
  if (parser->error_count > errors_before || !iree_status_is_ok(status)) {
    loom_parser_release_type_list(parser, param_types);
    return status;
  }

  if (param_types->count > 0) {
    loom_type_t type = loom_type_dialect(name_id, (uint16_t)param_types->count,
                                         param_types->types);
    status = loom_module_intern_type(parser->module, type, out_type);
  } else {
    loom_type_t type = loom_type_dialect_opaque(name_id);
    status = loom_module_intern_type(parser->module, type, out_type);
  }
  loom_parser_release_type_list(parser, param_types);
  return status;
}

//===----------------------------------------------------------------------===//
// Function type parsing
//===----------------------------------------------------------------------===//

// Parses a comma-separated type list terminated by RPAREN. Used for
// both argument and result type lists in function types. Caller has
// consumed the opening '('. This function consumes through ')'.
static iree_status_t loom_parse_type_list(loom_parser_t* parser,
                                          loom_type_parse_mode_t mode,
                                          loom_parser_type_list_t** inout_types,
                                          uint16_t* out_count) {
  iree_host_size_t start_count = (*inout_types)->count;
  uint32_t errors_before = parser->error_count;
  while (!loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_RPAREN) &&
         !loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_EOF)) {
    if ((*inout_types)->count > start_count) {
      if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_COMMA)) {
        break;
      }
    }
    if ((*inout_types)->count - start_count == UINT16_MAX) {
      loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
      return loom_parser_emit_token_text_error(parser, LOOM_ERR_PARSE_004,
                                               peek);
    }
    loom_type_t type = {0};
    IREE_RETURN_IF_ERROR(loom_parse_type(parser, mode, &type));
    if (parser->error_count > errors_before) {
      return iree_ok_status();
    }
    IREE_RETURN_IF_ERROR(
        loom_parser_type_list_append(parser, inout_types, type));
  }
  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_RPAREN)) {
    loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("')'"));
  }
  *out_count = (uint16_t)((*inout_types)->count - start_count);
  return iree_ok_status();
}

// Parses a function type into |*inout_types| and interns the resulting
// signature. Called after the opening LPAREN has been consumed.
static iree_status_t loom_parse_function_type_impl(
    loom_parser_t* parser, loom_type_parse_mode_t mode,
    loom_parser_type_list_t** inout_types, loom_type_t* out_type) {
  uint32_t errors_before = parser->error_count;
  uint16_t arg_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_parse_type_list(parser, mode, inout_types, &arg_count));
  if (parser->error_count > errors_before) {
    return iree_ok_status();
  }

  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_ARROW)) {
    loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("'->'"));
  }
  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_LPAREN)) {
    loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("'('"));
  }

  uint16_t result_count = 0;
  IREE_RETURN_IF_ERROR(
      loom_parse_type_list(parser, mode, inout_types, &result_count));
  if (parser->error_count > errors_before) {
    return iree_ok_status();
  }

  loom_type_t* arg_types = (*inout_types)->types;
  loom_type_t* result_types = arg_types + arg_count;
  return loom_module_intern_function_type(parser->module, arg_types, arg_count,
                                          result_types, result_count, out_type);
}

// Parses a function type: (arg_types) -> (result_types). Called after the
// opening LPAREN has been consumed.
static iree_status_t loom_parse_function_type(loom_parser_t* parser,
                                              loom_type_parse_mode_t mode,
                                              loom_type_t* out_type) {
  loom_parser_type_list_t* types = NULL;
  IREE_RETURN_IF_ERROR(loom_parser_acquire_type_list(parser, &types));
  iree_status_t status =
      loom_parse_function_type_impl(parser, mode, &types, out_type);
  loom_parser_release_type_list(parser, types);
  return status;
}

//===----------------------------------------------------------------------===//
// Type dispatch
//===----------------------------------------------------------------------===//

static iree_status_t loom_parse_register_unit_suffix(loom_parser_t* parser,
                                                     loom_token_t suffix_token,
                                                     uint32_t* out_unit_count) {
  iree_string_view_t count_text = iree_string_view_empty();
  if (iree_string_view_equal(suffix_token.text, IREE_SV("x"))) {
    loom_token_t count_token = loom_token_none();
    LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_INTEGER, &count_token);
    count_text = count_token.text;
    suffix_token = count_token;
  } else if (suffix_token.text.size >= 2 && suffix_token.text.data[0] == 'x') {
    count_text = iree_make_string_view(suffix_token.text.data + 1,
                                       suffix_token.text.size - 1);
  } else {
    return loom_parser_emit_unexpected_token(
        parser, suffix_token, IREE_SV("register unit suffix 'xN'"));
  }

  uint32_t unit_count = 0;
  if (!iree_string_view_atoi_uint32(count_text, &unit_count) ||
      unit_count == 0) {
    return loom_parser_emit_unexpected_token(
        parser, suffix_token, IREE_SV("positive register unit suffix 'xN'"));
  }
  *out_unit_count = unit_count;
  return iree_ok_status();
}

// Parses a target-low register type. Called after the `reg` keyword has been
// consumed. Grammar: reg<namespace.class [xN] [: value_type]>.
static iree_status_t loom_parse_register_type(loom_parser_t* parser,
                                              loom_type_parse_mode_t mode,
                                              loom_type_t* out_type) {
  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_LANGLE)) {
    loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("'<'"));
  }

  loom_token_t class_token = loom_token_none();
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_OP_NAME, &class_token);
  if (!loom_register_class_name_is_qualified(class_token.text)) {
    return loom_parser_emit_unexpected_token(
        parser, class_token, IREE_SV("namespace-qualified register class"));
  }
  uint32_t unit_count = 1;
  if (!loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_RANGLE) &&
      !loom_tokenizer_at(&parser->tokenizer, LOOM_TOKEN_COLON)) {
    loom_token_t suffix_token = loom_token_none();
    LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_BARE_IDENT, &suffix_token);
    IREE_RETURN_IF_ERROR(
        loom_parse_register_unit_suffix(parser, suffix_token, &unit_count));
  }
  loom_type_t value_type = loom_type_none();
  bool has_value_type =
      loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_COLON);
  if (has_value_type) {
    IREE_RETURN_IF_ERROR(loom_parse_type(parser, mode, &value_type));
  }
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RANGLE, NULL);

  if (!parser->low_repr.descriptor_set || !parser->low_asm_environment.vtable ||
      !parser->low_asm_environment.vtable->resolve_register_type) {
    return loom_parser_emit_unexpected_token(
        parser, class_token,
        IREE_SV("register class in a target-low descriptor context"));
  }
  loom_type_t type = loom_type_none();
  bool found = false;
  IREE_RETURN_IF_ERROR(
      parser->low_asm_environment.vtable->resolve_register_type(
          parser->low_asm_environment.state, parser->low_repr.descriptor_set,
          class_token.text, unit_count, &type, &found));
  if (!found) {
    return loom_parser_emit_unexpected_token(
        parser, class_token,
        IREE_SV("register class defined by the selected descriptor set"));
  }
  if (has_value_type) {
    return loom_module_intern_register_type(
        parser->module, loom_type_register_payload0(type),
        loom_type_register_payload1(type), value_type, out_type);
  }
  return loom_module_intern_type(parser->module, type, out_type);
}

// Consumes the type name and parses one validated compact shape grammar.
static iree_status_t loom_parse_compact_shape_type(
    loom_parser_t* parser, const loom_type_descriptor_t* descriptor,
    loom_type_parse_mode_t mode, loom_type_t* out_type) {
  loom_tokenizer_next(&parser->tokenizer);  // consume type keyword
  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_LANGLE)) {
    loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
    return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("'<'"));
  }
  iree_status_t status;
  if (descriptor->ir_kind == LOOM_TYPE_GROUP) {
    status = loom_parse_group_type(parser, mode, out_type);
  } else {
    status = loom_parse_shaped_type(parser, descriptor, mode, out_type);
  }
  parser->tokenizer.in_dim_list = false;  // cleanup on error paths
  return status;
}

static bool loom_parse_type_parameter_token_is_present(
    const loom_attr_descriptor_t* descriptor, loom_token_t token) {
  switch (descriptor->attr_kind) {
    case LOOM_ATTR_I64:
      return token.kind == LOOM_TOKEN_INTEGER;
    case LOOM_ATTR_F64:
      return token.kind == LOOM_TOKEN_FLOAT ||
             token.kind == LOOM_TOKEN_BARE_IDENT;
    case LOOM_ATTR_STRING:
      return token.kind == LOOM_TOKEN_STRING;
    case LOOM_ATTR_BOOL:
      return token.kind == LOOM_TOKEN_BARE_IDENT;
    case LOOM_ATTR_ENUM:
      return token.kind == LOOM_TOKEN_BARE_IDENT ||
             token.kind == LOOM_TOKEN_OP_NAME ||
             token.kind == LOOM_TOKEN_LANGLE;
    case LOOM_ATTR_I64_ARRAY:
    case LOOM_ATTR_F64_ARRAY:
    case LOOM_ATTR_STRING_ARRAY:
    case LOOM_ATTR_ENUM_ARRAY:
    case LOOM_ATTR_SIGNED_ENUM_SET:
    case LOOM_ATTR_SYMBOL_ARRAY:
    case LOOM_ATTR_PARAMETERIZED_ARRAY:
      return token.kind == LOOM_TOKEN_LBRACKET;
    case LOOM_ATTR_SYMBOL:
      return token.kind == LOOM_TOKEN_SYMBOL;
    case LOOM_ATTR_TYPE:
      return token.kind == LOOM_TOKEN_BARE_IDENT ||
             token.kind == LOOM_TOKEN_OP_NAME ||
             token.kind == LOOM_TOKEN_LPAREN;
    case LOOM_ATTR_DICT:
      return token.kind == LOOM_TOKEN_LBRACE;
    case LOOM_ATTR_ENCODING:
    case LOOM_ATTR_PARAMETERIZED:
      return token.kind == LOOM_TOKEN_HASH_ATTR;
    case LOOM_ATTR_BYTES:
      return token.kind == LOOM_TOKEN_BARE_IDENT;
    default:
      return false;
  }
}

static bool loom_parse_type_format_keyword_try_consume(
    loom_tokenizer_t* tokenizer, uint16_t keyword_id) {
  loom_token_kind_t expected_kind = loom_keyword_token_kind(keyword_id);
  if (expected_kind != LOOM_TOKEN_BARE_IDENT) {
    bool was_in_dim_list = tokenizer->in_dim_list;
    if (expected_kind == LOOM_TOKEN_DIM_X) {
      tokenizer->in_dim_list = true;
    }
    bool consumed = loom_tokenizer_try_consume(tokenizer, expected_kind);
    tokenizer->in_dim_list = was_in_dim_list;
    return consumed;
  }
  loom_bstring_t keyword = loom_keyword_bstring((loom_keyword_id_t)keyword_id);
  return keyword && loom_tokenizer_try_consume_keyword(
                        tokenizer, loom_bstring_view(keyword));
}

static bool loom_parse_type_optional_group_is_present(
    loom_parser_t* parser, const loom_type_descriptor_t* descriptor,
    uint16_t optional_index) {
  const loom_type_format_element_t* elements = descriptor->format_elements;
  loom_tokenizer_t lookahead = parser->tokenizer;
  uint16_t element_index = (uint16_t)(optional_index + 1);
  const uint16_t optional_end =
      (uint16_t)(optional_index + 1 + (elements[optional_index].data >> 8));
  for (; element_index < optional_end; ++element_index) {
    const loom_type_format_element_t* element = &elements[element_index];
    switch (element->kind) {
      case LOOM_TYPE_FMT_GLUE:
        break;
      case LOOM_TYPE_FMT_KEYWORD:
        if (!loom_parse_type_format_keyword_try_consume(&lookahead,
                                                        element->data)) {
          return false;
        }
        break;
      case LOOM_TYPE_FMT_PARAM:
        return loom_parse_type_parameter_token_is_present(
            &descriptor->parameterized
                 ->parameter_descriptors[element->field_index],
            loom_tokenizer_peek(&lookahead));
      case LOOM_TYPE_FMT_PARAM_KEY: {
        loom_token_t token = loom_tokenizer_peek(&lookahead);
        return token.kind == LOOM_TOKEN_BARE_IDENT &&
               iree_string_view_equal(
                   token.text,
                   loom_attr_descriptor_name(
                       &descriptor->parameterized
                            ->parameter_descriptors[element->field_index]));
      }
      default:
        return false;
    }
  }
  return true;
}

static iree_status_t loom_parse_parameterized_type_contents(
    loom_parser_t* parser, const loom_type_descriptor_t* descriptor,
    loom_type_parse_mode_t mode, loom_attribute_t* parameter_slots,
    loom_type_t* out_type) {
  loom_token_t type_token = loom_tokenizer_next(&parser->tokenizer);

  const loom_parameterized_type_descriptor_t* parameterized =
      descriptor->parameterized;
  if (!loom_tokenizer_try_consume(&parser->tokenizer, LOOM_TOKEN_LANGLE)) {
    if (!iree_any_bit_set(parameterized->flags,
                          LOOM_PARAMETERIZED_TYPE_OMIT_EMPTY_PARAMETER_LIST)) {
      loom_token_t peek = loom_tokenizer_peek(&parser->tokenizer);
      return loom_parser_emit_unexpected_token(parser, peek, IREE_SV("'<'"));
    }
    return loom_module_make_parameterized_type(
        parser->module, parameterized, parameter_slots,
        parameterized->parameter_count, out_type, /*out_type_id=*/NULL);
  }

  uint32_t errors_before = parser->error_count;
  for (uint16_t i = 0; i < descriptor->format_element_count; ++i) {
    const loom_type_format_element_t* element = &descriptor->format_elements[i];
    switch (element->kind) {
      case LOOM_TYPE_FMT_PARAM: {
        IREE_RETURN_IF_ERROR(loom_parse_attr_value_with_type_mode(
            parser, &parameterized->parameter_descriptors[element->field_index],
            mode, &parameter_slots[element->field_index]));
        break;
      }
      case LOOM_TYPE_FMT_PARAM_KEY: {
        loom_token_t token = loom_token_none();
        LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_BARE_IDENT, &token);
        iree_string_view_t expected_name = loom_attr_descriptor_name(
            &parameterized->parameter_descriptors[element->field_index]);
        if (!iree_string_view_equal(token.text, expected_name)) {
          return loom_parser_emit_unexpected_token(parser, token,
                                                   expected_name);
        }
        break;
      }
      case LOOM_TYPE_FMT_KEYWORD: {
        IREE_RETURN_IF_ERROR(loom_parse_keyword(parser, element->data));
        break;
      }
      case LOOM_TYPE_FMT_OPTIONAL:
        if (!loom_parse_type_optional_group_is_present(parser, descriptor, i)) {
          i = (uint16_t)(i +
                         LOOM_TYPE_FORMAT_OPTIONAL_SKIP_COUNT(element->data));
        }
        break;
      case LOOM_TYPE_FMT_GLUE:
        break;
      default:
        IREE_ASSERT_UNREACHABLE("unsupported parameterized type format kind");
        IREE_BUILTIN_UNREACHABLE();
    }
    if (parser->error_count > errors_before) {
      return iree_ok_status();
    }
  }
  LOOM_PARSE_EXPECT(parser, LOOM_TOKEN_RANGLE, NULL);
  if (parser->error_count > errors_before) {
    return iree_ok_status();
  }
  if (parameterized->ir_kind == LOOM_TYPE_REFERENCE) {
    const loom_symbol_ref_t declaration =
        loom_attr_as_symbol(parameter_slots[0]);
    iree_status_t status = loom_reference_type_make(
        parser->module, parameterized->reference_ownership, declaration,
        out_type);
    if (iree_status_is_invalid_argument(status)) {
      iree_status_ignore(status);
      const loom_diagnostic_param_t params[] = {
          loom_param_string(loom_string_table_get(
              &parser->module->strings,
              parser->module->symbols.entries[declaration.symbol_id].name_id)),
      };
      return loom_parser_emit(parser, LOOM_ERR_TYPE_023, params,
                              IREE_ARRAYSIZE(params), type_token);
    }
    return status;
  }
  return loom_module_make_parameterized_type(
      parser->module, parameterized, parameter_slots,
      parameterized->parameter_count, out_type, /*out_type_id=*/NULL);
}

static iree_status_t loom_parse_parameterized_type(
    loom_parser_t* parser, const loom_type_descriptor_t* descriptor,
    loom_type_parse_mode_t mode, loom_type_t* out_type) {
  const loom_parameterized_type_descriptor_t* parameterized =
      descriptor->parameterized;
  if (parameterized->ir_kind != LOOM_TYPE_PARAMETERIZED) {
    loom_attribute_t inline_parameter = loom_attr_absent();
    return loom_parse_parameterized_type_contents(parser, descriptor, mode,
                                                  &inline_parameter, out_type);
  }

  const uint8_t parameter_count = parameterized->parameter_count;
  if (!parameter_count) {
    return loom_parse_parameterized_type_contents(parser, descriptor, mode,
                                                  NULL, out_type);
  }

  // Recursive parsing can publish type-list leases, symbol bindings and other
  // state in parser_arena. Lease slots instead of rewinding that shared arena.
  loom_parser_type_parameters_t* parameters = parser->type_parameters_free_list;
  if (!parameters || parameters->capacity < parameter_count) {
    iree_host_size_t capacity = parameters ? parameters->capacity * 2 : 0;
    if (capacity < parameter_count) {
      capacity = parameter_count;
    }
    if (capacity > UINT8_MAX) {
      capacity = UINT8_MAX;
    }
    // Descriptor parameter counts fit in a byte, so this layout cannot
    // overflow.
    iree_host_size_t allocation_size =
        sizeof(*parameters) + capacity * sizeof(*parameters->values);
    loom_parser_type_parameters_t* replacement = NULL;
    IREE_RETURN_IF_ERROR(iree_arena_allocate(
        &parser->parser_arena, allocation_size, (void**)&replacement));
    replacement->capacity = capacity;
    replacement->next_free = parameters ? parameters->next_free : NULL;
    parameters = replacement;
  }
  parser->type_parameters_free_list = parameters->next_free;
  memset(parameters->values, 0,
         (iree_host_size_t)parameter_count * sizeof(*parameters->values));
  iree_status_t status = loom_parse_parameterized_type_contents(
      parser, descriptor, mode, parameters->values, out_type);
  parameters->next_free = parser->type_parameters_free_list;
  parser->type_parameters_free_list = parameters;
  return status;
}

static iree_status_t loom_parse_registered_type(loom_parser_t* parser,
                                                loom_token_t token,
                                                loom_type_parse_mode_t mode,
                                                loom_type_t* out_type,
                                                bool* out_matched) {
  *out_matched = false;
  const loom_type_descriptor_t* descriptor =
      loom_type_registry_lookup(parser->context, token.text);
  if (!descriptor) {
    return iree_ok_status();
  }
  *out_matched = true;

  if (descriptor->parameterized) {
    return loom_parse_parameterized_type(parser, descriptor, mode, out_type);
  }

  if (descriptor->format_element_count > 0 &&
      descriptor->format_elements[0].kind == LOOM_TYPE_FMT_SHAPE) {
    return loom_parse_compact_shape_type(parser, descriptor, mode, out_type);
  }

  switch (descriptor->ir_kind) {
    case LOOM_TYPE_POOL:
      loom_tokenizer_next(&parser->tokenizer);
      *out_type = loom_type_pool();
      return iree_ok_status();
    case LOOM_TYPE_BUFFER:
      loom_tokenizer_next(&parser->tokenizer);
      *out_type = loom_type_buffer();
      return iree_ok_status();
    case LOOM_TYPE_ERROR:
      loom_tokenizer_next(&parser->tokenizer);
      *out_type = loom_type_error();
      return iree_ok_status();
    case LOOM_TYPE_DIALECT:
      loom_tokenizer_next(&parser->tokenizer);
      return loom_parse_dialect_type(parser, token, mode, out_type);
    default:
      break;
  }
  return loom_parser_emit_unexpected_token(parser, token, IREE_SV("a type"));
}

iree_status_t loom_parse_type(loom_parser_t* parser,
                              loom_type_parse_mode_t mode,
                              loom_type_t* out_type) {
  loom_token_t token = loom_tokenizer_peek(&parser->tokenizer);

  if (token.kind == LOOM_TOKEN_BARE_IDENT) {
    // Scalar type keyword (f32, i8, index, ...).
    loom_scalar_type_t scalar_type = LOOM_SCALAR_TYPE_NONE;
    if (loom_scalar_type_parse(token.text, &scalar_type)) {
      loom_tokenizer_next(&parser->tokenizer);
      *out_type = loom_type_scalar(scalar_type);
      return iree_ok_status();
    }

    // "reg" keyword.
    if (iree_string_view_equal(token.text, IREE_SV("reg"))) {
      loom_tokenizer_next(&parser->tokenizer);
      return loom_parse_register_type(parser, mode, out_type);
    }

    bool matched_registered_type = false;
    IREE_RETURN_IF_ERROR(loom_parse_registered_type(
        parser, token, mode, out_type, &matched_registered_type));
    if (matched_registered_type) {
      return iree_ok_status();
    }

    // Unknown bare ident.
    loom_diagnostic_param_t params[] = {
        loom_param_string(token.text),
    };
    return loom_parser_emit(parser, LOOM_ERR_PARSE_007, params,
                            IREE_ARRAYSIZE(params), token);
  }

  // Dialect type: dotted name (e.g., hal.buffer).
  if (token.kind == LOOM_TOKEN_OP_NAME) {
    bool matched_registered_type = false;
    IREE_RETURN_IF_ERROR(loom_parse_registered_type(
        parser, token, mode, out_type, &matched_registered_type));
    if (matched_registered_type) {
      return iree_ok_status();
    }

    loom_tokenizer_next(&parser->tokenizer);
    return loom_parse_dialect_type(parser, token, mode, out_type);
  }

  // Function type: (types) -> (types).
  if (token.kind == LOOM_TOKEN_LPAREN) {
    loom_tokenizer_next(&parser->tokenizer);  // consume '('
    return loom_parse_function_type(parser, mode, out_type);
  }

  return loom_parser_emit_unexpected_token(parser, token, IREE_SV("a type"));
}
