// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_IMPORT_CXX_BINDING_SCALAR_BINDINGS_H_
#define LOOM_IMPORT_CXX_BINDING_SCALAR_BINDINGS_H_

#include "loom/ops/op_defs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Source category shared by the operation's variable-type fields.
typedef uint8_t loom_cxx_scalar_category_t;
enum loom_cxx_scalar_category_e {
  LOOM_CXX_SCALAR_CATEGORY_FLOAT,
  LOOM_CXX_SCALAR_CATEGORY_INTEGER,
};

// One generated scalar projection. Variable-type fields share a supported C++
// type; fixed fields use bool or signed i32. Multiple results form a source
// record.
typedef struct loom_cxx_scalar_binding_t {
  // Source category of the operation's variable-type fields.
  loom_cxx_scalar_category_t category;
  // Fixed number of scalar operands.
  uint8_t operand_count;
  // Fixed number of scalar results, in source record member order.
  uint8_t result_count;
  // Fixed signed-i32 fields, with operands followed by results.
  uint8_t fixed_i32_mask;
  // Fixed boolean fields, with operands followed by results.
  uint8_t fixed_i1_mask;
  // Whether the operation carries canonical scalar fast-math flags.
  bool has_fastmath;
  // Positive zero-sign preservation flag, or zero when unsupported by the op.
  uint8_t preserve_flag;
  // Typed operation builder adapted to the fixed operand array.
  iree_status_t (*build)(loom_builder_t* builder, uint8_t flags,
                         const loom_value_id_t* operands,
                         loom_type_t result_type, loom_location_id_t location,
                         loom_op_t** out_op);
} loom_cxx_scalar_binding_t;

// Generated projections and one-based row indices by scalar dialect ordinal.
// A zero index denotes a scalar operation without a C++ projection.
extern const loom_cxx_scalar_binding_t loom_cxx_scalar_bindings[];
extern const uint8_t loom_cxx_scalar_binding_indices[];

// Returns the C++ projection of a registered operation, or NULL.
static inline const loom_cxx_scalar_binding_t* loom_cxx_scalar_binding_for_op(
    loom_op_kind_t kind) {
  if (loom_op_dialect_id(kind) != LOOM_DIALECT_SCALAR) {
    return NULL;
  }
  const uint8_t index =
      loom_cxx_scalar_binding_indices[loom_op_dialect_index(kind)];
  return index ? &loom_cxx_scalar_bindings[index - 1] : NULL;
}

// Resolves one canonical scalar fast-math flag spelling.
bool loom_cxx_fastmath_flag_parse(iree_string_view_t name, uint8_t* out_flag);

#ifdef __cplusplus
}
#endif

#endif  // LOOM_IMPORT_CXX_BINDING_SCALAR_BINDINGS_H_
