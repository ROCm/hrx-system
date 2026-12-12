// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_IMPORT_CXX_BINDING_MATH_H_
#define LOOM_IMPORT_CXX_BINDING_MATH_H_

#include <cxx/ast_fwd.h>
#include <cxx/symbols_fwd.h>

#include <optional>
#include <span>
#include <string_view>

#include "loom/import/cxx/source/source.h"
#include "loom/import/cxx/value/storage.h"

namespace loom::cxx_import {

enum class MathResultForm : uint8_t {
  Scalar,
  FractionAndExponent,
  RadianSineAndCosine,
  HalfTurnSineAndCosine,
};

// Standard declarations take their prototypes from the frontend builtin
// catalog. Device declarations use the spelling's precision for the input
// and each result, including results written through pointers.
enum class MathPrototype : uint8_t { Builtin, Device };

// Source signature and result convention selected at declaration admission.
struct MathOperation {
  template <size_t N>
  constexpr MathOperation(const char (&name)[N],
                          loom_op_kind_t scalar = LOOM_OP_KIND_UNKNOWN,
                          MathResultForm result_form = MathResultForm::Scalar,
                          MathPrototype prototype = MathPrototype::Builtin)
      : scalar(scalar),
        result_form(result_form),
        prototype(prototype),
        name_length_(N - 1),
        name_(name) {
    static_assert(N - 1 <= UINT8_MAX);
  }

  constexpr std::string_view name() const { return {name_, name_length_}; }

  // Canonical projection for a scalar return, or LOOM_OP_KIND_UNKNOWN.
  loom_op_kind_t scalar;
  // Placement of the results in the source language.
  MathResultForm result_form;
  // Signature source for unannotated C declarations.
  MathPrototype prototype;

 private:
  // Length of the spelling in bytes, retained for declaration lookup.
  uint8_t name_length_;
  // Standard spelling before a float or long-double suffix.
  const char* name_;
};

// Resolves a builtin or exact C prototype. The frontend owns signature and
// argument conversions. Other declarations stay ordinary callable symbols.
const MathOperation* math_binding(cxx::TranslationUnit& unit,
                                  Diagnostics& diagnostics,
                                  cxx::FunctionSymbol* function,
                                  cxx::AST* owner);

// Writes through the source pointer representation used by frexp and sincos.
class MathOutputIntrinsic {
 public:
  static MathOutputIntrinsic resolve(MathResultForm form, Types& types,
                                     const cxx::FunctionType* signature,
                                     cxx::AST* owner);

  bool equivalent(const MathOutputIntrinsic& other) const {
    return form_ == other.form_ && loom_type_equal(type_, other.type_) &&
           pointee_ == other.pointee_;
  }

  std::optional<Value> call(std::span<const Value> arguments, Storage& storage,
                            uint8_t math_flags, cxx::AST* owner,
                            loom_builder_t* builder,
                            loom_location_id_t location) const;

 private:
  MathOutputIntrinsic(MathResultForm form, loom_type_t type,
                      const cxx::Type* pointee)
      : form_(form), type_(type), pointee_(pointee) {}

  // Result placement from the admitted source prototype.
  MathResultForm form_;
  // Floating element type of the input.
  loom_type_t type_;
  // Source element type shared by the output pointers.
  const cxx::Type* pointee_;
};

}  // namespace loom::cxx_import

#endif  // LOOM_IMPORT_CXX_BINDING_MATH_H_
