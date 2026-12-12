// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/import/cxx/binding/math.h"

#include <cxx/builtin_signature.h>
#include <cxx/control.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/token.h>
#include <cxx/type_traits.h>
#include <cxx/types.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <string>
#include <string_view>

#include "loom/import/cxx/source/error.h"
#include "loom/ops/builder.h"
#include "loom/ops/scalar/ops.h"

namespace loom::cxx_import {
namespace {

// Exact source prototypes share the generated scalar projections and the
// source-storage writebacks for calls with pointer results.
constexpr MathOperation kOperations[] = {
    {"__cospi", LOOM_OP_SCALAR_COSPIF},
    {"__sinpi", LOOM_OP_SCALAR_SINPIF},
    {"abs", LOOM_OP_SCALAR_ABSI},
    {"acos", LOOM_OP_SCALAR_ACOSF},
    {"acosh", LOOM_OP_SCALAR_ACOSHF},
    {"asin", LOOM_OP_SCALAR_ASINF},
    {"asinh", LOOM_OP_SCALAR_ASINHF},
    {"atan", LOOM_OP_SCALAR_ATANF},
    {"atan2", LOOM_OP_SCALAR_ATAN2F},
    {"atanh", LOOM_OP_SCALAR_ATANHF},
    {"cbrt", LOOM_OP_SCALAR_CBRTF},
    {"ceil", LOOM_OP_SCALAR_CEILF},
    {"copysign", LOOM_OP_SCALAR_COPYSIGNF},
    {"cos", LOOM_OP_SCALAR_COSF},
    {"cosh", LOOM_OP_SCALAR_COSHF},
    {"cospi", LOOM_OP_SCALAR_COSPIF, MathResultForm::Scalar,
     MathPrototype::Device},
    {"erf", LOOM_OP_SCALAR_ERFF},
    {"erfc", LOOM_OP_SCALAR_ERFCF},
    {"exp", LOOM_OP_SCALAR_EXPF},
    {"exp2", LOOM_OP_SCALAR_EXP2F},
    {"expm1", LOOM_OP_SCALAR_EXPM1F},
    {"fabs", LOOM_OP_SCALAR_ABSF},
    {"fdim"},
    {"floor", LOOM_OP_SCALAR_FLOORF},
    {"fma", LOOM_OP_SCALAR_FMAF},
    {"fmax", LOOM_OP_SCALAR_MAXNUMF},
    {"fmin", LOOM_OP_SCALAR_MINNUMF},
    {"fmod", LOOM_OP_SCALAR_REMF},
    {"fpclassify"},
    {"frexp", LOOM_OP_KIND_UNKNOWN, MathResultForm::FractionAndExponent},
    {"hypot"},
    {"ilogb"},
    {"isfinite", LOOM_OP_SCALAR_ISFINITEF},
    {"isgreater"},
    {"isgreaterequal"},
    {"isinf", LOOM_OP_SCALAR_ISINFF},
    {"isless"},
    {"islessequal"},
    {"islessgreater"},
    {"isnan", LOOM_OP_SCALAR_ISNANF},
    {"isnormal"},
    {"isunordered"},
    {"labs", LOOM_OP_SCALAR_ABSI},
    {"ldexp", LOOM_OP_SCALAR_LDEXPF},
    {"lgamma"},
    {"llabs", LOOM_OP_SCALAR_ABSI},
    {"llrint"},
    {"llround"},
    {"log", LOOM_OP_SCALAR_LOGF},
    {"log10", LOOM_OP_SCALAR_LOG10F},
    {"log1p", LOOM_OP_SCALAR_LOG1PF},
    {"log2", LOOM_OP_SCALAR_LOG2F},
    {"logb"},
    {"lrint"},
    {"lround"},
    {"modf"},
    {"nearbyint"},
    {"nextafter"},
    {"nexttoward"},
    {"pow", LOOM_OP_SCALAR_POWF},
    {"remainder"},
    {"remquo"},
    {"rint"},
    {"round", LOOM_OP_SCALAR_ROUNDF},
    {"roundeven", LOOM_OP_SCALAR_ROUNDEVENF},
    {"rsqrt", LOOM_OP_SCALAR_RSQRTF, MathResultForm::Scalar,
     MathPrototype::Device},
    {"scalbln"},
    {"scalbn", LOOM_OP_SCALAR_LDEXPF},
    {"signbit"},
    {"sin", LOOM_OP_SCALAR_SINF},
    {"sincos", LOOM_OP_KIND_UNKNOWN, MathResultForm::RadianSineAndCosine},
    {"sincospi", LOOM_OP_KIND_UNKNOWN, MathResultForm::HalfTurnSineAndCosine,
     MathPrototype::Device},
    {"sinh", LOOM_OP_SCALAR_SINHF},
    {"sinpi", LOOM_OP_SCALAR_SINPIF, MathResultForm::Scalar,
     MathPrototype::Device},
    {"sqrt", LOOM_OP_SCALAR_SQRTF},
    {"tan", LOOM_OP_SCALAR_TANF},
    {"tanh", LOOM_OP_SCALAR_TANHF},
    {"tgamma"},
    {"trunc", LOOM_OP_SCALAR_TRUNCF},
};
static_assert([] {
  for (size_t index = 1; index < std::size(kOperations); ++index) {
    if (kOperations[index - 1].name() >= kOperations[index].name()) {
      return false;
    }
  }
  return true;
}());

const MathOperation* find_operation(std::string_view name) {
  auto* position = std::lower_bound(
      std::begin(kOperations), std::end(kOperations), name,
      [](const MathOperation& operation, std::string_view name) {
        return operation.name() < name;
      });
  return position != std::end(kOperations) && position->name() == name
             ? position
             : nullptr;
}

// Ordinary declarations keep source linkage unless they match the complete
// library prototype. Parameter and return types ignore top-level qualifiers.
bool matches_library_signature(cxx::TranslationUnit& unit,
                               const cxx::FunctionType* signature,
                               const MathOperation& operation,
                               std::string_view name) {
  const auto same_type = [&](const cxx::Type* left, const cxx::Type* right) {
    return unit.typeTraits().remove_cv(left) ==
           unit.typeTraits().remove_cv(right);
  };
  if (operation.prototype == MathPrototype::Device) {
    const auto suffix = name.substr(operation.name().size());
    const cxx::Type* element = unit.control()->getDoubleType();
    if (suffix == "f") {
      element = unit.control()->getFloatType();
    } else if (!suffix.empty()) {
      return false;
    }
    const auto& parameters = signature->parameterTypes();
    if (signature->isVariadic() || parameters.empty() ||
        !same_type(parameters[0], element)) {
      return false;
    }
    if (operation.result_form == MathResultForm::Scalar) {
      return parameters.size() == 1 &&
             same_type(signature->returnType(), element);
    }
    const auto* output = unit.control()->getPointerType(element);
    return parameters.size() == 3 &&
           same_type(signature->returnType(), unit.control()->getVoidType()) &&
           same_type(parameters[1], output) && same_type(parameters[2], output);
  }
  constexpr std::string_view prefix = "__builtin_";
  constexpr size_t maximum_name_length = [] {
    size_t length = 0;
    for (const auto& operation : kOperations) {
      length = std::max(length, operation.name().size());
    }
    return length + 1;
  }();
  std::array<char, prefix.size() + maximum_name_length> spelling;
  std::copy(prefix.begin(), prefix.end(), spelling.begin());
  std::copy(name.begin(), name.end(), spelling.begin() + prefix.size());
  const auto kind = cxx::Token::builtinFunctionKind(
      {spelling.data(), prefix.size() + name.size()});
  const auto catalog = cxx::builtinSignatureOf(kind);
  if (catalog.count != 1) {
    return false;
  }
  const auto expected = cxx::decodeBuiltinSignature(unit.control(), catalog, 0);
  return expected.type &&
         signature->isVariadic() == expected.type->isVariadic() &&
         same_type(signature->returnType(), expected.type->returnType()) &&
         std::ranges::equal(signature->parameterTypes(),
                            expected.type->parameterTypes(), same_type);
}

}  // namespace

const MathOperation* math_binding(cxx::TranslationUnit& unit,
                                  Diagnostics& diagnostics,
                                  cxx::FunctionSymbol* function,
                                  cxx::AST* owner) {
  const bool builtin =
      function->builtinKind() != cxx::BuiltinFunctionKind::T_NONE;
  if (!builtin && !function->hasCLinkage()) {
    return nullptr;
  }
  const auto& spelling =
      cxx::name_cast<cxx::Identifier>(function->name())->name();
  std::string_view name(spelling);
  if (builtin) {
    name.remove_prefix(std::string_view("__builtin_").size());
  }
  const auto* operation = find_operation(name);
  bool long_double = false;
  if (!operation && (name.ends_with('f') || name.ends_with('l'))) {
    long_double = name.ends_with('l');
    operation = find_operation(name.substr(0, name.size() - 1));
  }
  if (!operation) {
    return nullptr;
  }
  if (!builtin && !matches_library_signature(
                      unit, cxx::type_cast<cxx::FunctionType>(function->type()),
                      *operation, name)) {
    return nullptr;
  }
  const auto category = builtin ? "math builtin '" : "standard math function '";
  if (long_double) {
    diagnostics.reject(unit, owner,
                       category + std::string(spelling) +
                           "' requires long-double lowering; implicit "
                           "narrowing is not permitted");
  }
  if (operation->scalar == LOOM_OP_KIND_UNKNOWN &&
      operation->result_form == MathResultForm::Scalar) {
    diagnostics.reject(
        unit, owner,
        std::string("unsupported ") + category + std::string(spelling) + "'");
  }
  return operation;
}

MathOutputIntrinsic MathOutputIntrinsic::resolve(
    MathResultForm form, Types& types, const cxx::FunctionType* signature,
    cxx::AST* owner) {
  const auto& parameters = signature->parameterTypes();
  const auto* pointee =
      cxx::type_cast<cxx::PointerType>(types.unqualified(parameters[1]))
          ->elementType();
  return MathOutputIntrinsic(form, types.get(parameters[0], owner), pointee);
}

std::optional<Value> MathOutputIntrinsic::call(
    std::span<const Value> arguments, Storage& storage, uint8_t math_flags,
    cxx::AST* owner, loom_builder_t* builder,
    loom_location_id_t location) const {
  const auto store = [&](const Value& destination, loom_value_id_t value) {
    auto access = storage.dereference(
        storage.project(destination.pointer(), pointee_, owner), pointee_,
        owner);
    storage.store(access, value, pointee_, owner);
  };
  const auto input = arguments[0].ssa();
  if (form_ == MathResultForm::FractionAndExponent) {
    loom_op_t* op;
    check(loom_scalar_frexpf_build(builder, input, type_, location, &op));
    store(arguments[1], loom_scalar_frexpf_exponent(op));
    return Value(loom_scalar_frexpf_fraction(op));
  }
  const bool half_turns = form_ == MathResultForm::HalfTurnSineAndCosine;
  auto project = [&](loom_op_kind_t kind) {
    loom_op_t* projection;
    check(loom_builder_build_unary_op(builder, kind, math_flags, input, type_,
                                      location, &projection));
    return loom_op_results(projection)[0];
  };
  const auto sine =
      project(half_turns ? LOOM_OP_SCALAR_SINPIF : LOOM_OP_SCALAR_SINF);
  const auto cosine =
      project(half_turns ? LOOM_OP_SCALAR_COSPIF : LOOM_OP_SCALAR_COSF);
  store(arguments[1], sine);
  store(arguments[2], cosine);
  return std::nullopt;
}

}  // namespace loom::cxx_import
