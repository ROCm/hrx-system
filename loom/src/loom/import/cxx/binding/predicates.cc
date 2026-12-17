// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/import/cxx/binding/predicates.h"

#include <cxx/ast.h>
#include <cxx/ast_interpreter.h>
#include <cxx/attributes.h>
#include <cxx/const_value.h>
#include <cxx/control.h>
#include <cxx/initialization.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/standard_conversion.h>
#include <cxx/symbols.h>
#include <cxx/token.h>
#include <cxx/types.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "loom/import/cxx/source/attributes.h"
#include "loom/import/cxx/source/constants.h"
#include "loom/import/cxx/source/expressions.h"

namespace loom::cxx_import {
namespace {

struct PredicateConstant {
  // Mathematical integer or binary64 bits after source-language conversions.
  int64_t payload;
  // Literal tag carried through signatures, body predicates, and config.
  loom_predicate_arg_tag_t tag = LOOM_PRED_ARG_CONST;
};

using PredicateOperand = std::variant<PredicateValue, PredicateConstant>;

std::optional<cxx::ConstValue> predicate_scalar_constant(
    cxx::TranslationUnit& unit, cxx::ExpressionAST* expression) {
  if (auto constant = scalar_constant(unit, expression)) {
    return constant;
  }
  auto* call =
      cxx::ast_cast<cxx::CallExpressionAST>(unwrap_expression(expression));
  auto* function = direct_callee(call);
  if (!function || !function->isConstexpr() || function->isDeleted()) {
    return std::nullopt;
  }
  cxx::StandardConversion conversion(&unit);
  auto converted =
      conversion.convertedConstantExpression(expression, expression->type);
  if (!converted) {
    return std::nullopt;
  }
  cxx::ASTInterpreter interpreter(&unit);
  return interpreter.evaluate(*converted);
}

int64_t signed_payload(uint64_t value, int bit_count) {
  if (bit_count == 64) {
    return std::bit_cast<int64_t>(value);
  }
  const uint64_t mask = (UINT64_C(1) << bit_count) - 1;
  value &= mask;
  if (value & (UINT64_C(1) << (bit_count - 1))) {
    value |= ~mask;
  }
  return std::bit_cast<int64_t>(value);
}

enum class AddressSourceType { Index, Offset };

std::optional<AddressSourceType> address_source_type(cxx::TranslationUnit& unit,
                                                     const cxx::Type* type) {
  auto* source_type =
      cxx::type_cast<cxx::ClassType>(unit.typeTraits().remove_cv(type));
  auto* binding =
      source_type ? annotation(source_type->definition(), "type") : nullptr;
  if (!binding || binding->arguments.size() != 1) {
    return std::nullopt;
  }
  if (binding->arguments[0]->name() == "index") {
    return AddressSourceType::Index;
  }
  if (binding->arguments[0]->name() == "offset") {
    return AddressSourceType::Offset;
  }
  return std::nullopt;
}

// An IEEE destination must cover the source exponent range and precision to
// preserve every finite value, both zero signs, infinity, and NaN comparisons.
bool is_exact_float_conversion(cxx::TranslationUnit& unit,
                               const cxx::Type* source,
                               const cxx::Type* destination) {
  const auto traits = unit.typeTraits();
  source = cxx::unattributed_type(traits.remove_cv(source));
  destination = cxx::unattributed_type(traits.remove_cv(destination));
  if (source == destination) {
    return true;
  }
  const auto* layout = unit.control()->memoryLayout();
  const auto from = layout->floatingPointFormat(source);
  const auto to = layout->floatingPointFormat(destination);
  return from && to &&
         to->specialValueEncoding ==
             cxx::FloatingPointFormat::SpecialValueEncoding::kIEEE &&
         from->maxExponent() <= to->maxExponent() &&
         from->significandDigits <= to->significandDigits;
}

// The C++ frontend applies the usual arithmetic conversions to operators.
// Named helpers receive the original literal, including all its integer bits.
std::optional<PredicateConstant> predicate_constant(
    cxx::TranslationUnit& unit, const cxx::ConstValue& constant,
    const cxx::Type* carrier_type) {
  const auto traits = unit.typeTraits();
  cxx::ASTInterpreter interpreter(&unit);
  if (traits.is_floating_point(carrier_type)) {
    if (const auto* integer = std::get_if<cxx::ConstInt>(&constant)) {
      const uint64_t limit =
          static_cast<uint64_t>(INT64_MAX) + integer->isNegative();
      if (integer->magnitude() > limit) {
        return std::nullopt;
      }
      return PredicateConstant{integer->toIntMax()};
    }
    if (auto value = interpreter.toDouble(constant)) {
      return PredicateConstant{std::bit_cast<int64_t>(*value),
                               LOOM_PRED_ARG_F64};
    }
    return std::nullopt;
  }

  int bit_count = 64;
  if (!address_source_type(unit, carrier_type)) {
    const auto representation = traits.integral_representation(carrier_type);
    if (!representation || representation->bits <= 0 ||
        representation->bits > 64) {
      return std::nullopt;
    }
    bit_count = representation->bits;
  }
  const auto number = interpreter.toInt(constant);
  if (!number) {
    return std::nullopt;
  }
  uint64_t raw_value = static_cast<uint64_t>(*number);
  if (bit_count < 64) {
    raw_value &= (UINT64_C(1) << bit_count) - 1;
  }
  return PredicateConstant{signed_payload(raw_value, bit_count)};
}

std::optional<bool> constant_truth(cxx::TranslationUnit& unit,
                                   cxx::ExpressionAST* expression) {
  auto constant = predicate_scalar_constant(unit, expression);
  if (!constant) {
    return std::nullopt;
  }
  cxx::ASTInterpreter interpreter(&unit);
  return interpreter.toBool(*constant);
}

std::optional<loom_predicate_kind_t> helper_kind(cxx::TranslationUnit& unit,
                                                 Diagnostics& diagnostics,
                                                 cxx::CallExpressionAST* call) {
  auto* attribute = annotation(direct_callee(call), "predicate");
  if (!attribute) {
    return std::nullopt;
  }
  loom_predicate_kind_t kind;
  if (attribute->arguments.size() != 1 ||
      !loom_predicate_kind_parse(view(attribute->arguments[0]->name()),
                                 &kind)) {
    diagnostics.reject(
        unit, call,
        "predicate helper requires one canonical Loom predicate name");
  }
  return kind;
}

bool is_result_call(cxx::CallExpressionAST* call) {
  return annotation(direct_callee(call), "predicate_result");
}

bool is_numeric_source_type(cxx::TranslationUnit& unit, const cxx::Type* type) {
  const auto traits = unit.typeTraits();
  return traits.is_arithmetic(type) || traits.is_enum(type);
}

// Admits expression forms whose values can be materialized at the assumption
// site without executing source side effects. Arithmetic must be total because
// an assumption condition is not evaluated by C++. Direct pointer-member reads
// snapshot the source object as ordinary C++ assumption lowering does.
class MaterializablePredicateExpression {
 public:
  MaterializablePredicateExpression(cxx::TranslationUnit& unit,
                                    Diagnostics& diagnostics)
      : unit_(unit), diagnostics_(diagnostics) {}

  std::optional<PredicateValue> project(cxx::ExpressionAST* expression) {
    if (!admit(expression)) {
      return std::nullopt;
    }
    PredicateValue value = {};
    value.origin = PredicateValueOrigin::Expression;
    value.dependencies = std::move(dependencies_);
    value.source = unwrap_expression(expression);
    value.converted = expression;
    value.root_type = value.source->type;
    return value;
  }

 private:
  bool admit_implicit_cast(cxx::ImplicitCastExpressionAST* cast) {
    if (cast->conversionFunction || !cast->expression ||
        !is_numeric_source_type(unit_, cast->type) ||
        !is_numeric_source_type(unit_, cast->expression->type)) {
      return false;
    }
    switch (cast->castKind) {
      case cxx::ImplicitCastKind::kIdentity:
      case cxx::ImplicitCastKind::kLValueToRValueConversion:
      case cxx::ImplicitCastKind::kIntegralPromotion:
      case cxx::ImplicitCastKind::kFloatingPointPromotion:
      case cxx::ImplicitCastKind::kIntegralConversion:
      case cxx::ImplicitCastKind::kFloatingPointConversion:
      case cxx::ImplicitCastKind::kBooleanConversion:
      case cxx::ImplicitCastKind::kQualificationConversion:
        return admit(cast->expression);
      case cxx::ImplicitCastKind::kFloatingIntegralConversion:
        // Integer-to-float conversion is total. Float-to-integer conversion
        // is partial for NaNs and out-of-range values.
        return unit_.typeTraits().is_integral_or_enum(cast->expression->type) &&
               unit_.typeTraits().is_floating_point(cast->type) &&
               admit(cast->expression);
      default:
        return false;
    }
  }

  bool admit_binary(cxx::BinaryExpressionAST* binary) {
    if (binary->symbol || !binary->leftExpression || !binary->rightExpression) {
      return false;
    }
    const auto traits = unit_.typeTraits();
    const bool left_numeric =
        is_numeric_source_type(unit_, binary->leftExpression->type);
    const bool right_numeric =
        is_numeric_source_type(unit_, binary->rightExpression->type);
    const bool integral =
        traits.is_integral_or_enum(binary->leftExpression->type) &&
        traits.is_integral_or_enum(binary->rightExpression->type);
    const bool floating =
        traits.is_floating_point(binary->leftExpression->type) &&
        traits.is_floating_point(binary->rightExpression->type);
    bool total = false;
    switch (binary->op) {
      case cxx::TokenKind::T_PLUS:
      case cxx::TokenKind::T_MINUS:
      case cxx::TokenKind::T_STAR:
      case cxx::TokenKind::T_EQUAL_EQUAL:
      case cxx::TokenKind::T_EXCLAIM_EQUAL:
      case cxx::TokenKind::T_LESS:
      case cxx::TokenKind::T_LESS_EQUAL:
      case cxx::TokenKind::T_GREATER:
      case cxx::TokenKind::T_GREATER_EQUAL:
        total = left_numeric && right_numeric;
        break;
      case cxx::TokenKind::T_SLASH:
        total = floating;
        break;
      case cxx::TokenKind::T_AMP:
      case cxx::TokenKind::T_BAR:
      case cxx::TokenKind::T_CARET:
        total = integral;
        break;
      default:
        break;
    }
    return total && admit(binary->leftExpression) &&
           admit(binary->rightExpression);
  }

  bool admit_unary(cxx::UnaryExpressionAST* unary) {
    if (unary->symbol || !unary->expression) {
      return false;
    }
    const auto traits = unit_.typeTraits();
    switch (unary->op) {
      case cxx::TokenKind::T_PLUS:
      case cxx::TokenKind::T_MINUS:
        return is_numeric_source_type(unit_, unary->expression->type) &&
               admit(unary->expression);
      case cxx::TokenKind::T_TILDE:
        return traits.is_integral_or_enum(unary->expression->type) &&
               admit(unary->expression);
      case cxx::TokenKind::T_EXCLAIM:
        return is_numeric_source_type(unit_, unary->expression->type) &&
               admit(unary->expression);
      default:
        return false;
    }
  }

  bool admit_member(cxx::MemberExpressionAST* member) {
    auto* field = cxx::symbol_cast<cxx::FieldSymbol>(member->symbol);
    const bool is_vector_component =
        member->vectorComponentKind != cxx::VectorComponentKind::kNone;
    if (!is_vector_component && (!field || field->isStatic())) {
      return false;
    }
    if (member->accessOp == cxx::TokenKind::T_DOT) {
      return admit(member->baseExpression);
    }
    if (member->accessOp != cxx::TokenKind::T_MINUS_GREATER) {
      return false;
    }

    auto* base = unwrap_expression(member->baseExpression);
    auto* id = cxx::ast_cast<cxx::IdExpressionAST>(base);
    auto traits = unit_.typeTraits();
    auto* pointer = cxx::type_cast<cxx::PointerType>(traits.remove_cv(
        traits.remove_reference(member->baseExpression->type)));
    if (!id || !id->symbol || !pointer) {
      diagnostics_.reject(
          unit_, member,
          "predicate pointer-member reads require a direct retained pointer "
          "binding");
    }
    if (traits.is_volatile(pointer->elementType())) {
      diagnostics_.reject(
          unit_, member,
          "predicate expressions cannot read volatile values because no "
          "runtime comparison is emitted");
    }
    dependencies_.push_back({id->symbol, id});
    return true;
  }

  bool admit(cxx::ExpressionAST* expression) {
    if (!expression) {
      return false;
    }
    if (unit_.typeTraits().is_volatile(expression->type)) {
      diagnostics_.reject(
          unit_, expression,
          "predicate expressions cannot read volatile values because no "
          "runtime comparison is emitted");
    }
    if (auto* cast =
            cxx::ast_cast<cxx::ImplicitCastExpressionAST>(expression)) {
      return admit_implicit_cast(cast);
    }
    if (auto* nested = cxx::ast_cast<cxx::NestedExpressionAST>(expression)) {
      return admit(nested->expression);
    }
    if (auto* initializer =
            cxx::ast_cast<cxx::DefaultInitializerExpressionAST>(expression)) {
      return admit(initializer->expression);
    }
    if (auto* initializer =
            cxx::ast_cast<cxx::EqualInitializerAST>(expression)) {
      return admit(initializer->expression);
    }
    if (address_source_type(unit_, expression->type)) {
      cxx::List<cxx::ExpressionAST*>* arguments = nullptr;
      if (auto* construction =
              cxx::ast_cast<cxx::TypeConstructionAST>(expression)) {
        arguments = construction->expressionList;
      } else if (auto* construction =
                     cxx::ast_cast<cxx::BracedTypeConstructionAST>(
                         expression)) {
        arguments =
            cxx::Initializer(construction->bracedInitList).expressionList();
      }
      if (arguments && !arguments->next) {
        // Semantic index/offset construction is an integer conversion, not
        // an arbitrary source constructor. Its operand must still be total.
        return unit_.typeTraits().is_integral_or_enum(arguments->value->type) &&
               admit(arguments->value);
      }
    }
    if (auto* constant = cxx::ast_cast<cxx::ConstExpressionAST>(expression)) {
      return constant->constValue &&
             is_numeric_source_type(unit_, constant->type);
    }
    if (auto* id = cxx::ast_cast<cxx::IdExpressionAST>(expression)) {
      if (!id->symbol) {
        return false;
      }
      if (cxx::symbol_cast<cxx::EnumeratorSymbol>(id->symbol)) {
        return true;
      }
      if (auto* variable = cxx::symbol_cast<cxx::VariableSymbol>(id->symbol);
          variable && variable->constValue() &&
          (variable->isConstexpr() ||
           unit_.typeTraits().is_const(variable->type()))) {
        return true;
      }
      dependencies_.push_back({id->symbol, id});
      return true;
    }
    if (auto* member = cxx::ast_cast<cxx::MemberExpressionAST>(expression)) {
      return admit_member(member);
    }
    if (auto* unary = cxx::ast_cast<cxx::UnaryExpressionAST>(expression)) {
      return admit_unary(unary);
    }
    if (auto* binary = cxx::ast_cast<cxx::BinaryExpressionAST>(expression)) {
      return admit_binary(binary);
    }
    if (auto* literal =
            cxx::ast_cast<cxx::IntLiteralExpressionAST>(expression)) {
      return !literal->literalOperatorCall;
    }
    if (auto* literal =
            cxx::ast_cast<cxx::FloatLiteralExpressionAST>(expression)) {
      return !literal->literalOperatorCall;
    }
    if (auto* literal =
            cxx::ast_cast<cxx::CharLiteralExpressionAST>(expression)) {
      return !literal->literalOperatorCall;
    }
    return cxx::ast_cast<cxx::BoolLiteralExpressionAST>(expression) ||
           cxx::ast_cast<cxx::SizeofExpressionAST>(expression) ||
           cxx::ast_cast<cxx::SizeofTypeExpressionAST>(expression) ||
           cxx::ast_cast<cxx::AlignofTypeExpressionAST>(expression) ||
           cxx::ast_cast<cxx::BuiltinOffsetofExpressionAST>(expression);
  }

  cxx::TranslationUnit& unit_;
  Diagnostics& diagnostics_;
  std::vector<PredicateDependency> dependencies_;
};

std::optional<PredicateValue> predicate_value(
    cxx::TranslationUnit& unit, Diagnostics& diagnostics,
    cxx::ExpressionAST* expression,
    PredicateExpressionPolicy expression_policy) {
  auto* identity = unwrap_expression(expression);
  PredicateValue value = {};
  if (auto* call = cxx::ast_cast<cxx::CallExpressionAST>(identity);
      call && expression_policy == PredicateExpressionPolicy::RetainedValues &&
      has_op_binding(direct_callee(call), kViewDimOperation)) {
    if (!call->expressionList || call->expressionList->next) {
      diagnostics.reject(unit, call, "view.dim requires one source view");
    }
    value.view_dimension = direct_callee(call);
    identity = unwrap_expression(call->expressionList->value);
    // The frontend copies a by-value view from a single source initializer.
    if (auto* init = cxx::ast_cast<cxx::ParenInitializerAST>(identity)) {
      auto* source = cxx::Initializer(init).singleExpression();
      if (source && unit.typeTraits().remove_cv(source->type) ==
                        unit.typeTraits().remove_cv(init->type)) {
        identity = unwrap_expression(source);
      }
    }
  }
  std::vector<cxx::Symbol*> members;
  while (auto* member = cxx::ast_cast<cxx::MemberExpressionAST>(identity)) {
    auto* field = cxx::symbol_cast<cxx::FieldSymbol>(member->symbol);
    if (!field || field->isStatic() ||
        member->accessOp != cxx::TokenKind::T_DOT) {
      if (expression_policy ==
          PredicateExpressionPolicy::MaterializableValues) {
        return MaterializablePredicateExpression(unit, diagnostics)
            .project(expression);
      }
      diagnostics.reject(
          unit, member,
          "predicate member paths require direct non-static record fields");
    }
    members.push_back(field);
    const size_t prefix_begin = members.size();
    auto classes = *member_object_classes(unit, member);
    if (classes.object != classes.declaring) {
      auto path = classes.object->subobjectPath(classes.declaring);
      members.insert(members.end(), path->begin(), path->end());
    }
    std::reverse(members.begin() + prefix_begin, members.end());
    identity = unwrap_expression(member->baseExpression);
    if (auto* cast = cxx::ast_cast<cxx::ImplicitCastExpressionAST>(identity);
        cast &&
        cast->castKind == cxx::ImplicitCastKind::kDerivedToBaseConversion) {
      const size_t adjustment_begin = members.size();
      for (auto* subobject : cxx::ListView{cast->subobjectPath}) {
        members.push_back(subobject);
      }
      std::reverse(members.begin() + adjustment_begin, members.end());
      identity = unwrap_expression(cast->expression);
    }
  }
  std::reverse(members.begin(), members.end());

  value.members = std::move(members);
  value.source = unwrap_expression(expression);
  value.converted = expression;
  value.root_type = identity->type;
  if (auto* id = cxx::ast_cast<cxx::IdExpressionAST>(identity)) {
    value.origin = PredicateValueOrigin::Binding;
    value.binding = id->symbol;
  } else if (auto* call = cxx::ast_cast<cxx::CallExpressionAST>(identity);
             call && is_result_call(call)) {
    if (call->expressionList) {
      diagnostics.reject(unit, call,
                         "predicate result placeholder takes no arguments");
    }
    value.origin = PredicateValueOrigin::Result;
  } else {
    return expression_policy == PredicateExpressionPolicy::MaterializableValues
               ? MaterializablePredicateExpression(unit, diagnostics)
                     .project(expression)
               : std::nullopt;
  }

  if (unit.typeTraits().is_volatile(value.source->type)) {
    diagnostics.reject(
        unit, value.source,
        "predicate expressions cannot read volatile values because no "
        "runtime comparison is emitted");
  }
  return value;
}

PredicateOperand predicate_operand(
    cxx::TranslationUnit& unit, Diagnostics& diagnostics,
    cxx::ExpressionAST* expression, const cxx::Type* carrier_type,
    PredicateExpressionPolicy expression_policy) {
  if (unit.typeTraits().is_floating_point(expression->type) &&
      !is_exact_float_conversion(unit, expression->type,
                                 unit.control()->getDoubleType())) {
    diagnostics.reject(unit, expression,
                       "floating predicate operands require a source format "
                       "no wider than binary64");
  }
  if (auto scalar = predicate_scalar_constant(unit, expression)) {
    if (auto constant = predicate_constant(unit, *scalar, carrier_type)) {
      return *constant;
    }
    if (unit.typeTraits().is_floating_point(carrier_type) &&
        std::holds_alternative<cxx::ConstInt>(*scalar)) {
      diagnostics.reject(unit, expression,
                         "an integer literal in a floating predicate must "
                         "fit in a signed 64-bit integer");
    }
  }
  if (auto value =
          predicate_value(unit, diagnostics, expression, expression_policy)) {
    return std::move(*value);
  }
  diagnostics.reject(
      unit, expression,
      "predicate operands must be retained scalar values, compile-time "
      "constants, or scalar expressions safe to evaluate unconditionally");
}

bool same_value(const PredicateValue& left, const PredicateValue& right) {
  if (left.origin != right.origin ||
      left.converted->type != right.converted->type) {
    return false;
  }
  if (left.origin == PredicateValueOrigin::Expression) {
    return left.source == right.source;
  }
  return left.binding == right.binding && left.members == right.members &&
         left.view_dimension == right.view_dimension;
}

bool is_relation_operator(cxx::TokenKind op) {
  switch (op) {
    case cxx::TokenKind::T_EQUAL_EQUAL:
    case cxx::TokenKind::T_EXCLAIM_EQUAL:
    case cxx::TokenKind::T_LESS:
    case cxx::TokenKind::T_LESS_EQUAL:
    case cxx::TokenKind::T_GREATER:
    case cxx::TokenKind::T_GREATER_EQUAL:
      return true;
    default:
      return false;
  }
}

void reject_false(cxx::TranslationUnit& unit, Diagnostics& diagnostics,
                  cxx::ExpressionAST* expression) {
  diagnostics.reject(unit, expression,
                     "predicate condition is statically false; Loom has no "
                     "unreachable-path contract representation");
}

void append_literal_predicate(loom_predicate_kind_t kind, PredicateValue value,
                              PredicateConstant literal,
                              std::vector<ProjectedPredicate>& output) {
  ProjectedPredicate projected = {};
  projected.values[0] = std::move(value);
  projected.value_count = 1;
  projected.predicate = {
      .kind = kind,
      .arg_count = 2,
      .arg_tags = {LOOM_PRED_ARG_VALUE, literal.tag},
      .args = {0, literal.payload},
  };
  output.push_back(std::move(projected));
}

void append_range_predicate(PredicateValue value, int64_t lower, int64_t upper,
                            std::vector<ProjectedPredicate>& output) {
  ProjectedPredicate projected = {};
  projected.values[0] = std::move(value);
  projected.value_count = 1;
  projected.predicate = {
      .kind = LOOM_PREDICATE_RANGE,
      .arg_count = 3,
      .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_CONST,
                   LOOM_PRED_ARG_CONST},
      .args = {0, lower, upper},
  };
  output.push_back(std::move(projected));
}

// Floating self-comparisons test a single value's NaN class. Keep one
// binding and one refined alias for both operator and helper spellings.
void append_projected_predicate(cxx::TranslationUnit& unit,
                                ProjectedPredicate&& projected,
                                std::vector<ProjectedPredicate>& output) {
  auto& predicate = projected.predicate;
  if (projected.value_count == 2 && (predicate.kind <= LOOM_PREDICATE_GE) &&
      same_value(projected.values[0], projected.values[1]) &&
      unit.typeTraits().is_floating_point(projected.values[0].source->type)) {
    projected.value_count = 1;
    predicate.args[1] = 0;
    if (predicate.kind == LOOM_PREDICATE_EQ ||
        predicate.kind == LOOM_PREDICATE_LE ||
        predicate.kind == LOOM_PREDICATE_GE) {
      predicate = {
          .kind = LOOM_PREDICATE_NOT_NAN,
          .arg_count = 1,
          .arg_tags = {LOOM_PRED_ARG_VALUE},
      };
    }
  }
  output.push_back(std::move(projected));
}

void append_value_predicate(cxx::TranslationUnit& unit,
                            loom_predicate_kind_t kind, PredicateValue left,
                            PredicateValue right,
                            std::vector<ProjectedPredicate>& output) {
  ProjectedPredicate projected = {};
  projected.values[0] = std::move(left);
  projected.values[1] = std::move(right);
  projected.value_count = 2;
  projected.predicate = {
      .kind = kind,
      .arg_count = 2,
      .arg_tags = {LOOM_PRED_ARG_VALUE, LOOM_PRED_ARG_VALUE},
      .args = {0, 1},
  };
  append_projected_predicate(unit, std::move(projected), output);
}

loom_predicate_kind_t relation_kind(cxx::TranslationUnit& unit,
                                    Diagnostics& diagnostics,
                                    cxx::BinaryExpressionAST* comparison) {
  if (comparison->symbol) {
    diagnostics.reject(unit, comparison,
                       "predicate comparisons require builtin operators");
  }
  switch (comparison->op) {
    case cxx::TokenKind::T_EQUAL_EQUAL:
      return LOOM_PREDICATE_EQ;
    case cxx::TokenKind::T_EXCLAIM_EQUAL:
      return LOOM_PREDICATE_NE;
    case cxx::TokenKind::T_LESS:
      return LOOM_PREDICATE_LT;
    case cxx::TokenKind::T_LESS_EQUAL:
      return LOOM_PREDICATE_LE;
    case cxx::TokenKind::T_GREATER:
      return LOOM_PREDICATE_GT;
    case cxx::TokenKind::T_GREATER_EQUAL:
      return LOOM_PREDICATE_GE;
    default:
      diagnostics.reject(
          unit, comparison,
          "predicate expressions require comparisons, predicate helpers, "
          "or conjunctions joined by &&");
  }
}

loom_predicate_kind_t unsigned_relation_kind(loom_predicate_kind_t kind) {
  switch (kind) {
    case LOOM_PREDICATE_LT:
      return LOOM_PREDICATE_ULT;
    case LOOM_PREDICATE_LE:
      return LOOM_PREDICATE_ULE;
    case LOOM_PREDICATE_GT:
      return LOOM_PREDICATE_UGT;
    case LOOM_PREDICATE_GE:
      return LOOM_PREDICATE_UGE;
    default:
      return kind;
  }
}

void append_unsigned_constant_predicate(
    cxx::TranslationUnit& unit, Diagnostics& diagnostics,
    cxx::ExpressionAST* expression, loom_predicate_kind_t kind,
    PredicateValue value, PredicateConstant constant, int bit_count,
    std::vector<ProjectedPredicate>& predicates) {
  const uint64_t sign_bit = UINT64_C(1) << (bit_count - 1);
  const uint64_t signed_maximum = sign_bit - 1;
  const uint64_t unsigned_maximum =
      bit_count == 64 ? UINT64_MAX : (UINT64_C(1) << bit_count) - 1;
  const uint64_t bound =
      static_cast<uint64_t>(constant.payload) & unsigned_maximum;
  switch (kind) {
    case LOOM_PREDICATE_EQ:
    case LOOM_PREDICATE_NE:
      append_literal_predicate(kind, std::move(value), constant, predicates);
      return;
    case LOOM_PREDICATE_LT:
      if (bound == 0) {
        reject_false(unit, diagnostics, expression);
      }
      if (bound <= sign_bit) {
        append_range_predicate(std::move(value), 0,
                               static_cast<int64_t>(bound - 1), predicates);
        return;
      }
      if (bound == unsigned_maximum) {
        append_literal_predicate(LOOM_PREDICATE_NE, std::move(value),
                                 {signed_payload(unsigned_maximum, bit_count)},
                                 predicates);
        return;
      }
      break;
    case LOOM_PREDICATE_LE:
      if (bound <= signed_maximum) {
        append_range_predicate(std::move(value), 0, static_cast<int64_t>(bound),
                               predicates);
        return;
      }
      if (bound == unsigned_maximum) {
        return;
      }
      if (bound == unsigned_maximum - 1) {
        append_literal_predicate(LOOM_PREDICATE_NE, std::move(value),
                                 {signed_payload(unsigned_maximum, bit_count)},
                                 predicates);
        return;
      }
      break;
    case LOOM_PREDICATE_GT:
      if (bound == 0) {
        append_literal_predicate(LOOM_PREDICATE_NE, std::move(value), {0},
                                 predicates);
        return;
      }
      if (bound == unsigned_maximum) {
        reject_false(unit, diagnostics, expression);
      }
      if (bound >= signed_maximum) {
        append_range_predicate(std::move(value),
                               signed_payload(bound + 1, bit_count), -1,
                               predicates);
        return;
      }
      break;
    case LOOM_PREDICATE_GE:
      if (bound == 0) {
        return;
      }
      if (bound == 1) {
        append_literal_predicate(LOOM_PREDICATE_NE, std::move(value), {0},
                                 predicates);
        return;
      }
      if (bound >= sign_bit) {
        append_range_predicate(std::move(value), constant.payload, -1,
                               predicates);
        return;
      }
      break;
    default:
      break;
  }
  append_literal_predicate(unsigned_relation_kind(kind), std::move(value),
                           constant, predicates);
}

// Config helpers omit their first operand. Its declaration supplies the
// carrier even when the literal uses a narrower or wider integer type.
void check_config_argument_type(cxx::TranslationUnit& unit,
                                Diagnostics& diagnostics,
                                cxx::ExpressionAST* argument,
                                const cxx::Type* subject_type) {
  const auto traits = unit.typeTraits();
  const auto* argument_type = cxx::unattributed_type(
      traits.remove_restrict(traits.remove_cv(argument->type)));
  if (argument_type == subject_type ||
      (traits.is_floating_point(subject_type) &&
       traits.is_floating_point(argument_type))) {
    return;
  }
  const bool address = address_source_type(unit, subject_type).has_value();
  if ((address || traits.is_floating_point(subject_type)) &&
      traits.is_integral_or_enum(argument_type) &&
      argument_type->kind() != cxx::TypeKind::kBool) {
    return;
  }
  diagnostics.reject(unit, argument,
                     address ? "address config predicate arguments must be "
                               "integral or enum constants"
                             : "config predicate arguments must match the "
                               "declared source type");
}

// A named predicate retains the operands before C++ arithmetic conversions.
bool compatible_helper_types(cxx::TranslationUnit& unit,
                             loom_predicate_kind_t kind,
                             const cxx::Type* subject, const cxx::Type* other) {
  const auto traits = unit.typeTraits();
  subject = traits.remove_cv(subject);
  other = traits.remove_cv(other);
  if (traits.is_same(subject, other)) {
    return true;
  }
  if (!traits.is_integral(subject) || !traits.is_integral(other)) {
    // A kernel coordinate and type::index both retain a logical index.
    const auto address = address_source_type(unit, subject);
    return address && address == address_source_type(unit, other);
  }

  // Mathematical integer relations can cross widths. Unsigned ordering
  // interprets the operands' bits at one common Loom width (bool is i1).
  if (!loom_predicate_kind_is_unsigned_ordering(kind)) {
    return true;
  }
  if (subject->kind() == cxx::TypeKind::kBool ||
      other->kind() == cxx::TypeKind::kBool) {
    return false;
  }
  const auto lhs = traits.integral_representation(subject);
  const auto rhs = traits.integral_representation(other);
  return lhs && rhs && lhs->bits == rhs->bits;
}

void append_helper_predicate(cxx::TranslationUnit& unit,
                             Diagnostics& diagnostics,
                             cxx::CallExpressionAST* call,
                             loom_predicate_kind_t kind,
                             const cxx::Type* implicit_subject_type,
                             PredicateExpressionPolicy expression_policy,
                             std::vector<ProjectedPredicate>& output) {
  const uint8_t expected_count = loom_predicate_kind_argument_count(kind);
  size_t source_count = 0;
  for (auto* ignored : cxx::ListView{call->expressionList}) {
    (void)ignored;
    ++source_count;
  }
  const size_t implicit_count = implicit_subject_type ? 1 : 0;
  if (expected_count < implicit_count ||
      source_count != expected_count - implicit_count) {
    diagnostics.reject(
        unit, call,
        std::string(loom_predicate_kind_name(kind)) +
            (implicit_subject_type
                 ? " config predicate has the wrong argument count"
                 : " predicate has the wrong argument count"));
  }

  ProjectedPredicate projected = {};
  projected.predicate.kind = kind;
  projected.predicate.arg_count = expected_count;
  if (implicit_subject_type) {
    projected.values[0].origin = PredicateValueOrigin::Subject;
    projected.predicate.arg_tags[0] = LOOM_PRED_ARG_VALUE;
    projected.predicate.args[0] = 0;
    projected.value_count = 1;
  }

  const cxx::Type* carrier_type = implicit_subject_type;
  size_t argument_index = implicit_count;
  for (auto* expression : cxx::ListView{call->expressionList}) {
    if (implicit_subject_type) {
      check_config_argument_type(unit, diagnostics, expression,
                                 implicit_subject_type);
    } else if (argument_index == 0) {
      carrier_type = expression->type;
    }
    auto operand = predicate_operand(unit, diagnostics, expression,
                                     carrier_type, expression_policy);
    if (auto* value = std::get_if<PredicateValue>(&operand)) {
      if (argument_index > 0 &&
          !compatible_helper_types(unit, kind, carrier_type,
                                   value->source->type)) {
        diagnostics.reject(
            unit, value->source,
            "retained predicate values have incompatible scalar domains");
      }
      if (!predicate_accepts_source_type(unit, kind, value->source->type)) {
        diagnostics.reject(unit, value->source,
                           std::string(loom_predicate_kind_name(kind)) +
                               " does not accept this C++ value type");
      }
      projected.predicate.arg_tags[argument_index] = LOOM_PRED_ARG_VALUE;
      projected.predicate.args[argument_index] = projected.value_count;
      projected.values[projected.value_count++] = std::move(*value);
    } else {
      auto constant = std::get<PredicateConstant>(operand);
      projected.predicate.arg_tags[argument_index] = constant.tag;
      projected.predicate.args[argument_index] = constant.payload;
    }
    ++argument_index;
  }
  if (projected.predicate.arg_tags[0] != LOOM_PRED_ARG_VALUE) {
    diagnostics.reject(unit, call,
                       "a predicate's first argument must be a retained "
                       "value or an implicit config subject");
  }
  if (kind == LOOM_PREDICATE_MULTIPLE_OF &&
      projected.predicate.arg_tags[1] == LOOM_PRED_ARG_CONST &&
      projected.predicate.args[1] <= 0) {
    diagnostics.reject(unit, call, "multiple_of requires a positive divisor");
  }
  if (kind == LOOM_PREDICATE_RANGE &&
      projected.predicate.arg_tags[1] == LOOM_PRED_ARG_CONST &&
      projected.predicate.arg_tags[2] == LOOM_PRED_ARG_CONST &&
      projected.predicate.args[1] > projected.predicate.args[2]) {
    reject_false(unit, diagnostics, call);
  }
  append_projected_predicate(unit, std::move(projected), output);
}

void collect_predicates(cxx::TranslationUnit& unit, Diagnostics& diagnostics,
                        cxx::ExpressionAST* expression,
                        const cxx::Type* implicit_subject_type,
                        PredicateExpressionPolicy expression_policy,
                        std::vector<ProjectedPredicate>& predicates) {
  auto* condition =
      cxx::ast_cast<cxx::BinaryExpressionAST>(unwrap_expression(expression));
  if (condition && !condition->symbol &&
      condition->op == cxx::TokenKind::T_AMP_AMP) {
    collect_predicates(unit, diagnostics, condition->leftExpression,
                       implicit_subject_type, expression_policy, predicates);
    collect_predicates(unit, diagnostics, condition->rightExpression,
                       implicit_subject_type, expression_policy, predicates);
    return;
  }
  if (auto truth = constant_truth(unit, expression)) {
    if (*truth) {
      return;
    }
    reject_false(unit, diagnostics, expression);
  }

  if (auto* call = cxx::ast_cast<cxx::CallExpressionAST>(
          unwrap_expression(expression))) {
    if (auto kind = helper_kind(unit, diagnostics, call)) {
      append_helper_predicate(unit, diagnostics, call, *kind,
                              implicit_subject_type, expression_policy,
                              predicates);
      return;
    }
  }

  const auto traits = unit.typeTraits();
  const bool relation =
      condition && !condition->symbol && is_relation_operator(condition->op);
  if (!relation) {
    if (auto* unary = cxx::ast_cast<cxx::UnaryExpressionAST>(
            unwrap_expression(expression));
        unary && !unary->symbol && unary->op == cxx::TokenKind::T_EXCLAIM) {
      if (auto value = predicate_value(unit, diagnostics, unary->expression,
                                       expression_policy);
          value && traits.is_integral(value->source->type)) {
        append_literal_predicate(LOOM_PREDICATE_EQ, std::move(*value), {0},
                                 predicates);
        return;
      }
    }
    if (auto value =
            predicate_value(unit, diagnostics, expression, expression_policy);
        value && traits.is_integral(value->source->type)) {
      append_literal_predicate(LOOM_PREDICATE_NE, std::move(*value), {0},
                               predicates);
      return;
    }
  }

  if (!condition) {
    diagnostics.reject(
        unit, expression,
        "predicate expressions require comparisons, predicate helpers, or "
        "conjunctions joined by &&");
  }
  auto kind = relation_kind(unit, diagnostics, condition);
  const bool floating =
      traits.is_floating_point(condition->leftExpression->type);
  if (!(floating &&
        traits.is_floating_point(condition->rightExpression->type)) &&
      !(traits.is_integral(condition->leftExpression->type) &&
        traits.is_integral(condition->rightExpression->type))) {
    diagnostics.reject(unit, condition,
                       "predicate comparisons require numeric scalar "
                       "operands");
  }
  auto representation =
      traits.integral_representation(condition->leftExpression->type);
  if (!floating && (!representation || representation->bits <= 0 ||
                    representation->bits > 64)) {
    diagnostics.reject(unit, condition,
                       "predicate integer carriers must be at most 64 bits");
  }
  auto left =
      predicate_operand(unit, diagnostics, condition->leftExpression,
                        condition->leftExpression->type, expression_policy);
  auto right =
      predicate_operand(unit, diagnostics, condition->rightExpression,
                        condition->leftExpression->type, expression_policy);
  if (std::holds_alternative<PredicateConstant>(left) &&
      std::holds_alternative<PredicateValue>(right)) {
    std::swap(left, right);
    kind = loom_predicate_swap_relation(kind);
  }
  auto* left_value = std::get_if<PredicateValue>(&left);
  auto* right_value = std::get_if<PredicateValue>(&right);
  if (!left_value) {
    reject_false(unit, diagnostics, expression);
  }
  if (right_value) {
    if (!floating && same_value(*left_value, *right_value)) {
      if (kind == LOOM_PREDICATE_EQ || kind == LOOM_PREDICATE_LE ||
          kind == LOOM_PREDICATE_GE) {
        return;
      }
      reject_false(unit, diagnostics, expression);
    }
    if (!floating && !representation->isSigned) {
      kind = unsigned_relation_kind(kind);
    }
    append_value_predicate(unit, kind, std::move(*left_value),
                           std::move(*right_value), predicates);
    return;
  }

  const auto& right_constant = std::get<PredicateConstant>(right);
  if (floating || representation->isSigned) {
    if (floating && left_value->source->type != left_value->converted->type &&
        is_exact_float_conversion(unit, left_value->source->type,
                                  left_value->converted->type)) {
      left_value->converted = left_value->source;
    }
    append_literal_predicate(kind, std::move(*left_value), right_constant,
                             predicates);
    return;
  }
  append_unsigned_constant_predicate(unit, diagnostics, expression, kind,
                                     std::move(*left_value), right_constant,
                                     representation->bits, predicates);
}

}  // namespace

bool predicate_accepts_source_type(cxx::TranslationUnit& unit,
                                   loom_predicate_kind_t kind,
                                   const cxx::Type* type) {
  const auto traits = unit.typeTraits();
  const bool is_address = address_source_type(unit, type).has_value();
  switch (kind) {
    case LOOM_PREDICATE_LT:
    case LOOM_PREDICATE_LE:
    case LOOM_PREDICATE_GT:
    case LOOM_PREDICATE_GE:
    case LOOM_PREDICATE_RANGE:
    case LOOM_PREDICATE_EQ:
    case LOOM_PREDICATE_NE:
      return is_address || traits.is_arithmetic(type) || traits.is_enum(type);
    case LOOM_PREDICATE_NOT_NAN:
    case LOOM_PREDICATE_NOT_INF:
    case LOOM_PREDICATE_FINITE:
      return traits.is_floating_point(type);
    default: {
      if (is_address) {
        return !loom_predicate_kind_is_unsigned_ordering(kind);
      }
      auto representation = traits.integral_representation(type);
      return representation && representation->bits > 0 &&
             representation->bits <= 64;
    }
  }
}

std::vector<ProjectedPredicate> project_predicates(
    cxx::TranslationUnit& unit, Diagnostics& diagnostics,
    cxx::ExpressionAST* expression, const cxx::Type* implicit_subject_type,
    PredicateExpressionPolicy expression_policy) {
  std::vector<ProjectedPredicate> predicates;
  collect_predicates(unit, diagnostics, expression, implicit_subject_type,
                     expression_policy, predicates);
  return predicates;
}

}  // namespace loom::cxx_import
