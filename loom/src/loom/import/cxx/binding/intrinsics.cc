// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/import/cxx/binding/intrinsics.h"

#include <cxx/ast.h>
#include <cxx/attributes.h>
#include <cxx/decl.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/types.h>

#include <array>
#include <type_traits>
#include <utility>
#include <vector>

#include "loom/import/cxx/binding/math.h"
#include "loom/import/cxx/source/attributes.h"
#include "loom/import/cxx/source/error.h"
#include "loom/import/cxx/source/locations.h"
#include "loom/import/cxx/symbol/names.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"

namespace loom::cxx_import {
namespace {

const cxx::Attribute* operation_attribute(const cxx::AttributeMap* attributes) {
  if (!attributes) {
    return nullptr;
  }
  for (const auto& attribute : *attributes) {
    if (attribute.attributeNamespace && attribute.name &&
        attribute.attributeNamespace->name() == "loom" &&
        attribute.name->name() == "op") {
      return &attribute;
    }
  }
  return nullptr;
}

std::span<const loom_value_id_t> flatten(
    std::span<const Value> arguments,
    std::array<loom_value_id_t, 8>& inline_values,
    std::vector<loom_value_id_t>& overflow) {
  size_t count = 0;
  for (auto argument : arguments) {
    count += argument.partition().component_count;
  }
  if (count <= inline_values.size()) {
    size_t index = 0;
    for (auto argument : arguments) {
      for (auto component : argument.components()) {
        inline_values[index++] = component;
      }
    }
    return {inline_values.data(), count};
  }
  overflow.reserve(count);
  for (auto argument : arguments) {
    argument.append_to(overflow);
  }
  return overflow;
}

}  // namespace

Intrinsics::Intrinsics(cxx::TranslationUnit& unit, Diagnostics& diagnostics,
                       Types& types, Scalars& scalars, Vectors& vectors,
                       Locations& locations, SymbolNames& names,
                       LaunchContracts& launches,
                       CommandPrograms& command_programs,
                       PipelineContracts& pipeline_contracts,
                       FunctionContracts& function_contracts,
                       loom_module_t* module)
    : unit_(unit),
      diagnostics_(diagnostics),
      types_(types),
      scalars_(scalars),
      vectors_(vectors),
      locations_(locations),
      names_(names),
      launches_(launches),
      command_programs_(command_programs),
      pipeline_contracts_(pipeline_contracts),
      function_contracts_(function_contracts),
      module_(module) {}

Intrinsics::~Intrinsics() = default;

void Intrinsics::declaration(cxx::FunctionSymbol* function,
                             cxx::List<cxx::AttributeSpecifierAST*>* attributes,
                             cxx::AST* owner) {
  bool found = false;
  visit_loom_attributes(
      unit_, attributes,
      [&](std::string_view name, cxx::AttributeAST* attribute) {
        if (name != "op") {
          return;
        }
        if (found) {
          diagnostics_.reject(unit_, owner,
                              "an intrinsic requires one operation binding and "
                              "no function body");
        }
        found = true;
        auto* clause = attribute->attributeArgumentClause;
        if (!clause || !clause->expressionList) {
          diagnostics_.reject(unit_, owner,
                              "loom::op requires a string operation name");
        }
        for (auto* argument : cxx::ListView{clause->expressionList}) {
          if (!cxx::ast_cast<cxx::StringLiteralExpressionAST>(argument)) {
            diagnostics_.reject(
                unit_, argument,
                "operation bindings accept only string arguments");
          }
        }
      });
  if (!found) {
    if (operation_attribute(function->attributes())) {
      diagnostics_.reject(unit_, owner,
                          "operation bindings require leading attributes on a "
                          "plain function declaration");
    }
    return;
  }
  auto* source = cxx::ast_cast<cxx::InitDeclaratorAST>(owner);
  auto* prototype =
      source ? cxx::getFunctionPrototype(source->declarator) : nullptr;
  auto reject_fastmath = [&](auto* list) {
    visit_loom_attributes(
        unit_, list, [&](std::string_view name, cxx::AttributeAST* attribute) {
          if (name == "fastmath") {
            diagnostics_.reject(
                unit_, attribute,
                "fastmath requires a translated function body; intrinsic "
                "permissions belong in loom::op");
          }
        });
  };
  reject_fastmath(attributes);
  reject_fastmath(prototype ? prototype->attributeList : nullptr);

  // Specifiers retain their own resolved arguments. A symbol's merged map
  // cannot distinguish conflicting source redeclarations.
  const cxx::Attribute* selected = nullptr;
  for (auto* specifier : cxx::ListView{attributes}) {
    if (auto* attribute = operation_attribute(specifier->attributes)) {
      selected = attribute;
      break;
    }
  }
  if (function->declaration()) {
    diagnostics_.reject(unit_, owner,
                        "an intrinsic requires one operation binding and no "
                        "function body");
  }
  auto operation = admit(function, *selected, owner);
  if (function->isTemplatePattern()) {
    TemplateBinding binding{selected, std::move(operation)};
    auto [entry, inserted] = template_bindings_.try_emplace(
        function->canonical(), std::move(binding));
    if (!inserted && *entry->second.attribute != *selected) {
      diagnostics_.reject(unit_, owner,
                          "conflicting intrinsic template redeclarations");
    }
    return;
  }
  auto binding = resolve(operation, function, *selected, owner);
  auto [entry, inserted] =
      bindings_.try_emplace(function->canonical(), std::move(binding));
  bool equivalent =
      inserted || std::visit(
                      [&](const auto& previous) {
                        using T = std::decay_t<decltype(previous)>;
                        auto* current = std::get_if<T>(&binding);
                        return current && previous.equivalent(*current);
                      },
                      entry->second);
  if (!equivalent) {
    diagnostics_.reject(unit_, owner, "conflicting intrinsic redeclarations");
  }
}

Intrinsics::Operation Intrinsics::admit(cxx::FunctionSymbol* function,
                                        const cxx::Attribute& attribute,
                                        cxx::AST* owner) {
  const auto& name = attribute.arguments[0]->name();
  OperationProjection projection;
  loom_op_kind_t kind;
  if (loom_context_lookup_op_by_name(module_->context, view(name), &kind)) {
    if (auto* scalar = loom_cxx_scalar_binding_for_op(kind)) {
      return resolve_scalar_operation(scalar, attribute, owner);
    }
    projection = project_registered_operation(kind);
  } else {
    projection = project_source_operation(name);
  }

  const bool pattern = function->isTemplatePattern();
  if (std::holds_alternative<std::monostate>(projection)) {
    diagnostics_.reject(
        unit_, owner,
        pattern ? "function template operation has no C++ projection"
                : "operation has no C++ projection");
  }
  if (auto* arithmetic =
          std::get_if<VectorArithmeticIntrinsic::Family>(&projection)) {
    return VectorArithmeticIntrinsic::admit(*arithmetic, unit_, diagnostics_,
                                            attribute, owner);
  }
  if (auto* shaped = std::get_if<ShapedIntrinsic::Member>(&projection)) {
    return ShapedIntrinsic::admit(*shaped, unit_, diagnostics_, attribute,
                                  owner);
  }
  if (auto* fixed = std::get_if<FixedOperation>(&projection)) {
    switch (*fixed) {
      case FixedOperation::Encoding:
        return EncodingIntrinsic::admit(unit_, diagnostics_, module_->context,
                                        function, attribute, owner);
      case FixedOperation::NumericConversion:
        NumericConversionIntrinsic::admit(unit_, diagnostics_, attribute,
                                          owner);
        return projection;
      case FixedOperation::TemplateApply: {
        // An explicit application names the family in a template argument.
        if (attribute.arguments.size() == 1) {
          return projection;
        }
        auto spelling = TemplateApplyIntrinsic::admit(unit_, diagnostics_,
                                                      attribute, owner);
        if (pattern) {
          diagnostics_.reject(unit_, owner,
                              "template.apply requires an ordinary function");
        }
        return intern_template_family(spelling, owner);
      }
      case FixedOperation::Target:
        if (pattern) {
          diagnostics_.reject(
              unit_, owner,
              "function template operation has no C++ projection");
        }
        return projection;
      case FixedOperation::SubgroupShuffle:
        return projection;
      default:
        break;
    }
  }
  // These families, like subgroup shuffle, bind selectors only when the
  // template arguments and the complete source signature are available.
  if (pattern && attribute.arguments.size() != 1 &&
      !std::holds_alternative<BufferIntrinsic::Operation>(projection) &&
      !std::holds_alternative<ChannelIntrinsic::Operation>(projection) &&
      !std::holds_alternative<FragmentIntrinsic::Operation>(projection) &&
      !std::holds_alternative<KernelCollectiveIntrinsic::Operation>(
          projection)) {
    diagnostics_.reject(unit_, owner,
                        "function template operation has no C++ projection");
  }
  return projection;
}

Intrinsics::Binding Intrinsics::resolve(const Operation& operation,
                                        cxx::FunctionSymbol* function,
                                        const cxx::Attribute& attribute,
                                        cxx::AST* owner) {
  auto* signature = cxx::type_cast<cxx::FunctionType>(function->type());
  if (auto* scalar = std::get_if<ScalarOperation>(&operation)) {
    return resolve_scalar(*scalar, signature, owner);
  }
  if (auto* arithmetic =
          std::get_if<VectorArithmeticIntrinsic::Operation>(&operation)) {
    return VectorArithmeticIntrinsic::resolve(*arithmetic, unit_, diagnostics_,
                                              types_, signature, owner);
  }
  if (auto* shaped = std::get_if<ShapedIntrinsic::Operation>(&operation)) {
    return ShapedIntrinsic::resolve(*shaped, unit_, diagnostics_, types_,
                                    function, owner);
  }
  if (auto* encoding = std::get_if<EncodingIntrinsic::Family>(&operation)) {
    return EncodingIntrinsic::resolve(*encoding, unit_, diagnostics_, types_,
                                      function, module_, owner);
  }
  if (auto* family = std::get_if<TemplateApplyIntrinsic::Family*>(&operation)) {
    return TemplateApplyIntrinsic::resolve(
        unit_, diagnostics_, types_, function_contracts_, function, *family,
        locations_.get(owner), owner);
  }

  const auto& projection = std::get<OperationProjection>(operation);
  if (auto* member = std::get_if<AddressIntrinsic::Operation>(&projection)) {
    return AddressIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                     function, attribute, owner);
  }
  if (auto* member = std::get_if<AsyncIntrinsic::Operation>(&projection)) {
    return AsyncIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                   function, attribute, owner);
  }
  if (auto* member = std::get_if<AtomicIntrinsic::Operation>(&projection)) {
    return AtomicIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                    function, attribute, owner);
  }
  if (auto* member = std::get_if<BufferIntrinsic::Operation>(&projection)) {
    return BufferIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                    function, attribute, owner);
  }
  if (auto* member = std::get_if<ChannelIntrinsic::Operation>(&projection)) {
    return ChannelIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                     function, attribute, owner);
  }
  if (auto* member = std::get_if<CheckIntrinsic::Operation>(&projection)) {
    return CheckIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                   launches_, function, attribute, owner);
  }
  if (auto* member =
          std::get_if<CommandParameterIntrinsic::Operation>(&projection)) {
    return CommandParameterIntrinsic::resolve(
        *member, unit_, diagnostics_, types_, function, attribute, owner);
  }
  if (auto* member = std::get_if<FragmentIntrinsic::Operation>(&projection)) {
    return FragmentIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                      function, attribute, module_, owner);
  }
  if (auto* member =
          std::get_if<KernelCollectiveIntrinsic::Operation>(&projection)) {
    return KernelCollectiveIntrinsic::resolve(
        *member, unit_, diagnostics_, types_, function, attribute, owner);
  }
  if (auto* member = std::get_if<ObjectIntrinsic::Operation>(&projection)) {
    return ObjectIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                    function, attribute, owner);
  }
  if (auto* member = std::get_if<RefinementIntrinsic::Carrier>(&projection)) {
    return RefinementIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                        function, attribute, owner);
  }
  if (auto* member =
          std::get_if<VectorMemoryIntrinsic::Operation>(&projection)) {
    return VectorMemoryIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                          function, attribute, owner);
  }
  if (auto* member = std::get_if<ViewIntrinsic::Operation>(&projection)) {
    return ViewIntrinsic::resolve(*member, unit_, diagnostics_, types_,
                                  function, attribute, owner);
  }
  switch (std::get<FixedOperation>(projection)) {
    case FixedOperation::Assembly:
      return AssemblyIntrinsic::resolve(unit_, diagnostics_, types_, function,
                                        attribute, owner);
    case FixedOperation::Barrier:
      return BarrierIntrinsic::resolve(unit_, diagnostics_, function, attribute,
                                       owner);
    case FixedOperation::CommandLaunch:
      return CommandLaunchIntrinsic::resolve(unit_, diagnostics_, types_,
                                             command_programs_, function,
                                             attribute, owner);
    case FixedOperation::Decode:
      return DecodeIntrinsic::resolve(unit_, diagnostics_, types_, signature,
                                      attribute, module_, owner);
    case FixedOperation::Fence:
      return FenceIntrinsic::resolve(unit_, diagnostics_, function, attribute,
                                     owner);
    case FixedOperation::KernelLaunch:
      return KernelLaunchIntrinsic::resolve(unit_, diagnostics_, types_,
                                            launches_, pipeline_contracts_,
                                            function, attribute, owner);
    case FixedOperation::NumericConversion:
      return NumericConversionIntrinsic::resolve(unit_, diagnostics_, types_,
                                                 function, owner);
    case FixedOperation::PipelineCompose:
      return PipelineComposeIntrinsic::resolve(unit_, diagnostics_, types_,
                                               pipeline_contracts_, function,
                                               attribute, owner);
    case FixedOperation::PipelineMemory:
      return PipelineMemoryIntrinsic::resolve(unit_, diagnostics_, types_,
                                              function, attribute, owner);
    case FixedOperation::SubgroupShuffle:
      return SubgroupShuffleIntrinsic::resolve(unit_, diagnostics_, types_,
                                               function, attribute, owner);
    case FixedOperation::Target:
      return TargetIntrinsic::resolve(unit_, diagnostics_, types_, function,
                                      attribute, owner);
    case FixedOperation::TemplateApply: {
      auto* family = TemplateApplyIntrinsic::resolve_family_argument(
          unit_, diagnostics_, function, owner);
      auto entry = bindings_.find(family->canonical());
      auto* application =
          entry != bindings_.end()
              ? std::get_if<TemplateApplyIntrinsic>(&entry->second)
              : nullptr;
      if (!application ||
          application->source_function() != family->canonical()) {
        diagnostics_.reject(
            unit_, owner,
            "template.apply family requires a LOOM_TEMPLATE_DECL declaration");
      }
      return application->bind_application(unit_, diagnostics_, types_,
                                           function, owner);
    }
    case FixedOperation::Encoding:
      // Admission retained the encoding family descriptor above.
      IREE_BUILTIN_UNREACHABLE();
  }
  IREE_BUILTIN_UNREACHABLE();
}

Intrinsics::ScalarOperation Intrinsics::resolve_scalar_operation(
    const loom_cxx_scalar_binding_t* scalar, const cxx::Attribute& attribute,
    cxx::AST* owner) {
  ScalarOperation result{scalar};
  for (size_t index = 1; index < attribute.arguments.size(); ++index) {
    const auto name = view(attribute.arguments[index]->name());
    if (scalar->preserve_flag &&
        iree_string_view_equal(name, IREE_SV("preserve"))) {
      result.flags |= scalar->preserve_flag;
      continue;
    }
    uint8_t flag;
    if (!scalar->has_fastmath || !loom_cxx_fastmath_flag_parse(name, &flag)) {
      diagnostics_.reject(unit_, owner,
                          "intrinsic has an unsupported math flag");
    }
    result.flags |= flag;
  }
  return result;
}

Intrinsics::ScalarBinding Intrinsics::resolve_scalar(
    ScalarOperation operation, const cxx::FunctionType* signature,
    cxx::AST* owner) {
  const auto& traits = unit_.typeTraits();
  const auto* return_type = types_.unqualified(signature->returnType());
  const RecordPartition* record = nullptr;
  if (operation.scalar->result_count > 1) {
    record = types_.record(return_type, owner);
    if (!record || record->members.size() != operation.scalar->result_count) {
      diagnostics_.reject(
          unit_, owner,
          "intrinsic result must be a record with one member per result");
    }
    for (const auto& member : record->members) {
      if (member.partition->kind != ValueKind::SSA) {
        diagnostics_.reject(unit_, owner,
                            "intrinsic result members must be scalar values");
      }
    }
  }
  if (signature->isVariadic() ||
      signature->parameterTypes().size() != operation.scalar->operand_count) {
    diagnostics_.reject(unit_, owner,
                        "intrinsic declaration has the wrong operand count");
  }
  const cxx::Type* variable_type = nullptr;
  auto check_field = [&](const cxx::Type* type, size_t index,
                         bool result_field) {
    type = types_.unqualified(type);
    if (operation.scalar->fixed_i32_mask & (1u << index)) {
      if (!traits.is_integral(type) || types_.is_unsigned(type) ||
          loom_type_element_type(types_.get(type, owner)) !=
              LOOM_SCALAR_TYPE_I32) {
        diagnostics_.reject(
            unit_, owner,
            "fixed i32 intrinsic fields must be signed 32-bit integers");
      }
      return;
    }
    if (operation.scalar->fixed_i1_mask & (1u << index)) {
      if (type->kind() != cxx::TypeKind::kBool) {
        diagnostics_.reject(unit_, owner,
                            "fixed i1 intrinsic fields must be boolean");
      }
      return;
    }
    if (variable_type && type != variable_type) {
      diagnostics_.reject(
          unit_, owner,
          result_field
              ? (record ? "intrinsic result members must share the primary "
                          "type"
                        : "intrinsic result must share the operands' type")
              : "intrinsic operands must have the result's type");
    }
    if (operation.scalar->category == LOOM_CXX_SCALAR_CATEGORY_INTEGER) {
      if (!traits.is_integral(type) || type->kind() == cxx::TypeKind::kBool) {
        diagnostics_.reject(
            unit_, owner,
            result_field
                ? "scalar intrinsic result must be a non-boolean integer"
                : "scalar intrinsic operands must be non-boolean integers");
      }
    } else if (!types_.is_float(type)) {
      diagnostics_.reject(
          unit_, owner,
          result_field
              ? "scalar intrinsic result must be _Float16, __bf16, float, or "
                "double"
              : "scalar intrinsic operands must be _Float16, __bf16, float, "
                "or double");
    }
    variable_type = type;
  };
  size_t index = operation.scalar->operand_count;
  if (record) {
    for (const auto& member : record->members) {
      check_field(member.type(), index++, true);
    }
  } else {
    check_field(return_type, index++, true);
  }
  index = 0;
  for (const auto* parameter : signature->parameterTypes()) {
    check_field(parameter, index++, false);
  }
  return {operation, types_.get(variable_type, owner),
          record ? static_cast<const Partition*>(record) : &kSSAPartition};
}

TemplateApplyIntrinsic::Family* Intrinsics::intern_template_family(
    std::string_view spelling, cxx::AST* owner) {
  auto [entry, inserted] = template_families_.try_emplace(spelling);
  if (inserted) {
    names_.reserve(spelling, owner);
    check(loom_module_intern_string(module_, view(spelling),
                                    &entry->second.name));
  }
  return &entry->second;
}

Intrinsics::Binding* Intrinsics::bind_math(cxx::FunctionSymbol* function,
                                           cxx::AST* owner) {
  const auto* operation = math_binding(unit_, diagnostics_, function, owner);
  if (!operation) {
    return nullptr;
  }
  const auto* signature = cxx::type_cast<cxx::FunctionType>(function->type());
  Binding binding =
      operation->result_form == MathResultForm::Scalar
          ? Binding(resolve_scalar(
                {loom_cxx_scalar_binding_for_op(operation->scalar)}, signature,
                owner))
          : Binding(MathOutputIntrinsic::resolve(operation->result_form, types_,
                                                 signature, owner));
  return &bindings_.try_emplace(function->canonical(), std::move(binding))
              .first->second;
}

Intrinsics::Binding* Intrinsics::concrete_binding(cxx::FunctionSymbol* function,
                                                  cxx::AST* owner) {
  auto entry = bindings_.find(function->canonical());
  if (entry != bindings_.end()) {
    return &entry->second;
  }
  if (function->builtinKind() != cxx::BuiltinFunctionKind::T_NONE) {
    return bind_math(function, owner);
  }
  if (!function->isSpecialization()) {
    return nullptr;
  }
  auto* primary =
      cxx::symbol_cast<cxx::FunctionSymbol>(function->primaryTemplateSymbol());
  auto pattern = primary ? template_bindings_.find(primary->canonical())
                         : template_bindings_.end();
  if (pattern == template_bindings_.end()) {
    return nullptr;
  }
  auto* attribute = operation_attribute(function->attributes());
  if (!attribute || *attribute != *pattern->second.attribute) {
    diagnostics_.reject(
        unit_, owner,
        "intrinsic specialization does not preserve its template binding");
  }
  auto binding =
      resolve(pattern->second.operation, function, *attribute, owner);
  auto inserted =
      bindings_.try_emplace(function->canonical(), std::move(binding));
  return &inserted.first->second;
}

Intrinsics::Binding* Intrinsics::lookup(cxx::FunctionSymbol* function,
                                        cxx::AST* owner) {
  if (auto* binding = concrete_binding(function, owner)) {
    return binding;
  }
  // A member-function template instantiated from within a class-template
  // specialization retains its semantic operation annotation, but CXX does
  // not classify that nested instance as a FunctionSymbol specialization.
  // Admit the source-only view element adapter from the retained concrete
  // declaration. All executable intrinsic families continue to require their
  // ordinary primary-template binding above.
  auto* attribute = operation_attribute(function->attributes());
  if (!attribute || attribute->arguments.size() != 1 ||
      attribute->arguments[0]->name() != kViewElementOperation) {
    return nullptr;
  }
  auto binding =
      ViewIntrinsic::resolve(ViewIntrinsic::Operation::Element, unit_,
                             diagnostics_, types_, function, *attribute, owner);
  return &bindings_.try_emplace(function->canonical(), std::move(binding))
              .first->second;
}

Intrinsics::TemplateFamily Intrinsics::bind_template_family(
    cxx::FunctionSymbol* function, cxx::AST* owner, loom_builder_t* builder) {
  auto* binding = concrete_binding(function, owner);
  auto* application =
      binding ? std::get_if<TemplateApplyIntrinsic>(binding) : nullptr;
  if (!application) {
    diagnostics_.reject(
        unit_, owner,
        "template definition family requires a LOOM_TEMPLATE_DECL declaration");
  }
  return {
      application->materialize(types_, owner, builder),
      application->source_function(),
  };
}

const CheckIntrinsic* Intrinsics::check_binding(cxx::FunctionSymbol* function,
                                                cxx::AST* owner) {
  auto* binding = lookup(function, owner);
  return binding ? std::get_if<CheckIntrinsic>(binding) : nullptr;
}

const KernelLaunchIntrinsic* Intrinsics::kernel_launch_binding(
    cxx::FunctionSymbol* function, cxx::AST* owner) {
  auto* binding = lookup(function, owner);
  return binding ? std::get_if<KernelLaunchIntrinsic>(binding) : nullptr;
}

const CommandLaunchIntrinsic* Intrinsics::command_launch_binding(
    cxx::FunctionSymbol* function, cxx::AST* owner) {
  auto* binding = lookup(function, owner);
  return binding ? std::get_if<CommandLaunchIntrinsic>(binding) : nullptr;
}

IntrinsicCallResult Intrinsics::call(const Binding& admitted,
                                     std::span<const Value> arguments,
                                     ValueArena& arena, Storage& storage,
                                     cxx::AST* owner, uint8_t math_flags,
                                     loom_builder_t* builder,
                                     loom_location_id_t location) {
  const auto* binding = &admitted;
  if (auto* decode = std::get_if<DecodeIntrinsic>(binding)) {
    return {decode->call(arguments, builder, location)};
  }
  if (auto* fragment = std::get_if<FragmentIntrinsic>(binding)) {
    return {fragment->call(arguments, builder, location)};
  }
  if (auto* encoding = std::get_if<EncodingIntrinsic>(binding)) {
    return {encoding->call(arguments, arena, builder, location)};
  }
  if (auto* buffer = std::get_if<BufferIntrinsic>(binding)) {
    return {buffer->call(arguments, arena, storage, owner)};
  }
  if (auto* channel = std::get_if<ChannelIntrinsic>(binding)) {
    return {channel->call(arguments, arena, builder, location)};
  }
  if (auto* object = std::get_if<ObjectIntrinsic>(binding)) {
    return {object->call(arguments, arena, builder, location)};
  }
  if (auto* refinement = std::get_if<RefinementIntrinsic>(binding)) {
    return {refinement->call(arguments, arena, builder, location)};
  }
  if (auto* view = std::get_if<ViewIntrinsic>(binding)) {
    if (view->is_element()) {
      diagnostics_.reject(
          unit_, owner,
          "view.element requires subscript syntax and an immediate lvalue "
          "use");
    }
    return {view->call(arguments, types_, arena, storage, owner, builder,
                       location)};
  }
  if (auto* memory = std::get_if<VectorMemoryIntrinsic>(binding)) {
    return {memory->call(arguments, arena, builder, location)};
  }
  if (auto* async = std::get_if<AsyncIntrinsic>(binding)) {
    return {async->call(arguments, arena, builder, location)};
  }
  if (auto* atomic = std::get_if<AtomicIntrinsic>(binding)) {
    return {atomic->call(arguments, storage, owner, builder, location)};
  }
  if (auto* fence = std::get_if<FenceIntrinsic>(binding)) {
    fence->call(builder, location);
    return {std::nullopt};
  }
  if (auto* collective = std::get_if<KernelCollectiveIntrinsic>(binding)) {
    return {collective->call(arguments, arena, builder, location)};
  }
  if (auto* shuffle = std::get_if<SubgroupShuffleIntrinsic>(binding)) {
    return {shuffle->call(arguments, arena, builder, location)};
  }
  if (auto* target = std::get_if<TargetIntrinsic>(binding)) {
    return {Value(target->call(builder, location))};
  }
  if (auto* index = std::get_if<AddressIntrinsic>(binding)) {
    return {index->call(arguments, arena, builder, location)};
  }
  if (auto* barrier = std::get_if<BarrierIntrinsic>(binding)) {
    barrier->call(builder, location);
    return {std::nullopt};
  }
  if (auto* application = std::get_if<TemplateApplyIntrinsic>(binding)) {
    return {
        application->call(arguments, types_, arena, owner, builder, location)};
  }
  if (auto* shaped = std::get_if<ShapedIntrinsic>(binding)) {
    return {shaped->call(arguments, arena, math_flags, builder, location)};
  }
  if (auto* arithmetic = std::get_if<VectorArithmeticIntrinsic>(binding)) {
    return {arithmetic->call(arguments, arena, math_flags, builder, location)};
  }
  if (auto* conversion = std::get_if<NumericConversionIntrinsic>(binding)) {
    return {conversion->call(arguments, arena, scalars_, vectors_, owner)};
  }
  if (auto* output = std::get_if<MathOutputIntrinsic>(binding)) {
    return {
        output->call(arguments, storage, math_flags, owner, builder, location)};
  }
  std::array<loom_value_id_t, 8> inline_values;
  std::vector<loom_value_id_t> overflow;
  auto flattened = flatten(arguments, inline_values, overflow);
  const auto& scalar = std::get<ScalarBinding>(admitted);
  const uint8_t flags =
      scalar.operation.flags |
      (scalar.operation.scalar->has_fastmath ? math_flags : 0);
  loom_op_t* op;
  check(scalar.operation.scalar->build(builder, flags, flattened.data(),
                                       scalar.type, location, &op));
  return {arena.capture(*scalar.result,
                        {loom_op_results(op), scalar.result->component_count})};
}

}  // namespace loom::cxx_import
