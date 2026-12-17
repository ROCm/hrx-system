// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/import/cxx/symbol/functions.h"

#include <cxx/ast.h>
#include <cxx/ast_interpreter.h>
#include <cxx/ast_rewriter.h>
#include <cxx/attributes.h>
#include <cxx/const_int.h>
#include <cxx/const_value.h>
#include <cxx/control.h>
#include <cxx/decl.h>
#include <cxx/external_name_encoder.h>
#include <cxx/literals.h>
#include <cxx/memory_layout.h>
#include <cxx/names.h>
#include <cxx/symbols.h>
#include <cxx/types.h>
#include <cxx/views/symbol_chain.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>

#include "loom/import/cxx/binding/command_programs.h"
#include "loom/import/cxx/binding/config.h"
#include "loom/import/cxx/binding/fastmath.h"
#include "loom/import/cxx/binding/function_contracts.h"
#include "loom/import/cxx/binding/intrinsics.h"
#include "loom/import/cxx/binding/launch.h"
#include "loom/import/cxx/binding/pipeline_contracts.h"
#include "loom/import/cxx/binding/target_definitions.h"
#include "loom/import/cxx/binding/template_definitions.h"
#include "loom/import/cxx/binding/template_inputs.h"
#include "loom/import/cxx/control/analysis.h"
#include "loom/import/cxx/control/call_fields.h"
#include "loom/import/cxx/source/attributes.h"
#include "loom/import/cxx/source/error.h"
#include "loom/import/cxx/source/expressions.h"
#include "loom/import/cxx/source/locations.h"
#include "loom/import/cxx/source/objects.h"
#include "loom/import/cxx/symbol/immutable_objects.h"
#include "loom/import/cxx/symbol/names.h"
#include "loom/import/cxx/symbol/source_signature.h"
#include "loom/import/cxx/value/signature.h"
#include "loom/import/cxx/value/types.h"
#include "loom/ir/module.h"
#include "loom/ops/check/ops.h"
#include "loom/ops/command/ops.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/pipeline/ops.h"
#include "loom/ops/template/ops.h"

namespace loom::cxx_import {
namespace {

struct AnalysisScratch {
  // Transient wide call-edge indexing reset only when another indexed edge
  // needs the shared block-pool storage.
  iree_arena_allocator_t arena;

  explicit AnalysisScratch(iree_arena_block_pool_t* block_pool) {
    iree_arena_initialize(block_pool, &arena);
  }
  ~AnalysisScratch() { iree_arena_deinitialize(&arena); }
};

// Storage groups and SSA groups both follow source component order. Advance
// once per storage group while emitting the remaining SSA inputs and outputs.
bool covered_by_storage(std::span<const ValueProjection>& remaining,
                        size_t offset) {
  while (!remaining.empty() &&
         remaining.front().component_offset +
                 remaining.front().partition->component_count <=
             offset) {
    remaining = remaining.subspan(1);
  }
  return !remaining.empty() && remaining.front().component_offset <= offset;
}

// One source-derived value or one already-projected native signature value.
// Native values are used only for compiler-selected reference-cell storage;
// every ordinary value continues through the canonical source type binder.
struct CallableSignatureEntry {
  // Source type to flatten and bind, or null for one exact native type.
  const cxx::Type* source_type;
  // Exact native type when |source_type| is null.
  loom_type_t native_type;
};

BoundSignature bind_callable_entries(
    Types& types, std::span<const CallableSignatureEntry> entries,
    cxx::AST* owner, loom_builder_t* builder,
    SignatureIdentityRequirement identities) {
  size_t component_count = 0;
  bool requires_binding = identities == SignatureIdentityRequirement::Required;
  for (const auto& entry : entries) {
    if (entry.source_type) {
      component_count +=
          types.partition(entry.source_type, owner).component_count;
      requires_binding |= types.requires_binding(entry.source_type, owner);
    } else {
      ++component_count;
    }
  }

  BoundSignature result;
  result.types.reserve(component_count);
  if (requires_binding) {
    result.identities.resize(component_count);
    check(loom_builder_reserve_values(builder, component_count,
                                      result.identities.data()));
  }
  size_t component_offset = 0;
  for (const auto& entry : entries) {
    if (!entry.source_type) {
      result.types.push_back(entry.native_type);
      ++component_offset;
      continue;
    }
    const size_t count =
        types.partition(entry.source_type, owner).component_count;
    if (requires_binding) {
      types.append_bound(
          entry.source_type, owner,
          std::span(result.identities).subspan(component_offset, count),
          result.type_storage, result.types);
    } else {
      types.append(entry.source_type, owner, result.types);
    }
    component_offset += count;
  }
  return result;
}

std::string_view private_operator_name(cxx::FunctionSymbol* function) {
  auto* operator_id = cxx::name_cast<cxx::OperatorId>(function->name());
  if (!operator_id) {
    return {};
  }
  const size_t operand_count =
      function->parameters().size() +
      (function->isImplicitObjectMemberFunction() ? 1u : 0u);
  switch (operator_id->op()) {
    case cxx::TokenKind::T_PLUS:
      return operand_count == 1 ? "operator_positive" : "operator_add";
    case cxx::TokenKind::T_MINUS:
      return operand_count == 1 ? "operator_negate" : "operator_subtract";
    case cxx::TokenKind::T_STAR:
      return operand_count == 1 ? "operator_dereference" : "operator_multiply";
    case cxx::TokenKind::T_AMP:
      return operand_count == 1 ? "operator_address" : "operator_bit_and";
    case cxx::TokenKind::T_PLUS_PLUS:
      return operand_count == 1 ? "operator_pre_increment"
                                : "operator_post_increment";
    case cxx::TokenKind::T_MINUS_MINUS:
      return operand_count == 1 ? "operator_pre_decrement"
                                : "operator_post_decrement";
    case cxx::TokenKind::T_SLASH:
      return "operator_divide";
    case cxx::TokenKind::T_PERCENT:
      return "operator_remainder";
    case cxx::TokenKind::T_CARET:
      return "operator_bit_xor";
    case cxx::TokenKind::T_BAR:
      return "operator_bit_or";
    case cxx::TokenKind::T_TILDE:
      return "operator_complement";
    case cxx::TokenKind::T_EXCLAIM:
      return "operator_not";
    case cxx::TokenKind::T_EQUAL:
      return "operator_assign";
    case cxx::TokenKind::T_LESS:
      return "operator_less";
    case cxx::TokenKind::T_GREATER:
      return "operator_greater";
    case cxx::TokenKind::T_PLUS_EQUAL:
      return "operator_add_assign";
    case cxx::TokenKind::T_MINUS_EQUAL:
      return "operator_subtract_assign";
    case cxx::TokenKind::T_STAR_EQUAL:
      return "operator_multiply_assign";
    case cxx::TokenKind::T_SLASH_EQUAL:
      return "operator_divide_assign";
    case cxx::TokenKind::T_PERCENT_EQUAL:
      return "operator_remainder_assign";
    case cxx::TokenKind::T_CARET_EQUAL:
      return "operator_bit_xor_assign";
    case cxx::TokenKind::T_AMP_EQUAL:
      return "operator_bit_and_assign";
    case cxx::TokenKind::T_BAR_EQUAL:
      return "operator_bit_or_assign";
    case cxx::TokenKind::T_LESS_LESS:
      return "operator_left_shift";
    case cxx::TokenKind::T_GREATER_GREATER:
      return "operator_right_shift";
    case cxx::TokenKind::T_GREATER_GREATER_EQUAL:
      return "operator_right_shift_assign";
    case cxx::TokenKind::T_LESS_LESS_EQUAL:
      return "operator_left_shift_assign";
    case cxx::TokenKind::T_EQUAL_EQUAL:
      return "operator_equal";
    case cxx::TokenKind::T_EXCLAIM_EQUAL:
      return "operator_not_equal";
    case cxx::TokenKind::T_LESS_EQUAL:
      return "operator_less_equal";
    case cxx::TokenKind::T_GREATER_EQUAL:
      return "operator_greater_equal";
    case cxx::TokenKind::T_LESS_EQUAL_GREATER:
      return "operator_compare";
    case cxx::TokenKind::T_AMP_AMP:
      return "operator_logical_and";
    case cxx::TokenKind::T_BAR_BAR:
      return "operator_logical_or";
    case cxx::TokenKind::T_COMMA:
      return "operator_comma";
    case cxx::TokenKind::T_MINUS_GREATER_STAR:
      return "operator_member_pointer";
    case cxx::TokenKind::T_MINUS_GREATER:
      return "operator_arrow";
    case cxx::TokenKind::T_LPAREN:
      return "operator_call";
    case cxx::TokenKind::T_LBRACKET:
      return "operator_subscript";
    case cxx::TokenKind::T_NEW:
      return "operator_new";
    case cxx::TokenKind::T_NEW_ARRAY:
      return "operator_new_array";
    case cxx::TokenKind::T_DELETE:
      return "operator_delete";
    case cxx::TokenKind::T_DELETE_ARRAY:
      return "operator_delete_array";
    case cxx::TokenKind::T_CO_AWAIT:
      return "operator_co_await";
    default:
      return {};
  }
}

loom_inline_policy_t source_inline_policy(cxx::FunctionSymbol* function) {
  if (annotated(function, "noinline")) {
    return LOOM_INLINE_POLICY_NOINLINE;
  }
  if (annotated(function, "inline")) {
    return LOOM_INLINE_POLICY_INLINE;
  }
  return LOOM_INLINE_POLICY_UNSPECIFIED;
}

bool requires_inline_expansion(cxx::FunctionSymbol* function) {
  // Special members are intermediate callables over importer-owned receiver
  // ABIs. Their call boundaries must be consumed before executable lowering.
  return function->isConstructor() || function->isDestructor();
}

uint8_t source_temperature(cxx::FunctionSymbol* function) {
  if (annotated(function, "hot")) {
    return LOOM_FUNC_TEMPERATURE_HOT;
  }
  if (annotated(function, "cold")) {
    return LOOM_FUNC_TEMPERATURE_COLD;
  }
  return 0;
}

bool has_source_visibility(cxx::FunctionSymbol* function,
                           std::string_view visibility) {
  const auto* attribute = semantic_attribute(function, "gnu", "visibility");
  return attribute && attribute->arguments.size() == 1 &&
         attribute->arguments.front()->name() == visibility;
}

}  // namespace

Functions::Functions(cxx::TranslationUnit& unit, Diagnostics& diagnostics,
                     loom_module_t* module, ImmutableObjects& immutable_objects,
                     Intrinsics& intrinsics, LaunchContracts& launches,
                     CommandPrograms& command_programs,
                     PipelineContracts& pipeline_contracts, Configs& configs,
                     FastMathContracts& fastmath,
                     FunctionContracts& function_contracts,
                     TargetDefinitions& target_definitions,
                     TemplateDefinitions& template_definitions,
                     SymbolNames& names)
    : unit_(unit),
      diagnostics_(diagnostics),
      module_(module),
      immutable_objects_(immutable_objects),
      intrinsics_(intrinsics),
      launches_(launches),
      command_programs_(command_programs),
      pipeline_contracts_(pipeline_contracts),
      configs_(configs),
      fastmath_(fastmath),
      function_contracts_(function_contracts),
      imports_(unit, diagnostics),
      target_definitions_(target_definitions),
      template_definitions_(template_definitions),
      names_(names),
      parameter_contracts_(unit, diagnostics) {}

Functions::~Functions() = default;

bool Functions::is_command_program(cxx::FunctionSymbol* function) const {
  return command_programs_.contains(function);
}

const StagedSignatureProjection& Functions::command_program(
    cxx::FunctionSymbol* function, Types& types, cxx::AST* owner) {
  return command_programs_.project(function, types, owner);
}

void Functions::select(std::span<const iree_string_view_t> roots,
                       Types& types) {
  auto* root = cxx::ast_cast<cxx::TranslationUnitAST>(unit_.ast());
  if (!root) {
    diagnostics_.reject(unit_, unit_.ast(),
                        "expected an ordinary translation unit");
  }
  std::vector<cxx::FunctionSymbol*> definitions;
  collect(root->declarationList, DeclarationScope::Namespace, definitions);
  for (const auto& object : imports_.objects()) {
    types.declare_object_import(
        object.source, object.binding.module, *object.binding.symbol,
        names_.unique(cxx::to_string(object.source->name())));
  }
  for (const auto& declaration : intrinsic_declarations_) {
    intrinsics_.declaration(declaration.function, declaration.attributes,
                            declaration.owner);
  }
  intrinsic_declarations_.clear();
  command_programs_.finish();
  pipeline_contracts_.finish();
  loom_builder_t builder;
  loom_builder_initialize(module_, &module_->arena, loom_module_block(module_),
                          &builder);
  target_definitions_.build(&builder);
  configs_.build(&builder);
  for (const auto& [function, source] : check_cases_) {
    if (!definition(function)) {
      diagnostics_.reject(unit_, source, "check cases require a definition");
    }
  }
  for (const auto& [function, scenario] : check_scenarios_) {
    if (!definition(function)) {
      diagnostics_.reject(unit_, scenario.source,
                          "check scenarios require a definition");
    }
  }
  for (const auto& benchmark : benchmarks_) {
    if (!is_check_record(benchmark.record_function)) {
      diagnostics_.reject(unit_, benchmark.source,
                          "check benchmark must reference a check record");
    }
  }
  const bool kernel_ref_roots = options_ && options_->kernel_ref_count;
  if (kernel_ref_roots) {
    // Export the kernels named by the kernel_ref specializations the host
    // code references. Source roots below add to them; a source root that
    // names one of these kernels keeps its kernel_ref export name.
    for (auto* kernel : kernel_ref_kernels(
             std::span(options_->kernel_refs, options_->kernel_ref_count),
             root)) {
      exported_.insert(kernel);
      declare(kernel);
    }
  }
  if (!roots.empty()) {
    std::unordered_map<std::string, std::vector<cxx::FunctionSymbol*>>
        candidates;
    for (auto* symbol : definitions) {
      if (template_definitions_.lookup(symbol)) {
        continue;
      }
      candidates[qualified_name(symbol)].push_back(symbol);
    }
    for (size_t i = 0; i < roots.size(); ++i) {
      auto spelling = cxx_import::string(roots[i]);
      auto found = candidates.find(spelling);
      if (found == candidates.end()) {
        diagnostics_.reject(unit_, root,
                            "root has no concrete definition: " + spelling);
      }
      if (found->second.size() != 1) {
        diagnostics_.reject(unit_, found->second.front()->declaration(),
                            "ambiguous root: " + spelling);
      }
      auto* selected = found->second.front();
      exported_.insert(selected);
      declare(selected);
    }
  } else if (!kernel_ref_roots) {
    for (auto* symbol : definitions) {
      if (launches_.is_configuration(symbol) ||
          template_definitions_.lookup(symbol) ||
          symbol->isImplicitObjectMemberFunction()) {
        continue;
      }
      bool visible = !symbol->isStatic();
      if (symbol->hasHiddenVisibility() ||
          has_source_visibility(symbol, "hidden")) {
        visible = false;
      }
      for (auto* owner : symbol->enclosingSymbols()) {
        if (auto* space = cxx::symbol_cast<cxx::NamespaceSymbol>(owner)) {
          if (space->parent() && !space->name()) {
            visible = false;
          }
        }
      }
      if (visible || is_check_record(symbol)) {
        exported_.insert(symbol);
        declare(symbol);
      }
    }
  }
  for (const auto& root : retained_roots_) {
    if (!template_definitions_.lookup(root.function)) {
      declare(root.function, root.source);
    }
  }
  for (const auto& provider : template_definitions_.providers()) {
    auto* source =
        provider.family_source ? provider.family_source : provider.source;
    if (!provider.family) {
      diagnostics_.reject(unit_, source,
                          "template priority requires a template definition");
    }
    if (is_kernel_function(provider.function) ||
        annotated(provider.function, "op") ||
        annotated(provider.function, "check_case") ||
        annotated(provider.function, "check_scenario") ||
        annotated(provider.function, "check_benchmark") ||
        launches_.is_configuration(provider.function)) {
      diagnostics_.reject(
          unit_, source,
          "template definitions require ordinary source functions");
    }
    auto* body = definition(provider.function);
    if (!body || !body->declaration()) {
      diagnostics_.reject(unit_, source,
                          "template definitions require a function body");
    }
    retain({body->canonical(), ImplicitObjectABI::None}, source);
  }
  // A check record can only be selected as a root, never reached through a
  // call. Reserve its public benchmark names before discovering private
  // helpers.
  for (const auto& benchmark : benchmarks_) {
    if (callees_.contains({benchmark.record_function->canonical(),
                           ImplicitObjectABI::None})) {
      exported_.insert(benchmark.function);
      create_symbol({benchmark.function->canonical(), ImplicitObjectABI::None},
                    benchmark.source);
    }
  }
}

ControlFlow* Functions::prepare_callee_analysis(
    const DirectCall& call, Types& types,
    std::vector<AnalyzedFunction>& functions,
    std::vector<AnalyzedCall>& calls) {
  auto* function = call.function;
  if (!function || is_kernel_function(function) ||
      command_programs_.contains(function) ||
      pipeline_contracts_.contains(function) ||
      launches_.is_configuration(function) || is_check_record(function) ||
      annotated(function, "check_benchmark")) {
    return nullptr;
  }
  if (const auto* binding = intrinsics_.lookup(function, call.source)) {
    // Intrinsic admission already resolved the selected source functions.
    // Their bodies are separate invocations, not ordinary caller/callee
    // edges with a shared source argument representation.
    if (const auto* launch = std::get_if<KernelLaunchIntrinsic>(binding)) {
      prepare_analysis(launch->kernel, types, functions, calls);
    } else if (const auto* command =
                   std::get_if<CommandLaunchIntrinsic>(binding)) {
      prepare_analysis(command->program, types, functions, calls);
    } else if (const auto* compose =
                   std::get_if<PipelineComposeIntrinsic>(binding)) {
      prepare_analysis(compose->pipeline, types, functions, calls);
    } else if (const auto* check = std::get_if<CheckIntrinsic>(binding)) {
      if (check->subject) {
        prepare_analysis(check->subject, types, functions, calls);
      }
      if (check->oracle) {
        prepare_analysis(check->oracle, types, functions, calls);
      }
    }
    return nullptr;
  }
  if (definition(function)) {
    prepare_analysis(function, types, functions, calls);
    return mutable_control_flow(function);
  }
  if (!imports_.lookup(function) &&
      !explicit_names_.contains(function->canonical())) {
    intrinsics_.bind_math(function, call.source);
  }
  return nullptr;
}

// Returns the kernel whose address is the leading template argument, if any.
static cxx::FunctionSymbol* leading_kernel_argument(
    std::span<const cxx::TemplateArgument> arguments) {
  if (arguments.empty()) {
    return nullptr;
  }
  auto selected = cxx::template_argument_value(arguments[0]);
  auto* address =
      selected ? std::get_if<std::shared_ptr<cxx::ConstAddress>>(&*selected)
               : nullptr;
  auto* kernel =
      address && *address
          ? cxx::symbol_cast<cxx::FunctionSymbol>((*address)->symbol())
          : nullptr;
  return kernel && annotated(kernel, "kernel") ? kernel : nullptr;
}

// Returns the kernel K named by a specialization of a [[loom::kernel_ref]]
// variable template, such as a driver's ref<&K>.
static cxx::FunctionSymbol* referenced_kernel(cxx::VariableSymbol* variable) {
  if (!variable || !variable->isSpecialization()) {
    return nullptr;
  }
  if (!annotated(variable, "kernel_ref") &&
      !annotated(variable->primaryTemplateSymbol(), "kernel_ref")) {
    return nullptr;
  }
  return leading_kernel_argument(variable->templateArguments());
}

std::string Functions::kernel_root_export_name(cxx::FunctionSymbol* kernel) {
  if (!kernel_roots_.contains(kernel->canonical())) {
    return {};
  }
  if (auto found = explicit_names_.find(kernel->canonical());
      found != explicit_names_.end()) {
    return std::string(found->second);
  }
  cxx::ExternalNameEncoder encoder(&unit_);
  return encoder.encode(kernel->canonical());
}

void Functions::record_kernel_descriptor(cxx::FunctionSymbol* function,
                                         Types& types, cxx::AST* source) {
  // Leaves follow the kernel ABI argument order: one leaf per by-value scalar
  // or vector and one per pointer, which Loom passes as a buffer binding.
  // Source offsets and sizes are C object facts of the host parameter object.
  // Where each argument lives in the native argument segment is decided by
  // target lowering, not here.
  auto* layout = unit_.control()->memoryLayout();
  auto parameters = function->parameters();
  KernelDescriptor descriptor;
  descriptor.export_name = kernel_root_export_name(function);
  descriptor.workgroup_size =
      launches_.exact_workgroup_size(function).value_or(
          std::array<uint32_t, 3>{0, 0, 0});
  descriptor.parameter_count = static_cast<uint32_t>(parameters.size());
  for (size_t i = 0; i < parameters.size(); ++i) {
    for (const auto& leaf :
         types.kernel_leaves(types.unqualified(parameters[i]->type()), source)) {
      switch (leaf.component) {
        case KernelComponent::PointerRoot:
          descriptor.leaves.push_back({static_cast<uint32_t>(i), 1,
                                       leaf.byte_offset,
                                       static_cast<uint64_t>(
                                           layout->sizeOfPointer())});
          break;
        case KernelComponent::PointerOffset:
          break;
        case KernelComponent::Value:
          // A component that flattens to several arguments reports one leaf
          // per argument, each naming the same host subobject; whether such
          // an argument can be packed from host bytes is the driver's call.
          descriptor.leaves.push_back({static_cast<uint32_t>(i), 0,
                                       leaf.byte_offset,
                                       static_cast<uint64_t>(
                                           layout->sizeOf(leaf.type).value_or(
                                               0))});
          break;
      }
    }
  }
  kernel_descriptors_[function->canonical()] = std::move(descriptor);
}

std::vector<KernelLaunch> Functions::kernel_launches() {
  std::vector<KernelLaunch> launches;
  std::unordered_set<std::string> seen;
  for (const auto& reference : kernel_references_) {
    cxx::ExternalNameEncoder encoder(&unit_);
    std::string symbol = encoder.encode(reference.variable);
    if (!seen.insert(symbol).second) {
      continue;
    }
    KernelLaunch launch;
    launch.symbol = std::move(symbol);
    auto found = kernel_descriptors_.find(reference.kernel);
    if (found == kernel_descriptors_.end()) {
      launch.export_name = kernel_root_export_name(reference.kernel);
    } else {
      const KernelDescriptor& descriptor = found->second;
      launch.available = true;
      launch.export_name = descriptor.export_name;
      launch.workgroup_size = descriptor.workgroup_size;
      launch.parameter_count = descriptor.parameter_count;
      launch.leaves = descriptor.leaves;
    }
    launches.push_back(std::move(launch));
  }
  return launches;
}

namespace {

// Collects the [[loom::kernel_ref]] variable templates declared at namespace
// scope.
void collect_kernel_ref_templates(
    cxx::ScopeSymbol* scope, std::vector<cxx::VariableSymbol*>& templates) {
  for (auto* member : scope->members()) {
    if (auto* space = cxx::symbol_cast<cxx::NamespaceSymbol>(member)) {
      collect_kernel_ref_templates(space, templates);
    } else if (auto* variable = cxx::symbol_cast<cxx::VariableSymbol>(member);
               variable && variable->isTemplatePattern() &&
               annotated(variable, "kernel_ref")) {
      templates.push_back(variable);
    }
  }
}

}  // namespace

std::vector<cxx::FunctionSymbol*> Functions::kernel_ref_kernels(
    std::span<const iree_string_view_t> names, cxx::AST* owner) {
  std::vector<cxx::VariableSymbol*> templates;
  collect_kernel_ref_templates(unit_.globalScope(), templates);
  // The host code's references are the specializations frontend semantic
  // analysis already instantiated; nothing here instantiates or walks a body.
  // Only specializations that name a kernel are indexed: a template pattern
  // also records specializations with dependent arguments.
  std::unordered_map<std::string, cxx::VariableSymbol*> specializations;
  std::unordered_set<std::string> other_names;
  for (auto* primary : templates) {
    for (const auto& entry : primary->specializations()) {
      auto* variable = cxx::symbol_cast<cxx::VariableSymbol>(entry.symbol);
      if (!variable) {
        continue;
      }
      // An encoder keeps its substitution table across encode() calls, so
      // each name needs its own.
      auto name = cxx::ExternalNameEncoder(&unit_).encode(variable);
      if (referenced_kernel(variable)) {
        specializations.emplace(std::move(name), variable);
      } else {
        other_names.insert(std::move(name));
      }
    }
  }
  std::vector<cxx::FunctionSymbol*> kernels;
  std::unordered_set<std::string> seen;
  for (auto name : names) {
    auto spelling = string(name);
    if (!seen.insert(spelling).second) {
      continue;
    }
    auto found = specializations.find(spelling);
    if (found == specializations.end()) {
      diagnostics_.reject(
          unit_, owner,
          (other_names.contains(spelling)
               ? "kernel_ref root names no kernel: "
               : "kernel_ref root names no specialization in the unit (" +
                     std::to_string(specializations.size()) +
                     " name kernels): ") +
              spelling);
    }
    auto* kernel = referenced_kernel(found->second)->canonical();
    kernel_references_.push_back({found->second->canonical(), kernel});
    if (kernel_roots_.insert(kernel).second) {
      kernels.push_back(kernel);
    }
  }
  return kernels;
}

void Functions::prepare_analysis(cxx::FunctionSymbol* function, Types& types,
                                 std::vector<AnalyzedFunction>& functions,
                                 std::vector<AnalyzedCall>& calls) {
  auto* canonical = function->canonical();
  if (control_flows_.contains(canonical)) {
    return;
  }
  auto* concrete = definition(function);
  if (!concrete || !concrete->declaration()) {
    return;
  }
  cxx::ASTRewriter::requireFunctionDefinition(&unit_, concrete);
  if (concrete->hasPendingBody()) {
    cxx::ASTRewriter::completePendingBodyFor(&unit_, concrete);
    diagnostics_.finish();
  }
  auto* definition_ast = concrete->declaration();
  // The closure's call operator is synthesized inside an expression, outside
  // the declaration lists visited by collect(). Admit its authored attributes
  // at the same boundary as a member definition, before analyzing its body.
  if (auto* record = cxx::symbol_cast<cxx::ClassSymbol>(concrete->parent());
      record && record->isClosureType()) {
    auto* prototype = cxx::getFunctionPrototype(definition_ast->declarator);
    if (definition_ast->attributeList ||
        (prototype && prototype->attributeList)) {
      admit_declaration(concrete, definition_ast->attributeList, definition_ast,
                        DeclarationScope::Nested);
    }
  }
  auto* body = cxx::ast_cast<cxx::CompoundStatementFunctionBodyAST>(
      definition_ast->functionBody);
  const bool defaulted_destructor =
      concrete->isDestructor() &&
      cxx::ast_cast<cxx::DefaultFunctionBodyAST>(definition_ast->functionBody);
  if (!body && !defaulted_destructor) {
    return;
  }
  auto analysis =
      std::make_unique<ControlFlow>(unit_, diagnostics_, types, imports_,
                                    body ? body->statement : nullptr, concrete);
  if (exported_.contains(concrete) || template_definitions_.lookup(concrete)) {
    analysis->require_pointer_result_storage();
  }
  auto* retained = analysis.get();
  control_flows_.emplace(canonical, std::move(analysis));
  functions.emplace_back(canonical, retained);
  for (const auto& call : retained->calls()) {
    if (auto* callee = prepare_callee_analysis(call, types, functions, calls)) {
      calls.push_back({retained, &call, callee});
      continue;
    }
    // Only an analyzed source body proves that an indirect argument remains
    // unchanged. Intrinsics and external calls keep their conservative ABI.
    retained->record_memory_write();
  }
}

void Functions::analyze(Types& types) {
  std::vector<AnalyzedFunction> analyzed_functions;
  std::vector<AnalyzedCall> analyzed_calls;
  for (const auto& instance : pending_) {
    prepare_analysis(instance.symbol, types, analyzed_functions,
                     analyzed_calls);
  }

  // Constructor receiver storage is a local fact but must be selected before
  // call propagation maps its identity demand back to callers.
  for (const auto& analyzed : analyzed_functions) {
    analyzed.second->select_constructor_receiver_storage();
  }

  std::unordered_map<ControlFlow*, std::vector<size_t>> incident_calls;
  std::deque<size_t> pending_calls;
  std::vector<bool> queued(analyzed_calls.size(), true);
  for (size_t index = 0; index < analyzed_calls.size(); ++index) {
    const auto& edge = analyzed_calls[index];
    incident_calls[edge.caller].push_back(index);
    if (edge.callee != edge.caller) {
      incident_calls[edge.callee].push_back(index);
    }
    pending_calls.push_back(index);
  }
  auto enqueue_incident = [&](ControlFlow* function) {
    auto found = incident_calls.find(function);
    if (found == incident_calls.end()) {
      return;
    }
    for (size_t index : found->second) {
      if (!queued[index]) {
        queued[index] = true;
        pending_calls.push_back(index);
      }
    }
  };
  AnalysisScratch scratch(module_->arena.block_pool);
  auto propagate_calls = [&] {
    while (!pending_calls.empty()) {
      const size_t index = pending_calls.front();
      pending_calls.pop_front();
      queued[index] = false;
      const auto& edge = analyzed_calls[index];
      auto changed =
          edge.caller->propagate_call(*edge.call, *edge.callee, &scratch.arena);
      if (changed.caller_changed) {
        enqueue_incident(edge.caller);
      }
      if (changed.callee_changed) {
        enqueue_incident(edge.callee);
      }
    }
  };
  propagate_calls();

  // A reference capture can transport its current value only after every call
  // edge has published writes and identity demand. Selecting storage for one
  // candidate may itself add an address requirement that propagates to another
  // caller, so alternate the sparse capture edges with the existing call
  // worklist until both are stable.
  for (;;) {
    bool changed = false;
    for (const auto& analyzed : analyzed_functions) {
      auto* analysis = analyzed.second;
      bool changed_members = analysis->resolve_member_constructions();
      if (analysis->resolve_reference_captures() || changed_members) {
        changed = true;
        enqueue_incident(analysis);
      }
    }
    if (!changed) {
      break;
    }
    propagate_calls();
  }
  auto needs_complete_reference_inputs = [&](cxx::FunctionSymbol* function,
                                             const ControlFlow& analysis) {
    auto* signature = cxx::type_cast<cxx::FunctionType>(function->type());
    return (unit_.typeTraits().is_reference(signature->returnType()) ||
            !analysis.projected_reference_return_origins(true).empty()) &&
           !analysis.selects_whole_parameters();
  };
  for (const auto& [canonical, analysis] : analyzed_functions) {
    auto* function = definition(canonical);
    const bool whole = exported_.contains(function) ||
                       function_contracts_.has_predicates(function) ||
                       template_definitions_.lookup(function) ||
                       needs_complete_reference_inputs(function, *analysis);
    const bool receiver_storage = receiver_requires_storage(function);
    analysis->configure_receiver(
        receiver_storage ? Construction::ParameterMode::Storage
        : whole          ? Construction::ParameterMode::Value
                         : Construction::ParameterMode::Projected);
    for (auto* parameter : function->parameters()) {
      const bool reference = unit_.typeTraits().is_reference(parameter->type());
      auto* borrowed_object_type =
          analysis->borrowed_pointer_object_type(parameter);
      // Top-level cv qualifies this body's parameter object. Owned subobject
      // qualification also constrains transport across the call boundary.
      if (!reference && unit_.typeTraits().is_class(parameter->type()) &&
          analysis->addressed(parameter) &&
          (!exported_.contains(function) ||
           unit_.typeTraits().is_non_trivial_for_calls(parameter->type()) ||
           types.has_volatile_subobject(
               types.unqualified(parameter->type())))) {
        analysis->configure_parameter(parameter,
                                      Construction::ParameterMode::Storage);
        continue;
      }
      if (!reference && !borrowed_object_type) {
        continue;
      }
      const bool storage =
          borrowed_object_type
              ? whole || analysis->borrowed_pointer_requires_storage(parameter)
              : analysis->reference_requires_storage(parameter) ||
                    unit_.typeTraits().is_volatile(
                        unit_.typeTraits().remove_reference(
                            parameter->type())) ||
                    unit_.typeTraits().is_array(
                        unit_.typeTraits().remove_reference(parameter->type()));
      analysis->configure_parameter(
          parameter, storage ? Construction::ParameterMode::Storage
                     : whole ? Construction::ParameterMode::Value
                             : Construction::ParameterMode::Projected);
    }
  }
  check(resolve_call_fields(control_flows_, analyzed_calls,
                            module_->arena.block_pool));
  indirect_parameters_.clear();
  storage_results_.clear();
  receiver_projections_.clear();
  for (const auto& [canonical, analysis] : analyzed_functions) {
    analysis->publish_reference_snapshots(types);
    analysis->finalize_callable_effects();
    auto* function = definition(canonical);
    if (!function) {
      continue;
    }
    std::vector<IndirectParameter> indirect_parameters;
    auto parameters = function->parameters();
    auto* signature = cxx::type_cast<cxx::FunctionType>(function->type());
    const bool fixed_signature = exported_.contains(function) ||
                                 function_contracts_.has_predicates(function) ||
                                 template_definitions_.lookup(function);
    const bool whole =
        fixed_signature || needs_complete_reference_inputs(function, *analysis);
    for (size_t ordinal = 0; ordinal < parameters.size(); ++ordinal) {
      auto* parameter = parameters[ordinal];
      if (unit_.typeTraits().is_class(parameter->type()) &&
          analysis->addressed(parameter) &&
          (!exported_.contains(function) ||
           unit_.typeTraits().is_non_trivial_for_calls(parameter->type()) ||
           types.has_volatile_subobject(
               types.unqualified(parameter->type())))) {
        // Reference-only objects retain their by-value callable ABI and gain
        // frame-local semantic cells on entry. They have no valid byte-storage
        // representation to pass by pointer.
        const auto abi =
            types.reference_storage(parameter->type(), function->declaration())
                ? IndirectParameterABI::Value
                : IndirectParameterABI::Storage;
        indirect_parameters.push_back({
            .ordinal = ordinal,
            .object_type = parameter->type(),
            .borrowed_pointer = false,
            .abi = abi,
            .mutable_access = false,
            .owned = true,
        });
        continue;
      }
      const bool source_reference =
          unit_.typeTraits().is_reference(parameter->type());
      auto* borrowed_object_type =
          analysis->borrowed_pointer_object_type(parameter);
      if (!source_reference &&
          (!borrowed_object_type || whole ||
           analysis->borrowed_pointer_requires_storage(parameter))) {
        continue;
      }
      auto* object_type =
          source_reference
              ? unit_.typeTraits().remove_reference(parameter->type())
              : borrowed_object_type;
      const bool source_storage =
          source_reference &&
          (analysis->reference_requires_storage(parameter) ||
           unit_.typeTraits().is_volatile(object_type) ||
           unit_.typeTraits().is_array(object_type));
      const auto abi =
          !source_storage ? IndirectParameterABI::Value
          : types.reference_storage(object_type, function->declaration())
              ? IndirectParameterABI::ReferenceStorage
              : IndirectParameterABI::Storage;
      indirect_parameters.push_back(
          {ordinal, object_type, !source_reference, abi,
           analysis->indirect_parameter_written(parameter)});
      auto& indirect_parameter = indirect_parameters.back();
      if (indirect_parameter.abi != IndirectParameterABI::Value) {
        continue;
      }
      const auto groups = types.projections(types.unqualified(object_type),
                                            function->declaration());
      auto input = [&](const auto& group) {
        return whole || analysis->parameter_input(parameter, group);
      };
      auto output = [&](const auto& group) {
        return (indirect_parameter.mutable_access &&
                (whole || analysis->parameter_output(parameter, group))) ||
               (group.carries_owner && input(group));
      };
      const auto members = analysis->storage_members(parameter);
      if (!members.empty() && fixed_signature) {
        diagnostics_.reject(
            unit_, function->declaration(),
            "borrowing members through this reference requires a private "
            "ordinary helper; "
            "a by-value record parameter can own its member storage on entry");
      }
      const bool transfers_ownership =
          std::ranges::any_of(groups, [&](const auto& group) {
            return group.carries_owner && input(group);
          });
      const bool complete = std::ranges::all_of(groups, [&](const auto& group) {
        return input(group) &&
               (!indirect_parameter.mutable_access || output(group));
      });
      if ((whole || complete) && !transfers_ownership && members.empty()) {
        continue;
      }
      auto projection = std::make_unique<ParameterProjection>();
      projection->storage = members;
      projection->input_component_count =
          members.size() * kPointerPartition.component_count;
      auto remaining = members;
      for (const auto& group : groups) {
        if (covered_by_storage(remaining, group.component_offset)) {
          continue;
        }
        if (input(group)) {
          projection->inputs.push_back(group);
          projection->input_component_count += group.partition->component_count;
        }
        if (output(group)) {
          projection->outputs.push_back(group);
          projection->output_component_count +=
              group.partition->component_count;
        }
      }
      indirect_parameter.projection = std::move(projection);
    }
    const bool result_storage =
        analysis->result_requires_storage() &&
        (!exported_.contains(function) ||
         unit_.typeTraits().is_non_trivial_for_calls(signature->returnType()) ||
         types.has_volatile_subobject(signature->returnType()));
    if (result_storage ||
        std::ranges::any_of(indirect_parameters, [](const auto& parameter) {
          return parameter.owned;
        })) {
      if (exported_.contains(function) || external_.contains(canonical) ||
          is_kernel_function(function) || is_check_record(function) ||
          launches_.is_configuration(function) ||
          template_definitions_.lookup(function)) {
        diagnostics_.reject(
            unit_, function->declaration(),
            "identity-sensitive object signatures require an internal ordinary "
            "function definition");
      }
    }
    if (result_storage) {
      storage_results_.insert(canonical);
    }
    if (!indirect_parameters.empty()) {
      indirect_parameters_.emplace(canonical, std::move(indirect_parameters));
    }
    const auto* receiver = analysis->receiver_partition();
    if (!receiver || receiver_requires_storage(function)) {
      continue;
    }
    auto written = receiver_writes(function);
    auto visit_groups = [&](auto&& visit) {
      auto traits = unit_.typeTraits();
      for (const auto& member : receiver->members) {
        auto* type = traits.is_reference(member.type())
                         ? types.reference_transport_type(
                               static_cast<cxx::FieldSymbol*>(member.source))
                         : types.unqualified(member.type());
        const bool member_output =
            std::ranges::find(written, member.source) != written.end();
        for (const auto& group :
             types.projections(type, function->declaration())) {
          const bool output =
              function->isConstructor()
                  ? analysis->parameter_output(member.source, group)
                  : member_output;
          visit(member, group, output);
        }
      }
    };
    bool complete = true;
    bool transfers_ownership = false;
    visit_groups([&](const auto& member, const auto& group, bool output) {
      transfers_ownership |= group.carries_owner &&
                             analysis->parameter_input(member.source, group) &&
                             !function->isDestructor();
      complete &= analysis->parameter_input(member.source, group) &&
                  (!output || analysis->parameter_output(member.source, group));
    });
    const auto members = analysis->storage_members(receiver->source);
    if (complete && !function->isConstructor() && !transfers_ownership &&
        members.empty()) {
      continue;
    }
    ParameterProjection projection;
    projection.storage = members;
    projection.input_component_count =
        members.size() * kPointerPartition.component_count;
    auto remaining = members;
    visit_groups([&](const auto& member, auto group, bool output) {
      const bool input = analysis->parameter_input(member.source, group);
      output &= analysis->parameter_output(member.source, group);
      output |= group.carries_owner && input && !function->isDestructor();
      group.component_offset += member.component_offset;
      group.byte_offset += member.byte_offset();
      if (covered_by_storage(remaining, group.component_offset)) {
        return;
      }
      if (input) {
        projection.inputs.push_back(group);
        projection.input_component_count += group.partition->component_count;
      }
      if (output) {
        projection.outputs.push_back(group);
        projection.output_component_count += group.partition->component_count;
      }
    });
    receiver_projections_.emplace(canonical, std::move(projection));
  }
}

void Functions::collect(cxx::List<cxx::DeclarationAST*>* declarations,
                        DeclarationScope scope,
                        std::vector<cxx::FunctionSymbol*>& definitions) {
  for (auto* declaration : cxx::ListView{declarations}) {
    collect(declaration, scope, definitions);
  }
}

void Functions::collect(cxx::DeclarationAST* declaration,
                        DeclarationScope scope,
                        std::vector<cxx::FunctionSymbol*>& definitions) {
  if (!declaration) {
    return;
  }
  if (auto* function = cxx::ast_cast<cxx::FunctionDefinitionAST>(declaration)) {
    // A definition the frontend could not declare has no symbol.
    if (!function->symbol) {
      return;
    }
    admit_declaration(function->symbol, function->attributeList, function,
                      scope);
    // A device query's host definition is never imported: every call folds
    // to true, so it is neither a root nor a callee.
    if (annotated(function->symbol, "is_device")) {
      return;
    }
    if (scope == DeclarationScope::Namespace &&
        !function->symbol->isTemplatePattern()) {
      intrinsic_declarations_.push_back(
          {function->symbol, function->attributeList, function});
      launches_.declaration(function->symbol, function->attributeList);
      definitions_.emplace(function->symbol->canonical(), function->symbol);
      definitions.push_back(function->symbol);
    }
  } else if (auto* space =
                 cxx::ast_cast<cxx::NamespaceDefinitionAST>(declaration)) {
    admit_declaration(nullptr, space->attributeList, space, scope);
    admit_declaration(nullptr, space->extraAttributeList, space, scope);
    collect(space->declarationList, scope, definitions);
  } else if (auto* linkage =
                 cxx::ast_cast<cxx::LinkageSpecificationAST>(declaration)) {
    collect(linkage->declarationList, scope, definitions);
  } else if (auto* pattern =
                 cxx::ast_cast<cxx::TemplateDeclarationAST>(declaration)) {
    // Namespace-scope function templates supply operation bindings and launch
    // contracts for their concrete specializations.
    if (scope == DeclarationScope::Namespace &&
        pattern->templateParameterList) {
      if (auto* simple =
              cxx::ast_cast<cxx::SimpleDeclarationAST>(pattern->declaration)) {
        for (auto* declarator : cxx::ListView{simple->initDeclaratorList}) {
          if (!declarator) {
            continue;
          }
          if (auto* function =
                  cxx::symbol_cast<cxx::FunctionSymbol>(declarator->symbol)) {
            intrinsic_declarations_.push_back(
                {function, simple->attributeList, declarator});
            launches_.declaration(function, simple->attributeList, pattern);
          }
        }
      } else if (auto* function = cxx::ast_cast<cxx::FunctionDefinitionAST>(
                     pattern->declaration);
                 function && function->symbol) {
        intrinsic_declarations_.push_back(
            {function->symbol, function->attributeList, function});
        launches_.declaration(function->symbol, function->attributeList,
                              pattern);
      }
    }
    collect(pattern->declaration,
            pattern->templateParameterList ? DeclarationScope::Nested : scope,
            definitions);
  } else if (auto* alias =
                 cxx::ast_cast<cxx::AliasDeclarationAST>(declaration)) {
    admit_declaration(nullptr, alias->attributeList, alias, scope);
    if (!alias->typeId) {
      return;
    }
    reject_misplaced_binding_attributes(unit_, diagnostics_,
                                        alias->typeId->attributeList);
    reject_misplaced_binding_declarator(unit_, diagnostics_,
                                        alias->typeId->declarator);
  } else if (auto* directive =
                 cxx::ast_cast<cxx::UsingDirectiveAST>(declaration)) {
    reject_misplaced_binding_attributes(unit_, diagnostics_,
                                        directive->attributeList);
  } else if (auto* attribute =
                 cxx::ast_cast<cxx::AttributeDeclarationAST>(declaration)) {
    admit_declaration(nullptr, attribute->attributeList, attribute, scope);
  } else if (auto* enumeration =
                 cxx::ast_cast<cxx::OpaqueEnumDeclarationAST>(declaration)) {
    admit_declaration(nullptr, enumeration->attributeList, enumeration, scope);
  } else if (auto* simple =
                 cxx::ast_cast<cxx::SimpleDeclarationAST>(declaration)) {
    if (!simple->initDeclaratorList) {
      admit_declaration(nullptr, simple->attributeList, simple, scope);
    }
    for (auto* specifier : cxx::ListView{simple->declSpecifierList}) {
      if (auto* record = cxx::ast_cast<cxx::ClassSpecifierAST>(specifier)) {
        admit_declaration(record->symbol, record->attributeList, record, scope);
        collect(record->declarationList, DeclarationScope::Nested, definitions);
      } else if (auto* record = cxx::ast_cast<cxx::ElaboratedTypeSpecifierAST>(
                     specifier)) {
        admit_declaration(record->symbol, record->attributeList, record, scope);
      } else if (auto* enumeration =
                     cxx::ast_cast<cxx::EnumSpecifierAST>(specifier)) {
        admit_declaration(nullptr, enumeration->attributeList, enumeration,
                          scope);
        for (auto* enumerator : cxx::ListView{enumeration->enumeratorList}) {
          admit_declaration(nullptr, enumerator->attributeList, enumerator,
                            scope);
        }
      }
    }
    for (auto* declarator : cxx::ListView{simple->initDeclaratorList}) {
      if (!declarator) {
        continue;
      }
      auto* function =
          cxx::symbol_cast<cxx::FunctionSymbol>(declarator->symbol);
      bool is_module_metadata = admit_declaration(
          declarator->symbol, simple->attributeList, declarator, scope);
      const bool imported_object_method =
          function && imports_.object_method(function);
      if (scope != DeclarationScope::Namespace && !imported_object_method) {
        continue;
      }
      if (function) {
        if (!imported_object_method) {
          intrinsic_declarations_.push_back(
              {function, simple->attributeList, declarator});
          launches_.declaration(function, simple->attributeList);
        }
        if (!function->isTemplatePattern()) {
          declarations_.try_emplace(
              function->canonical(),
              FunctionDeclaration{function, declarator,
                                  imported_object_method
                                      ? ImplicitObjectABI::BorrowedHandle
                                      : ImplicitObjectABI::None});
        }
      }
      auto* variable =
          cxx::symbol_cast<cxx::VariableSymbol>(declarator->symbol);
      if (variable && !is_module_metadata) {
        if (unit_.typeTraits().is_restrict(variable->type()) &&
            unit_.typeTraits().is_reference(variable->type())) {
          diagnostics_.reject(
              unit_, declarator,
              "restrict-qualified reference initialization is not supported");
        }
        if (!variable->isExtern() &&
            (unit_.typeTraits().is_volatile(variable->type()) ||
             !(variable->isConstexpr() ||
               (unit_.typeTraits().is_const(variable->type()) &&
                variable->constValue())))) {
          // Mutable global storage has no projection. With
          // SKIP_MUTABLE_GLOBALS the unit is also a host compile: its mutable
          // globals are host storage that device code cannot reference, so
          // they are skipped like the rest of the host-only code.
          if (!skips_mutable_globals()) {
            diagnostics_.reject(unit_, declarator,
                                "global storage definitions require a "
                                "global-storage projection");
          }
          continue;
        }
        immutable_objects_.retain_definition(variable, declarator);
      }
    }
  }
}

bool Functions::admit_declaration(
    cxx::Symbol* symbol, cxx::List<cxx::AttributeSpecifierAST*>* attributes,
    cxx::AST* owner, DeclarationScope scope) {
  auto* function = cxx::symbol_cast<cxx::FunctionSymbol>(symbol);
  cxx::DeclaratorAST* source_declarator = nullptr;
  if (auto* declarator = cxx::ast_cast<cxx::InitDeclaratorAST>(owner)) {
    source_declarator = declarator->declarator;
  } else if (auto* definition =
                 cxx::ast_cast<cxx::FunctionDefinitionAST>(owner)) {
    source_declarator = definition->declarator;
  }
  imports_.declaration(symbol, attributes, owner);
  if (source_declarator) {
    auto* prototype =
        function ? cxx::getFunctionPrototype(source_declarator) : nullptr;
    auto parameter_scope = (annotated(function, "command_program") ||
                            annotated(function, "pipeline"))
                               ? BindingAttributeScope::StagedParameter
                               : BindingAttributeScope::Parameter;
    reject_misplaced_binding_declarator(unit_, diagnostics_, source_declarator,
                                        prototype, parameter_scope);
    command_programs_.declaration(function, attributes, prototype, owner);
    pipeline_contracts_.declaration(function, attributes, prototype, owner);
    if (function && !function->isTemplatePattern()) {
      parameter_contracts_.declaration(function, prototype);
      fastmath_.declaration(function, attributes, prototype);
      function_contracts_.declaration(function, prototype);
      if (const auto* import = imports_.lookup(function);
          import && (cxx::ast_cast<cxx::FunctionDefinitionAST>(owner) ||
                     definitions_.contains(function->canonical()))) {
        diagnostics_.reject(unit_, import->source,
                            "import bindings require bodyless functions");
      }
      if (const auto* import = imports_.lookup(function);
          import &&
          (is_kernel_function(function) || annotated(function, "op") ||
           annotated(function, "assume") || annotated(function, "check_case") ||
           annotated(function, "check_scenario") ||
           annotated(function, "check_benchmark") ||
           annotated(function, "command_program") ||
           annotated(function, "template_def") ||
           annotated(function, "priority") || annotated(function, "inline"))) {
        diagnostics_.reject(
            unit_, import->source,
            "import bindings require ordinary non-inline functions");
      }
    }
  }
  reject_misplaced_binding_attributes(unit_, diagnostics_, attributes,
                                      BindingAttributeScope::Declaration);
  if (!function) {
    visit_loom_attributes(
        unit_, attributes,
        [&](std::string_view name, cxx::AttributeAST* attribute) {
          if (name == "fastmath") {
            diagnostics_.reject(
                unit_, attribute,
                "fastmath requires a function declaration or statement");
          }
        });
  }
  if (function) {
    const bool requires_inline = requires_inline_expansion(function);
    bool found_inline_policy = false;
    bool found_temperature = false;
    bool found_retain = false;
    visit_loom_attributes(
        unit_, attributes,
        [&](std::string_view name, cxx::AttributeAST* attribute) {
          if (name == "where") {
            diagnostics_.reject(
                unit_, attribute,
                "function where contracts must follow the parameter list");
          }
          if (name == "inline" || name == "noinline") {
            if (found_inline_policy) {
              diagnostics_.reject(
                  unit_, attribute,
                  "one inline policy is allowed per declaration");
            }
            found_inline_policy = true;
            if (attribute->attributeArgumentClause) {
              diagnostics_.reject(unit_, attribute,
                                  "inline policy takes no argument clause");
            }
            if (annotated(function, "inline") &&
                annotated(function, "noinline")) {
              diagnostics_.reject(unit_, attribute,
                                  "inline and noinline cannot be combined");
            }
            if (requires_inline && name == "noinline") {
              diagnostics_.reject(
                  unit_, attribute,
                  "constructor and destructor calls require inline expansion");
            }
            if (!requires_inline &&
                (is_kernel_function(function) || annotated(function, "op") ||
                 annotated(function, "assume") ||
                 annotated(function, "check_case") ||
                 annotated(function, "check_scenario") ||
                 annotated(function, "check_benchmark") ||
                 annotated(function, "command_program") ||
                 annotated(function, "pipeline") ||
                 annotated(function, "template_def") ||
                 launches_.is_configuration(function))) {
              diagnostics_.reject(
                  unit_, attribute,
                  "inline policy requires an ordinary source function");
            }
          }
          if (name == "hot" || name == "cold") {
            if (found_temperature) {
              diagnostics_.reject(
                  unit_, attribute,
                  "one temperature hint is allowed per declaration");
            }
            found_temperature = true;
            if (attribute->attributeArgumentClause) {
              diagnostics_.reject(unit_, attribute,
                                  "temperature hint takes no argument clause");
            }
            if (annotated(function, "hot") && annotated(function, "cold")) {
              diagnostics_.reject(unit_, attribute,
                                  "hot and cold cannot be combined");
            }
            if (requires_inline || is_kernel_function(function) ||
                annotated(function, "op") || annotated(function, "assume") ||
                annotated(function, "check_case") ||
                annotated(function, "check_scenario") ||
                annotated(function, "check_benchmark") ||
                annotated(function, "command_program") ||
                annotated(function, "pipeline") ||
                annotated(function, "template_def") ||
                launches_.is_configuration(function)) {
              diagnostics_.reject(
                  unit_, attribute,
                  "temperature hint requires an ordinary source function");
            }
          }
          if (name != "retain") {
            return;
          }
          if (found_retain) {
            diagnostics_.reject(unit_, attribute,
                                "one retain annotation is allowed per "
                                "declaration");
          }
          found_retain = true;
          if (attribute->attributeArgumentClause) {
            diagnostics_.reject(unit_, attribute,
                                "retain takes no argument clause");
          }
          if (scope != DeclarationScope::Namespace ||
              function->isTemplatePattern() ||
              !cxx::symbol_cast<cxx::NamespaceSymbol>(function->parent()) ||
              annotated(function, "op") || annotated(function, "assume") ||
              annotated(function, "check_case") ||
              annotated(function, "check_scenario") ||
              annotated(function, "check_benchmark")) {
            diagnostics_.reject(
                unit_, attribute,
                "retain requires a concrete namespace-scope Loom callable");
          }
          retained_roots_.push_back({function, owner});
        });
  } else {
    visit_loom_attributes(
        unit_, attributes,
        [&](std::string_view name, cxx::AttributeAST* attribute) {
          if (name == "inline" || name == "noinline") {
            diagnostics_.reject(
                unit_, attribute,
                "inline policy requires an ordinary source function");
          }
          if (name == "hot" || name == "cold") {
            diagnostics_.reject(
                unit_, attribute,
                "temperature hint requires an ordinary source function");
          }
          if (name == "retain") {
            diagnostics_.reject(
                unit_, attribute,
                "retain requires a concrete namespace-scope Loom callable");
          }
        });
  }
  template_definitions_.declaration(function, attributes);
  bool is_module_metadata = configs_.declaration(symbol, attributes, owner);
  const bool is_target_metadata =
      target_definitions_.declaration(symbol, attributes, owner);
  is_module_metadata |= is_target_metadata;
  if (!is_target_metadata) {
    admit_symbol(symbol, attributes);
  }
  auto require_namespace_function = [&] {
    if (!function || scope != DeclarationScope::Namespace ||
        function->isTemplatePattern() ||
        !cxx::symbol_cast<cxx::NamespaceSymbol>(function->parent())) {
      diagnostics_.reject(
          unit_, owner,
          "check declarations require non-template namespace-scope functions");
    }
  };
  bool found = false;
  visit_loom_attributes(
      unit_, attributes,
      [&](std::string_view name, cxx::AttributeAST* attribute) {
        if (name != "check_case" && name != "check_scenario" &&
            name != "check_benchmark") {
          return;
        }
        require_namespace_function();
        auto* signature = cxx::type_cast<cxx::FunctionType>(function->type());
        if (found || is_kernel_function(function) ||
            annotated(function, "device") || annotated(function, "op") ||
            signature->isVariadic() ||
            !unit_.typeTraits().is_void(signature->returnType())) {
          diagnostics_.reject(
              unit_, owner,
              "check declarations require one check annotation on a "
              "non-variadic void function");
        }
        found = true;
        auto* clause = attribute->attributeArgumentClause;
        if (name == "check_case") {
          if (clause || !signature->parameterTypes().empty()) {
            diagnostics_.reject(unit_, attribute,
                                "check_case requires void() and no arguments");
          }
          check_cases_.try_emplace(function->canonical(), owner);
          return;
        }
        if (name == "check_scenario") {
          std::optional<int64_t> configuration_count;
          auto* arguments = clause ? clause->expressionList : nullptr;
          if (arguments) {
            cxx::ASTInterpreter interpreter(&unit_);
            auto value = !arguments->next
                             ? interpreter.evaluate(arguments->value)
                             : std::nullopt;
            auto* count = value ? std::get_if<cxx::ConstInt>(&*value) : nullptr;
            if (!count || count->isNegative() || count->isZero() ||
                count->toUWide() > static_cast<cxx::ConstInt::UWide>(
                                       std::numeric_limits<int64_t>::max())) {
              diagnostics_.reject(
                  unit_, attribute,
                  "configured check_scenario requires one positive i64 "
                  "configuration count");
            }
            configuration_count = static_cast<int64_t>(count->toUIntMax());
          }
          size_t expected_parameters = configuration_count ? 2 : 0;
          if (signature->parameterTypes().size() != expected_parameters) {
            diagnostics_.reject(
                unit_, attribute,
                configuration_count
                    ? "configured check_scenario requires void(ordinal, "
                      "entropy)"
                    : "unconfigured check_scenario requires void()");
          }
          check_scenarios_.try_emplace(
              function->canonical(),
              CheckScenario{attribute, configuration_count});
          return;
        }
        if (!signature->parameterTypes().empty()) {
          diagnostics_.reject(unit_, attribute,
                              "check_benchmark requires void()");
        }
        if (function->declaration()) {
          diagnostics_.reject(unit_, owner,
                              "check benchmarks are declarations referencing a "
                              "record, without a body");
        }
        auto* arguments = clause ? clause->expressionList : nullptr;
        auto* id = arguments && !arguments->next
                       ? cxx::ast_cast<cxx::IdExpressionAST>(arguments->value)
                       : nullptr;
        auto* target =
            id ? cxx::symbol_cast<cxx::FunctionSymbol>(id->symbol) : nullptr;
        if (id) {
          if (auto* overloads =
                  cxx::symbol_cast<cxx::OverloadSetSymbol>(id->symbol)) {
            auto functions = overloads->functions();
            if (functions.size() == 1) {
              target = functions.front();
            }
          }
        }
        if (!target) {
          diagnostics_.reject(unit_, attribute,
                              "check_benchmark requires one unambiguous check "
                              "record function name");
        }
        for (const auto& previous : benchmarks_) {
          if (previous.function->canonical() == function->canonical()) {
            diagnostics_.reject(unit_, owner,
                                "check benchmark is already declared");
          }
        }
        benchmarks_.push_back({function, target, attribute});
      });
  if (found) {
    if (auto* source = fastmath_.function_source(function)) {
      diagnostics_.reject(unit_, source,
                          "check declarations cannot carry fastmath contracts");
    }
  }
  if (!found &&
      ((annotated(function, "check_case") && !is_check_case(function)) ||
       annotated(function, "check_scenario") ||
       annotated(function, "check_benchmark"))) {
    require_namespace_function();
    diagnostics_.reject(unit_, owner,
                        "check annotations must precede the declaration");
  }
  return is_module_metadata;
}

void Functions::admit_symbol(
    cxx::Symbol* symbol, cxx::List<cxx::AttributeSpecifierAST*>* attributes) {
  bool found = false;
  visit_loom_attributes(
      unit_, attributes,
      [&](std::string_view name, cxx::AttributeAST* attribute) {
        if (name != "symbol") {
          return;
        }
        if (found) {
          diagnostics_.reject(unit_, attribute,
                              "one symbol binding is allowed per declaration");
        }
        found = true;
        auto* function = cxx::symbol_cast<cxx::FunctionSymbol>(symbol);
        if (!function || function->isTemplatePattern() ||
            !cxx::symbol_cast<cxx::NamespaceSymbol>(function->parent())) {
          diagnostics_.reject(
              unit_, attribute,
              "symbol bindings require concrete namespace-scope functions");
        }
        if (annotated(function, "op") || annotated(function, "assume")) {
          diagnostics_.reject(unit_, attribute,
                              "intrinsic bindings do not define Loom symbols");
        }
        auto* clause = attribute->attributeArgumentClause;
        auto* arguments = clause ? clause->expressionList : nullptr;
        auto* literal = arguments && !arguments->next
                            ? cxx::ast_cast<cxx::StringLiteralExpressionAST>(
                                  arguments->value)
                            : nullptr;
        auto spelling =
            literal ? literal->literal->stringValue() : std::string_view{};
        if (!is_symbol_name(spelling)) {
          diagnostics_.reject(unit_, attribute,
                              "symbol binding requires one valid Loom symbol "
                              "string without the @ prefix");
        }
        auto [binding, inserted] =
            explicit_names_.try_emplace(function->canonical(), spelling);
        if (inserted) {
          names_.reserve(spelling, attribute);
        } else if (binding->second != spelling) {
          diagnostics_.reject(unit_, attribute,
                              "conflicting symbol names across redeclarations");
        }
      });
}

cxx::FunctionSymbol* Functions::definition(
    cxx::FunctionSymbol* function) const {
  auto* canonical = function->canonical();
  auto found = definitions_.find(canonical);
  if (found != definitions_.end()) {
    return found->second;
  }
  function = canonical->resolvedDefinition();
  return function->declaration() ? function : nullptr;
}

bool Functions::is_check_case(cxx::FunctionSymbol* function) const {
  return check_cases_.contains(function->canonical());
}

bool Functions::is_check_record(cxx::FunctionSymbol* function) const {
  auto* canonical = function->canonical();
  return check_cases_.contains(canonical) ||
         check_scenarios_.contains(canonical);
}

void Functions::build_benchmarks(Locations& locations,
                                 loom_builder_t* builder) {
  for (const auto& benchmark : benchmarks_) {
    auto target = callees_.find(
        {benchmark.record_function->canonical(), ImplicitObjectABI::None});
    if (target == callees_.end()) {
      continue;
    }
    auto symbol =
        callees_.at({benchmark.function->canonical(), ImplicitObjectABI::None});
    loom_op_t* op;
    check(loom_check_benchmark_build(builder, /*build_flags=*/0, target->second,
                                     symbol, {},
                                     locations.get(benchmark.source), &op));
  }
}

const std::string& Functions::qualified_name(cxx::FunctionSymbol* symbol) {
  auto found = qualified_names_.find(symbol);
  if (found != qualified_names_.end()) {
    return found->second;
  }
  std::string spelling = cxx::to_string(symbol->name());
  for (auto* owner : symbol->enclosingSymbols()) {
    if (auto* space = cxx::symbol_cast<cxx::NamespaceSymbol>(owner)) {
      if (space->name()) {
        spelling = cxx::to_string(space->name()) + "::" + spelling;
      }
    } else if (auto* record = cxx::symbol_cast<cxx::ClassSymbol>(owner)) {
      if (record->name()) {
        spelling = cxx::to_string(record->name()) + "::" + spelling;
      }
    }
  }
  return qualified_names_.emplace(symbol, std::move(spelling)).first->second;
}

loom_symbol_ref_t Functions::declare(cxx::FunctionSymbol* function,
                                     cxx::AST* owner,
                                     ImplicitObjectABI receiver_abi) {
  if (auto* provider = template_definitions_.lookup(function)) {
    diagnostics_.reject(
        unit_, owner ? owner : provider->source,
        "template definition implementations cannot be selected or called "
        "directly");
  }
  return retain({function->canonical(), receiver_abi}, owner);
}

loom_symbol_ref_t Functions::retain(FunctionInstance instance,
                                    cxx::AST* owner) {
  auto* function = instance.symbol;
  const bool implicit = function->isImplicitObjectMemberFunction();
  if (implicit == (instance.receiver_abi == ImplicitObjectABI::None)) {
    diagnostics_.reject(
        unit_, owner ? owner : function->declaration(),
        implicit
            ? "non-static member call requires an implicit object receiver"
            : "implicit object receiver requires a non-static member function");
  }
  if (auto found = callees_.find(instance); found != callees_.end()) {
    return found->second;
  }
  if (launches_.is_configuration(function)) {
    diagnostics_.reject(
        unit_, owner ? owner : function->declaration(),
        "kernel configuration functions are owned by their kernels and "
        "cannot be selected or called");
  }
  auto* body = definition(function);
  if (!body) {
    auto found = declarations_.find(function->canonical());
    if (found == declarations_.end()) {
      if (instance.receiver_abi != ImplicitObjectABI::None) {
        diagnostics_.reject(
            unit_, owner,
            "non-static member call requires a source definition");
      }
      diagnostics_.reject(
          unit_, owner,
          "call requires a concrete namespace-scope function declaration");
    }
    const auto& declaration = found->second;
    if (instance.receiver_abi != declaration.receiver_abi) {
      diagnostics_.reject(
          unit_, owner,
          declaration.receiver_abi == ImplicitObjectABI::BorrowedHandle
              ? "protocol method requires a borrowed handle receiver"
              : "non-static member call requires a source definition");
    }
    if (cxx::has_internal_linkage(declaration.function)) {
      diagnostics_.reject(
          unit_, owner,
          "called function with internal linkage requires a definition");
    }
    external_.insert(function->canonical());
    if (!command_programs_.contains(declaration.function) &&
        !pipeline_contracts_.contains(declaration.function)) {
      admit_reference_parameters(declaration.function,
                                 owner ? owner : declaration.source);
    }
    auto callee = create_symbol(
        {declaration.function->canonical(), declaration.receiver_abi},
        declaration.source);
    pending_declarations_.push_back(declaration);
    return callee;
  }
  // Reaching a specialization through a kernel launch need not odr-use its
  // body in C++. Importing it still requires the completed semantic definition.
  if (body->hasPendingBody()) {
    cxx::ASTRewriter::completePendingBodyFor(&unit_, body);
    diagnostics_.finish();
  }
  if (!function->templateArguments().empty() && function->declaration() &&
      !definitions_.contains(function->canonical())) {
    auto* prototype =
        cxx::getFunctionPrototype(function->declaration()->declarator);
    parameter_contracts_.declaration(function, prototype);
    fastmath_.declaration(function, function->declaration()->attributeList,
                          prototype);
    function_contracts_.declaration(function, prototype);
  }
  if (!command_programs_.contains(function) &&
      !pipeline_contracts_.contains(function)) {
    admit_reference_parameters(function, owner ? owner : body->declaration());
  }
  auto retained = FunctionInstance{body, instance.receiver_abi};
  auto callee = create_symbol(retained, body->declaration());
  pending_.push_back(retained);
  return callee;
}

loom_symbol_ref_t Functions::create_symbol(FunctionInstance instance,
                                           cxx::AST* source) {
  auto* function = instance.symbol;
  std::string spelling;
  if (kernel_roots_.contains(function->canonical())) {
    // A kernel_ref root, exported under its explicit name or its own Itanium
    // symbol, which is also how the host names it.
    spelling = kernel_root_export_name(function);
    names_.reserve(spelling, source);
  } else if (auto found = explicit_names_.find(function->canonical());
             found != explicit_names_.end()) {
    spelling = found->second;
  } else if (const auto* import = imports_.object_method(function)) {
    IREE_ASSERT(import->symbol);
    spelling = import->module + "." + *import->symbol;
    if (!is_symbol_name(spelling)) {
      diagnostics_.reject(unit_, source,
                          "protocol method import names must form a valid "
                          "Loom symbol");
    }
    names_.reserve(spelling, source);
  } else if (exported_.contains(function) ||
             external_.contains(function->canonical())) {
    bool overloaded = false;
    for (auto* candidate : function->parent()->find(function->name())) {
      if (auto* overloads =
              cxx::symbol_cast<cxx::OverloadSetSymbol>(candidate)) {
        overloaded = overloads->declaredFunctions().size() > 1;
      }
    }
    if (overloaded || !function->templateArguments().empty() ||
        !cxx::name_cast<cxx::Identifier>(function->name())) {
      diagnostics_.reject(
          unit_, source,
          "linkable overloads, templates and operators require an explicit "
          "loom::symbol name");
    }
    spelling = function->hasCLinkage() ? cxx::to_string(function->name())
                                       : qualified_name(function);
    for (size_t position = 0; position < spelling.size(); ++position) {
      if (spelling[position] == ':') {
        spelling.replace(position, 2, ".");
      }
    }
    if (!is_symbol_name(spelling)) {
      diagnostics_.reject(
          unit_, source,
          "linkable source name requires an explicit loom::symbol spelling");
    }
    names_.reserve(spelling, source);
  } else {
    spelling = qualified_name(function);
    const std::string source_name = cxx::to_string(function->name());
    if (auto operator_name = private_operator_name(function);
        !operator_name.empty()) {
      spelling.replace(spelling.size() - source_name.size(), source_name.size(),
                       operator_name);
    }
    for (const auto& argument : function->templateArguments()) {
      spelling += "_" + cxx::to_string(argument);
    }
    for (char& ch : spelling) {
      if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '_') {
        ch = '_';
      }
    }
    if (instance.receiver_abi == ImplicitObjectABI::Value) {
      spelling += "_value";
    } else if (instance.receiver_abi == ImplicitObjectABI::Storage) {
      spelling += "_storage";
    } else if (instance.receiver_abi == ImplicitObjectABI::BorrowedHandle) {
      spelling += "_borrowed_handle";
    }
    spelling = names_.unique(std::move(spelling));
  }
  loom_string_id_t name;
  check(loom_module_intern_string(module_, view(spelling), &name));
  loom_symbol_id_t id;
  check(loom_module_add_symbol(module_, name, &id));
  loom_symbol_ref_t callee = {0, id};
  callees_[{function->canonical(), instance.receiver_abi}] = callee;
  return callee;
}

void Functions::admit_reference_parameters(cxx::FunctionSymbol* symbol,
                                           cxx::AST* source) {
  auto* canonical = symbol->canonical();
  auto* signature = cxx::type_cast<cxx::FunctionType>(symbol->type());
  if (!signature) {
    diagnostics_.reject(unit_, source,
                        "value references require a function type");
  }
  auto traits = unit_.typeTraits();
  if (!definition(symbol)) {
    if (std::ranges::any_of(symbol->parameters(), [&](auto* parameter) {
          auto* type = parameter->type();
          return traits.is_class(type) && traits.is_non_trivial_for_calls(type);
        })) {
      diagnostics_.reject(unit_, source,
                          "nontrivial object inputs require a source function "
                          "definition");
    }
  }
  if (traits.is_reference(signature->returnType()) &&
      traits.is_function(traits.remove_reference(signature->returnType()))) {
    diagnostics_.reject(unit_, source,
                        "function reference returns require callable values");
  }

  bool has_runtime_reference = traits.is_reference(signature->returnType());
  auto parameters = symbol->parameters();
  for (size_t ordinal = 0; ordinal < parameters.size(); ++ordinal) {
    auto* parameter_type = parameters[ordinal]->type();
    if (!traits.is_reference(parameter_type)) {
      continue;
    }
    auto* value_type = traits.remove_reference(parameter_type);
    if (traits.is_function(value_type)) {
      diagnostics_.reject(unit_, source,
                          "function reference parameters are not callable "
                          "value references");
    }
    has_runtime_reference = true;
  }

  if (has_runtime_reference) {
    auto* body = definition(symbol);
    if (!body || exported_.contains(body) || external_.contains(canonical) ||
        is_kernel_function(body) || is_check_record(body) ||
        launches_.is_configuration(body) ||
        template_definitions_.lookup(body)) {
      diagnostics_.reject(
          unit_, source,
          "runtime reference signatures require an internal ordinary "
          "function definition");
    }
  }
}

std::span<const IndirectParameter> Functions::indirect_parameters(
    cxx::FunctionSymbol* symbol) const {
  auto found = indirect_parameters_.find(symbol->canonical());
  return found == indirect_parameters_.end()
             ? std::span<const IndirectParameter>{}
             : std::span<const IndirectParameter>{found->second};
}

const ControlFlow* Functions::control_flow(cxx::FunctionSymbol* symbol) const {
  auto found = control_flows_.find(symbol->canonical());
  return found == control_flows_.end() ? nullptr : found->second.get();
}

ControlFlow* Functions::mutable_control_flow(cxx::FunctionSymbol* symbol) {
  auto* concrete = definition(symbol);
  auto found = concrete ? control_flows_.find(concrete->canonical())
                        : control_flows_.end();
  return found == control_flows_.end() ? nullptr : found->second.get();
}

bool Functions::receiver_requires_storage(cxx::FunctionSymbol* symbol) const {
  auto* analysis = control_flow(symbol);
  return analysis && analysis->receiver_requires_storage();
}

bool Functions::result_requires_storage(cxx::FunctionSymbol* symbol) const {
  return storage_results_.contains(symbol->canonical());
}

bool Functions::returns_current_receiver_reference(
    cxx::FunctionSymbol* symbol) const {
  auto* analysis = control_flow(symbol);
  return analysis && analysis->returns_current_receiver_reference();
}

std::optional<size_t> Functions::reference_return_parameter(
    cxx::FunctionSymbol* symbol) const {
  auto* analysis = control_flow(symbol);
  return analysis ? analysis->reference_return_parameter() : std::nullopt;
}

std::span<const ReferenceResultOrigin>
Functions::projected_reference_return_origins(
    cxx::FunctionSymbol* symbol, ImplicitObjectABI receiver_abi) const {
  auto* analysis = control_flow(symbol);
  return analysis ? analysis->projected_reference_return_origins(
                        receiver_abi == ImplicitObjectABI::Value)
                  : std::span<const ReferenceResultOrigin>{};
}

std::span<cxx::Symbol* const> Functions::receiver_writes(
    cxx::FunctionSymbol* symbol) const {
  if (symbol->isDestructor()) {
    return {};
  }
  auto* analysis = control_flow(symbol);
  return analysis ? analysis->receiver_writes()
                  : std::span<cxx::Symbol* const>{};
}

std::optional<ImplicitObjectParameter> Functions::implicit_object(
    FunctionInstance instance, cxx::AST* source) const {
  auto* symbol = instance.symbol;
  if (instance.receiver_abi == ImplicitObjectABI::None) {
    return std::nullopt;
  }
  if (const auto* import = imports_.object_method(symbol)) {
    if (instance.receiver_abi != ImplicitObjectABI::BorrowedHandle) {
      diagnostics_.reject(
          unit_, source, "protocol method requires a borrowed handle receiver");
    }
    return ImplicitObjectParameter{
        instance.receiver_abi, import->receiver_payload->type(), {}, nullptr};
  }
  if (instance.receiver_abi == ImplicitObjectABI::BorrowedHandle) {
    diagnostics_.reject(unit_, source,
                        "borrowed handle receivers require an imported "
                        "protocol method");
  }
  auto* object_type = cxx_import::implicit_object_type(unit_, symbol);
  if (!object_type) {
    diagnostics_.reject(unit_, source,
                        "implicit object receiver requires a non-static "
                        "member function of a class");
  }
  auto* analysis = control_flow(symbol);
  if (!analysis) {
    diagnostics_.reject(unit_, source,
                        "implicit object requires retained callable analysis");
  }
  if (instance.receiver_abi == ImplicitObjectABI::Value &&
      analysis->receiver_requires_storage()) {
    diagnostics_.reject(unit_, source,
                        "member function requires a storage-backed receiver");
  }
  const auto* projection = instance.receiver_abi == ImplicitObjectABI::Value
                               ? receiver_projection(symbol)
                               : nullptr;
  if (symbol->isConstructor() &&
      instance.receiver_abi == ImplicitObjectABI::Value) {
    const auto* record = analysis->receiver_partition();
    IREE_ASSERT(record);
    IREE_ASSERT(projection);
    IREE_ASSERT(projection->inputs.empty());
    IREE_ASSERT_EQ(projection->output_component_count, record->component_count);
  }
  return ImplicitObjectParameter{
      instance.receiver_abi, object_type,
      instance.receiver_abi == ImplicitObjectABI::Value &&
              !symbol->isDestructor()
          ? analysis->receiver_writes()
          : std::span<cxx::Symbol* const>{},
      projection};
}

const ParameterProjection* Functions::receiver_projection(
    cxx::FunctionSymbol* symbol) const {
  auto found = receiver_projections_.find(symbol->canonical());
  return found == receiver_projections_.end() ? nullptr : &found->second;
}

BoundSignature Functions::bind_callable_signature(
    FunctionInstance instance, cxx::AST* source, Types& types,
    loom_builder_t* builder, std::vector<loom_type_t>& arguments,
    std::vector<loom_type_t>& results,
    std::vector<loom_predicate_t>& predicates) {
  auto* symbol = instance.symbol;
  auto* signature = cxx::type_cast<cxx::FunctionType>(symbol->type());
  if (!signature || signature->isVariadic()) {
    diagnostics_.reject(unit_, source, "variadic functions are not admitted");
  }
  for (const auto& contract : parameter_contracts_.get(symbol)) {
    if (contract.alignment.source) {
      diagnostics_.reject(
          unit_, contract.alignment.source,
          "assume_aligned on ordinary helper parameters requires "
          "pointer-origin alignment support; kernel parameters are supported");
    }
    if (contract.noalias_source) {
      diagnostics_.reject(
          unit_, contract.noalias_source,
          "noalias on ordinary helper parameters requires scoped alias "
          "contracts; kernel parameters are supported");
    }
  }
  std::vector<CallableSignatureEntry> entries;
  auto append_source = [&](const cxx::Type* type) {
    entries.push_back({type, {}});
  };
  auto append_native = [&](loom_type_t type) {
    entries.push_back({nullptr, type});
  };
  auto parameters = symbol->parameters();
  auto indirect_parameters = this->indirect_parameters(symbol);
  auto receiver = implicit_object(instance, source);
  const bool result_storage = result_requires_storage(symbol);
  const bool returns_void = unit_.typeTraits().is_void(signature->returnType());
  const bool returns_reference =
      unit_.typeTraits().is_reference(signature->returnType());
  if (external_.contains(symbol->canonical()) &&
      unit_.typeTraits().is_class(signature->returnType()) &&
      unit_.typeTraits().is_non_trivial_for_calls(signature->returnType()) &&
      !types.reference_storage(signature->returnType(), source)) {
    diagnostics_.reject(unit_, source,
                        "nontrivial external results require reference-only "
                        "source values");
  }
  const bool returns_parameter_alias =
      returns_reference && reference_return_parameter(symbol).has_value();
  const auto projected_reference_origins = projected_reference_return_origins(
      symbol, receiver ? receiver->abi : ImplicitObjectABI::None);
  const bool returns_projected_reference = !projected_reference_origins.empty();
  const bool returns_receiver_alias =
      returns_reference && receiver &&
      receiver->abi == ImplicitObjectABI::Value &&
      returns_current_receiver_reference(symbol);
  const bool returns_exact_projection =
      returns_projected_reference && projected_reference_origins.size() == 1;
  const bool has_ordinary_result =
      !result_storage && !returns_void && !returns_receiver_alias &&
      !returns_parameter_alias && !returns_exact_projection;
  entries.reserve(receiver.has_value() + parameters.size() +
                  has_ordinary_result + indirect_parameters.size() +
                  (receiver ? receiver->written_fields.size() : 0));
  size_t argument_count = 0;
  size_t receiver_argument_count = 0;
  if (result_storage) {
    append_source(unit_.typeTraits().add_pointer(signature->returnType()));
    argument_count = kPointerPartition.component_count;
  }
  if (receiver && receiver->abi == ImplicitObjectABI::BorrowedHandle) {
    const auto* import = imports_.object_method(symbol);
    IREE_ASSERT(import && import->receiver_payload);
    append_native(types.borrowed_object_type(import->receiver_payload, source));
    receiver_argument_count = 1;
    argument_count = 1;
  } else if (receiver && receiver->projection) {
    for (const auto& group : receiver->projection->storage) {
      append_source(unit_.typeTraits().add_pointer(group.type));
    }
    for (const auto& group : receiver->projection->inputs) {
      append_source(group.type);
    }
    receiver_argument_count = receiver->projection->input_component_count;
    argument_count += receiver_argument_count;
  } else if (receiver) {
    const cxx::Type* receiver_type =
        receiver->abi == ImplicitObjectABI::Value
            ? types.unqualified(receiver->object_type)
            : unit_.typeTraits().add_pointer(receiver->object_type);
    append_source(receiver_type);
    receiver_argument_count =
        types.partition(receiver_type, source).component_count;
    argument_count += receiver_argument_count;
  }
  size_t indirect_parameter_index = 0;
  struct ParameterAccessRange {
    // First projected High argument belonging to the source parameter.
    size_t first;
    // Number of projected High arguments belonging to the source parameter.
    size_t count;
    // Admitted source bound and its diagnostic location.
    const ParameterContract* contract;
  };
  std::vector<ParameterAccessRange> access_ranges;
  const auto parameter_contracts = parameter_contracts_.get(symbol);
  for (size_t ordinal = 0; ordinal < parameters.size(); ++ordinal) {
    const size_t first_argument = argument_count;
    auto* parameter = parameters[ordinal];
    const bool is_indirect =
        indirect_parameter_index < indirect_parameters.size() &&
        indirect_parameters[indirect_parameter_index].ordinal == ordinal;
    if (unit_.typeTraits().is_class(parameter->type()) &&
        external_.contains(symbol->canonical()) &&
        types.has_volatile_subobject(types.unqualified(parameter->type()))) {
      diagnostics_.reject(unit_, source,
                          "volatile object transport requires a source "
                          "function definition");
    }
    const auto* indirect =
        is_indirect ? &indirect_parameters[indirect_parameter_index] : nullptr;
    if (indirect && indirect->abi == IndirectParameterABI::ReferenceStorage) {
      const auto* layout =
          types.reference_storage(indirect->object_type, source);
      IREE_ASSERT(layout);
      for (auto cell_type : layout->cell_types) {
        append_native(cell_type);
      }
      argument_count += layout->cell_types.size();
    } else if (indirect && indirect->projection) {
      for (const auto& group : indirect->projection->storage) {
        append_source(unit_.typeTraits().add_pointer(group.type));
        argument_count += kPointerPartition.component_count;
      }
      for (const auto& group : indirect->projection->inputs) {
        append_source(group.type);
        argument_count += group.partition->component_count;
      }
    } else {
      auto* value_type =
          !indirect ? types.unqualified(parameter->type())
          : indirect->abi == IndirectParameterABI::Storage
              ? unit_.typeTraits().add_pointer(indirect->object_type)
              : types.unqualified(indirect->object_type);
      append_source(value_type);
      argument_count += types.partition(value_type, source).component_count;
    }
    indirect_parameter_index += is_indirect;
    if (!parameter_contracts.empty() &&
        parameter_contracts[ordinal].access_source) {
      access_ranges.push_back({first_argument, argument_count - first_argument,
                               &parameter_contracts[ordinal]});
    }
  }
  size_t ordinary_result_count = 0;
  if (has_ordinary_result) {
    const cxx::Type* result_type = signature->returnType();
    if (unit_.typeTraits().is_class(result_type) &&
        external_.contains(symbol->canonical()) &&
        types.has_volatile_subobject(result_type)) {
      diagnostics_.reject(unit_, source,
                          "volatile object transport requires a source "
                          "function definition");
    }
    if (returns_projected_reference) {
      result_type = unit_.control()->getUnsignedIntType();
    } else if (returns_reference) {
      result_type = unit_.typeTraits().add_pointer(
          unit_.typeTraits().remove_reference(result_type));
    }
    append_source(result_type);
    ordinary_result_count =
        types.partition(result_type, source).component_count;
  }
  if (receiver && receiver->projection) {
    for (const auto& group : receiver->projection->outputs) {
      append_source(group.type);
    }
  } else if (receiver && receiver->abi == ImplicitObjectABI::Value) {
    for (auto* field : receiver->written_fields) {
      append_source(types.unqualified_value(source_object_type(field)));
    }
  }
  for (const auto& indirect_parameter : indirect_parameters) {
    if (indirect_parameter.abi == IndirectParameterABI::Value &&
        indirect_parameter.requires_writeback()) {
      if (indirect_parameter.projection) {
        for (const auto& group : indirect_parameter.projection->outputs) {
          append_source(group.type);
        }
      } else {
        append_source(types.unqualified(indirect_parameter.object_type));
      }
    }
  }
  const bool has_predicates = function_contracts_.has_predicates(symbol);
  auto callable = bind_callable_entries(
      types, entries, source, builder,
      has_predicates ? SignatureIdentityRequirement::Required
                     : SignatureIdentityRequirement::DependentTypes);
  if (!access_ranges.empty()) {
    callable.signature_flags.resize(callable.types.size(), 0);
    for (const auto& range : access_ranges) {
      bool has_storage = false;
      for (size_t i = range.first; i < range.first + range.count; ++i) {
        if (loom_type_is_buffer(callable.types[i]) ||
            loom_type_is_view(callable.types[i])) {
          callable.signature_flags[i] = range.contract->access;
          has_storage = true;
        }
      }
      if (!has_storage) {
        diagnostics_.reject(
            unit_, range.contract->access_source,
            "access requires a parameter containing buffer or view storage");
      }
    }
  }
  arguments.assign(callable.types.begin(),
                   callable.types.begin() + argument_count);
  results.assign(callable.types.begin() + argument_count, callable.types.end());
  auto predicate_identities = std::span(callable.identities);
  std::vector<loom_value_id_t> projected_predicate_identities;
  if (has_predicates) {
    // Predicate names refer to source values, not hidden object pointers.
    // Retain positions for storage-only objects so a predicate selecting one
    // diagnoses its source instead of silently reading memory at entry.
    size_t native_offset =
        receiver_argument_count +
        (result_storage ? kPointerPartition.component_count : 0);
    size_t indirect_index = 0;
    for (size_t ordinal = 0; ordinal < parameters.size(); ++ordinal) {
      const bool indirect =
          indirect_index < indirect_parameters.size() &&
          indirect_parameters[indirect_index].ordinal == ordinal;
      const auto indirect_abi = indirect
                                    ? indirect_parameters[indirect_index].abi
                                    : IndirectParameterABI::Value;
      const bool storage =
          indirect && indirect_abi != IndirectParameterABI::Value;
      const size_t count =
          types
              .partition(types.unqualified_value(parameters[ordinal]->type()),
                         source)
              .component_count;
      if (storage) {
        projected_predicate_identities.insert(
            projected_predicate_identities.end(), count, LOOM_VALUE_ID_INVALID);
        native_offset += indirect_abi == IndirectParameterABI::ReferenceStorage
                             ? count
                             : kPointerPartition.component_count;
      } else {
        auto identities = predicate_identities.subspan(native_offset, count);
        projected_predicate_identities.insert(
            projected_predicate_identities.end(), identities.begin(),
            identities.end());
        native_offset += count;
      }
      indirect_index += indirect;
    }
    if (result_storage) {
      projected_predicate_identities.insert(
          projected_predicate_identities.end(),
          types.partition(signature->returnType(), source).component_count,
          LOOM_VALUE_ID_INVALID);
    } else {
      auto identities =
          predicate_identities.subspan(argument_count, ordinary_result_count);
      projected_predicate_identities.insert(
          projected_predicate_identities.end(), identities.begin(),
          identities.end());
    }
    predicate_identities = projected_predicate_identities;
  }
  predicates =
      function_contracts_.bind(symbol, types, predicate_identities,
                               FunctionContractSignature::Flattened, source);
  return callable;
}

void Functions::build_declarations(Types& types, Locations& locations,
                                   loom_builder_t* builder) {
  for (const auto& declaration : pending_declarations_) {
    auto* symbol = declaration.function;
    auto* source = declaration.source;
    const FunctionInstance instance = {symbol, declaration.receiver_abi};
    launches_.reject_ordinary_function(symbol);
    auto requirements = function_contracts_.bind_requirements(symbol, module_);
    if (auto* contract = fastmath_.function_source(symbol)) {
      diagnostics_.reject(
          unit_, contract,
          "bodyless function declarations cannot carry fastmath contracts");
    }
    const auto target = target_definitions_.reference(symbol);
    if (pipeline_contracts_.contains(symbol)) {
      const bool has_predicates = function_contracts_.has_predicates(symbol);
      auto signature = pipeline_contracts_.bind(
          symbol, types, source, builder,
          has_predicates ? SignatureIdentityRequirement::Required
                         : SignatureIdentityRequirement::DependentTypes);
      auto predicates = function_contracts_.bind(
          symbol, types, signature.source_identities,
          FunctionContractSignature::Flattened, source);
      loom_pipeline_decl_build_flags_t flags = 0;
      if (pipeline_contracts_.has_kernel_scope(symbol)) {
        flags |= LOOM_PIPELINE_DECL_BUILD_FLAG_HAS_SCOPE;
      }
      if (annotated(symbol, "retain")) {
        flags |= LOOM_PIPELINE_DECL_BUILD_FLAG_HAS_RETAIN;
      }
      if (loom_symbol_ref_is_valid(target)) {
        flags |= LOOM_PIPELINE_DECL_BUILD_FLAG_HAS_TARGET;
      }
      if (!predicates.empty()) {
        flags |= LOOM_PIPELINE_DECL_BUILD_FLAG_HAS_PREDICATES;
      }
      if (!requirements.empty()) {
        flags |= LOOM_PIPELINE_DECL_BUILD_FLAG_HAS_REQUIRES;
      }
      loom_op_t* op;
      check(loom_pipeline_decl_build(
          builder, flags, LOOM_PIPELINE_SCOPE_KERNEL,
          /*visibility=*/0,
          annotated(symbol, "retain") ? LOOM_PIPELINE_RETAIN_RETAIN : 0, target,
          callees_.at({symbol->canonical(), ImplicitObjectABI::None}),
          signature.specialization_types.data(),
          signature.specialization_types.size(), signature.binding_types.data(),
          signature.binding_types.size(),
          loom_make_parameterized_attr_array(requirements.data(),
                                             requirements.size()),
          predicates.data(), predicates.size(), locations.get(source), &op));
      continue;
    }
    if (command_programs_.contains(symbol)) {
      const bool has_predicates = function_contracts_.has_predicates(symbol);
      auto signature = command_programs_.bind(
          symbol, types, source, builder,
          has_predicates ? SignatureIdentityRequirement::Required
                         : SignatureIdentityRequirement::DependentTypes);
      auto predicates = function_contracts_.bind(
          symbol, types, signature.source_identities,
          FunctionContractSignature::Flattened, source);
      loom_command_decl_build_flags_t flags =
          LOOM_COMMAND_DECL_BUILD_FLAG_HAS_VISIBILITY;
      if (annotated(symbol, "retain")) {
        flags |= LOOM_COMMAND_DECL_BUILD_FLAG_HAS_RETAIN;
      }
      if (loom_symbol_ref_is_valid(target)) {
        flags |= LOOM_COMMAND_DECL_BUILD_FLAG_HAS_TARGET;
      }
      if (!predicates.empty()) {
        flags |= LOOM_COMMAND_DECL_BUILD_FLAG_HAS_PREDICATES;
      }
      if (!requirements.empty()) {
        flags |= LOOM_COMMAND_DECL_BUILD_FLAG_HAS_REQUIRES;
      }
      loom_op_t* op;
      check(loom_command_decl_build(
          builder, flags, LOOM_COMMAND_VISIBILITY_PUBLIC,
          annotated(symbol, "retain") ? LOOM_COMMAND_RETAIN_RETAIN : 0, target,
          callees_.at({symbol->canonical(), ImplicitObjectABI::None}),
          signature.specialization_types.data(),
          signature.specialization_types.size(), signature.binding_types.data(),
          signature.binding_types.size(),
          loom_make_parameterized_attr_array(requirements.data(),
                                             requirements.size()),
          predicates.data(), predicates.size(), locations.get(source), &op));
      continue;
    }
    std::vector<loom_type_t> arguments;
    std::vector<loom_type_t> results;
    std::vector<loom_predicate_t> predicates;
    // Dependent type payloads in this signature must outlive the declaration
    // builder call below. Bind the collected source occurrence: an implicit
    // builtin libcall can be canonical without owning parameter symbols.
    auto bound_signature = bind_callable_signature(
        instance, source, types, builder, arguments, results, predicates);
    const loom_attribute_t source_signature = build_c_source_signature(
        unit_, diagnostics_, module_, symbol, source, types);
    loom_func_decl_build_flags_t flags = 0;
    if (!bound_signature.signature_flags.empty()) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_SIGNATURE_FLAGS;
    }
    loom_string_id_t import_module = LOOM_STRING_ID_INVALID;
    loom_string_id_t import_symbol = LOOM_STRING_ID_INVALID;
    if (const auto* import = imports_.lookup(symbol)) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_IMPORT_MODULE;
      check(loom_builder_intern_string(builder, view(import->module),
                                       &import_module));
      if (import->symbol) {
        flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_IMPORT_SYMBOL;
        check(loom_builder_intern_string(builder, view(*import->symbol),
                                         &import_symbol));
      }
    }
    if (annotated(symbol, "device")) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_CC;
    }
    if (annotated(symbol, "retain")) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_RETAIN;
    }
    const loom_inline_policy_t inline_policy = source_inline_policy(symbol);
    if (inline_policy != LOOM_INLINE_POLICY_UNSPECIFIED) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_INLINE_POLICY;
    }
    const uint8_t temperature = source_temperature(symbol);
    if (temperature != 0) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_TEMPERATURE;
    }
    if (!predicates.empty()) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_PREDICATES;
    }
    if (loom_symbol_ref_is_valid(target)) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_TARGET;
    }
    if (!requirements.empty()) {
      flags |= LOOM_FUNC_DECL_BUILD_FLAG_HAS_REQUIRES;
    }
    loom_op_t* op;
    check(loom_func_decl_build(
        builder, flags, /*visibility=*/0,
        annotated(symbol, "retain") ? LOOM_FUNC_RETAIN_RETAIN : 0,
        import_module, import_symbol,
        annotated(symbol, "device") ? LOOM_FUNC_CC_DEVICE : 0,
        /*effect_contract=*/0, temperature, inline_policy, target,
        source_signature, /*abi=*/0, {}, LOOM_STRING_ID_INVALID, {},
        callees_.at(instance), arguments.data(), arguments.size(),
        iree_make_const_byte_span(bound_signature.signature_flags.data(),
                                  bound_signature.signature_flags.size()),
        results.data(), results.size(), nullptr, 0,
        loom_make_parameterized_attr_array(requirements.data(),
                                           requirements.size()),
        predicates.data(), predicates.size(), locations.get(source), &op));
  }
}

DefinedFunction Functions::define(FunctionInstance instance, Types& types,
                                  Locations& locations,
                                  loom_builder_t* builder) {
  auto* symbol = instance.symbol;
  auto* definition = symbol->declaration();
  auto* body = cxx::ast_cast<cxx::CompoundStatementFunctionBodyAST>(
      definition->functionBody);
  const bool defaulted_destructor =
      symbol->isDestructor() &&
      cxx::ast_cast<cxx::DefaultFunctionBodyAST>(definition->functionBody);
  if (!body && !defaulted_destructor) {
    diagnostics_.reject(unit_, definition, "unsupported function body");
  }
  auto parameters = symbol->parameters();
  bool kernel = is_kernel_function(symbol);
  bool command_program = command_programs_.contains(symbol);
  bool pipeline = pipeline_contracts_.contains(symbol);
  bool check_case = is_check_case(symbol);
  auto scenario = check_scenarios_.find(symbol->canonical());
  bool check_scenario = scenario != check_scenarios_.end();
  auto* template_definition = template_definitions_.lookup(symbol);
  auto parameter_contracts = parameter_contracts_.get(symbol);
  auto* signature = cxx::type_cast<cxx::FunctionType>(symbol->type());
  if (!signature || signature->isVariadic()) {
    diagnostics_.reject(unit_, definition,
                        "variadic functions are not admitted");
  }
  bool returns_void = unit_.typeTraits().is_void(signature->returnType());
  bool has_predicates = function_contracts_.has_predicates(symbol);
  bool has_requirements = function_contracts_.has_requirements(symbol);
  if ((check_case || check_scenario) && has_predicates) {
    diagnostics_.reject(unit_, definition,
                        "check records cannot carry callable predicates");
  }
  if ((check_case || check_scenario) && has_requirements) {
    diagnostics_.reject(unit_, definition,
                        "check records cannot carry target requirements");
  }
  auto requirements = function_contracts_.bind_requirements(symbol, module_);
  std::optional<Intrinsics::TemplateFamily> template_family;
  bool adapts_template_inputs = false;
  if (template_definition) {
    template_family = intrinsics_.bind_template_family(
        template_definition->family, template_definition->family_source,
        builder);
    template_definitions_.validate(*template_definition,
                                   template_family->function, types);
    auto* family_signature =
        cxx::type_cast<cxx::FunctionType>(template_family->function->type());
    for (size_t i = 0; i < signature->parameterTypes().size(); ++i) {
      adapts_template_inputs |=
          types.unqualified(signature->parameterTypes()[i]) !=
          types.unqualified(family_signature->parameterTypes()[i]);
    }
  }
  std::vector<loom_type_t> arguments;
  std::vector<loom_type_t> results;
  std::vector<loom_predicate_t> predicates;
  std::optional<LaunchConfiguration> launch_configuration;
  BoundSignature configuration_signature;
  BoundSignature callable_signature;
  if (kernel || command_program || pipeline || template_definition ||
      check_case || check_scenario) {
    for (const auto& contract : parameter_contracts_.get(symbol)) {
      if (contract.access_source) {
        diagnostics_.reject(
            unit_, contract.access_source,
            "access bounds require an ordinary callable signature");
      }
    }
  }
  BoundStagedSignature staged_signature;
  if (kernel) {
    for (auto* parameter : parameters) {
      types.append_kernel_parameter(types.unqualified(parameter->type()),
                                    definition, arguments);
    }
    if (kernel_roots_.contains(symbol->canonical())) {
      record_kernel_descriptor(symbol, types, definition);
    }
    if (auto* configuration = launches_.configuration_function(symbol)) {
      // A kernel template can claim its configuration after root selection.
      if (callees_.contains({configuration, ImplicitObjectABI::None})) {
        diagnostics_.reject(
            unit_, definition,
            "kernel configuration function was also selected as an ordinary "
            "callable");
      }
      target_definitions_.reject_launch_configuration_function(configuration);
      launch_configuration =
          launches_.bind_configuration(configuration, definition, types);
    }
  } else if (command_program) {
    launches_.reject_ordinary_function(symbol);
    staged_signature = command_programs_.bind(
        symbol, types, definition, builder,
        has_predicates ? SignatureIdentityRequirement::Required
                       : SignatureIdentityRequirement::DependentTypes);
    predicates = function_contracts_.bind(
        symbol, types, staged_signature.source_identities,
        FunctionContractSignature::Flattened, definition);
  } else if (pipeline) {
    launches_.reject_ordinary_function(symbol);
    staged_signature = pipeline_contracts_.bind(
        symbol, types, definition, builder,
        has_predicates ? SignatureIdentityRequirement::Required
                       : SignatureIdentityRequirement::DependentTypes);
    predicates = function_contracts_.bind(
        symbol, types, staged_signature.source_identities,
        FunctionContractSignature::Flattened, definition);
  } else if (adapts_template_inputs) {
    auto adapted = bind_template_signature(
        types,
        cxx::type_cast<cxx::FunctionType>(template_family->function->type()),
        signature, definition, builder, has_predicates);
    arguments.assign(adapted.native.types.begin(),
                     adapted.native.types.begin() + adapted.argument_count);
    results.assign(adapted.native.types.begin() + adapted.argument_count,
                   adapted.native.types.end());
    predicates = function_contracts_.bind(
        symbol, types, adapted.source_identities,
        FunctionContractSignature::Flattened, definition);
    callable_signature = std::move(adapted.native);
  } else if (!check_case && !check_scenario) {
    callable_signature = bind_callable_signature(
        instance, definition, types, builder, arguments, results, predicates);
  }
  loom_op_t* op;
  if (check_case) {
    launches_.reject_ordinary_function(symbol);
    check(loom_check_case_build(
        builder, LOOM_CHECK_CASE_BUILD_FLAG_HAS_VISIBILITY,
        LOOM_CHECK_VISIBILITY_PUBLIC,
        callees_.at({symbol->canonical(), instance.receiver_abi}),
        locations.get(definition), &op));
  } else if (check_scenario) {
    launches_.reject_ordinary_function(symbol);
    std::array<loom_type_t, 2> configuration_arguments = {};
    loom_check_scenario_build_flags_t flags =
        LOOM_CHECK_SCENARIO_BUILD_FLAG_HAS_VISIBILITY;
    int64_t configuration_count = 0;
    size_t configuration_argument_count = 0;
    if (scenario->second.configuration_count) {
      if (parameters.size() != 2 ||
          !types.is_index(parameters[0]->type(), definition)) {
        diagnostics_.reject(unit_, scenario->second.source,
                            "configured check_scenario first parameter must be "
                            "loom::check::ordinal");
      }
      auto entropy_type = types.get(parameters[1]->type(), definition);
      auto entropy_name = loom_type_is_dialect(entropy_type)
                              ? loom_type_dialect_name_id(entropy_type)
                              : LOOM_STRING_ID_INVALID;
      if (entropy_name == LOOM_STRING_ID_INVALID ||
          !iree_string_view_equal(
              loom_string_table_get(&module_->strings, entropy_name),
              IREE_SV("check.entropy"))) {
        diagnostics_.reject(
            unit_, scenario->second.source,
            "configured check_scenario second parameter must be "
            "loom::check::entropy");
      }
      flags |= LOOM_CHECK_SCENARIO_BUILD_FLAG_HAS_CONFIGURATION_COUNT;
      configuration_count = *scenario->second.configuration_count;
      configuration_arguments = {loom_type_scalar(LOOM_SCALAR_TYPE_INDEX),
                                 entropy_type};
      configuration_argument_count = configuration_arguments.size();
    }
    check(loom_check_scenario_build(
        builder, flags, LOOM_CHECK_VISIBILITY_PUBLIC,
        callees_.at({symbol->canonical(), instance.receiver_abi}),
        configuration_count, configuration_arguments.data(),
        configuration_argument_count, locations.get(definition), &op));
  } else if (command_program) {
    const auto target = target_definitions_.reference(symbol);
    loom_command_def_build_flags_t flags = 0;
    if (exported_.contains(symbol)) {
      flags |= LOOM_COMMAND_DEF_BUILD_FLAG_HAS_VISIBILITY;
    }
    if (annotated(symbol, "retain")) {
      flags |= LOOM_COMMAND_DEF_BUILD_FLAG_HAS_RETAIN;
    }
    if (loom_symbol_ref_is_valid(target)) {
      flags |= LOOM_COMMAND_DEF_BUILD_FLAG_HAS_TARGET;
    }
    if (!predicates.empty()) {
      flags |= LOOM_COMMAND_DEF_BUILD_FLAG_HAS_PREDICATES;
    }
    if (!requirements.empty()) {
      flags |= LOOM_COMMAND_DEF_BUILD_FLAG_HAS_REQUIRES;
    }
    check(loom_command_def_build(
        builder, flags,
        exported_.contains(symbol) ? LOOM_COMMAND_VISIBILITY_PUBLIC : 0,
        annotated(symbol, "retain") ? LOOM_COMMAND_RETAIN_RETAIN : 0, target,
        callees_.at({symbol->canonical(), instance.receiver_abi}),
        staged_signature.specialization_types.data(),
        staged_signature.specialization_types.size(),
        staged_signature.binding_types.data(),
        staged_signature.binding_types.size(),
        loom_make_parameterized_attr_array(requirements.data(),
                                           requirements.size()),
        predicates.data(), predicates.size(), locations.get(definition), &op));
  } else if (pipeline) {
    const auto target = target_definitions_.reference(symbol);
    loom_pipeline_def_build_flags_t flags = 0;
    if (pipeline_contracts_.has_kernel_scope(symbol)) {
      flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_SCOPE;
    }
    if (exported_.contains(symbol)) {
      flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_VISIBILITY;
    }
    if (annotated(symbol, "retain")) {
      flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_RETAIN;
    }
    if (loom_symbol_ref_is_valid(target)) {
      flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_TARGET;
    }
    if (!predicates.empty()) {
      flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_PREDICATES;
    }
    if (!requirements.empty()) {
      flags |= LOOM_PIPELINE_DEF_BUILD_FLAG_HAS_REQUIRES;
    }
    check(loom_pipeline_def_build(
        builder, flags, LOOM_PIPELINE_SCOPE_KERNEL,
        exported_.contains(symbol) ? LOOM_PIPELINE_VISIBILITY_PUBLIC : 0,
        annotated(symbol, "retain") ? LOOM_PIPELINE_RETAIN_RETAIN : 0, target,
        callees_.at({symbol->canonical(), instance.receiver_abi}),
        staged_signature.specialization_types.data(),
        staged_signature.specialization_types.size(),
        staged_signature.binding_types.data(),
        staged_signature.binding_types.size(),
        loom_make_parameterized_attr_array(requirements.data(),
                                           requirements.size()),
        predicates.data(), predicates.size(), locations.get(definition), &op));
  } else if (kernel) {
    if (!returns_void) {
      diagnostics_.reject(unit_, definition, "kernel must return void");
    }
    auto callee = callees_.at({symbol->canonical(), instance.receiver_abi});
    auto target = target_definitions_.reference(symbol);
    auto name_id = module_->symbols.entries[callee.symbol_id].name_id;
    size_t configuration_identity_count = 0;
    bool configuration_requires_binding = false;
    if (launch_configuration) {
      for (const auto* workload : launch_configuration->workloads) {
        configuration_identity_count +=
            types.partition(workload, definition).component_count;
        configuration_requires_binding |=
            types.requires_binding(workload, definition);
      }
    }
    std::vector<loom_value_id_t> kernel_identities;
    if (configuration_requires_binding || has_predicates) {
      kernel_identities.resize(configuration_identity_count +
                               (has_predicates ? arguments.size() : 0));
      if (!kernel_identities.empty()) {
        check(loom_builder_reserve_values(builder, kernel_identities.size(),
                                          kernel_identities.data()));
      }
      if (launch_configuration) {
        configuration_signature = bind_signature_to(
            types, launch_configuration->workloads, definition,
            std::span<const loom_value_id_t>(kernel_identities)
                .first(configuration_identity_count));
      }
    } else if (launch_configuration) {
      configuration_signature = bind_signature(
          types, launch_configuration->workloads, definition, builder);
    }
    std::span<const loom_type_t> configuration_arguments =
        launch_configuration ? std::span(configuration_signature.types)
                             : std::span<const loom_type_t>{};
    if (has_predicates) {
      predicates = function_contracts_.bind(
          symbol, types,
          std::span<const loom_value_id_t>(kernel_identities)
              .subspan(configuration_identity_count),
          FunctionContractSignature::Kernel, definition);
    }
    const bool link_once = symbol->canonical()->isInline();
    check(loom_kernel_def_build(
        builder,
        (loom_symbol_ref_is_valid(target)
             ? LOOM_KERNEL_DEF_BUILD_FLAG_HAS_TARGET
             : 0) |
            (link_once ? LOOM_KERNEL_DEF_BUILD_FLAG_HAS_LINKAGE : 0) |
            (annotated(symbol, "retain") ? LOOM_KERNEL_DEF_BUILD_FLAG_HAS_RETAIN
                                         : 0) |
            (requirements.empty() ? 0
                                  : LOOM_KERNEL_DEF_BUILD_FLAG_HAS_REQUIRES) |
            (predicates.empty() ? 0
                                : LOOM_KERNEL_DEF_BUILD_FLAG_HAS_PREDICATES),
        link_once ? LOOM_SYMBOL_LINKAGE_LINK_ONCE : 0,
        annotated(symbol, "retain") ? LOOM_KERNEL_RETAIN_RETAIN : 0, target,
        LOOM_STRING_ID_INVALID,
        /*export_linkage=*/0, callee, configuration_arguments.data(),
        configuration_arguments.size(),
        loom_make_parameterized_attr_array(requirements.data(),
                                           requirements.size()),
        arguments.data(), arguments.size(), predicates.data(),
        predicates.size(), locations.get(definition), &op));
    auto saved =
        loom_builder_enter_region(builder, op, loom_kernel_def_config(op));
    auto spelling = loom_string_table_get(&module_->strings, name_id);
    launches_.build(symbol, {spelling.data, spelling.size}, names_, builder,
                    locations.get(definition));
    loom_builder_restore(builder, saved);
  } else if (template_definition) {
    launches_.reject_ordinary_function(symbol);
    const auto& family = *template_family;
    auto target = target_definitions_.reference(symbol);
    bool is_device = annotated(family.function, "device");
    loom_template_def_build_flags_t flags = 0;
    if (is_device) {
      flags |= LOOM_TEMPLATE_DEF_BUILD_FLAG_HAS_CC;
    }
    if (annotated(symbol, "retain")) {
      flags |= LOOM_TEMPLATE_DEF_BUILD_FLAG_HAS_RETAIN;
    }
    if (loom_symbol_ref_is_valid(target)) {
      flags |= LOOM_TEMPLATE_DEF_BUILD_FLAG_HAS_TARGET;
    }
    if (template_definition->priority) {
      flags |= LOOM_TEMPLATE_DEF_BUILD_FLAG_HAS_PRIORITY;
    }
    if (!predicates.empty()) {
      flags |= LOOM_TEMPLATE_DEF_BUILD_FLAG_HAS_PREDICATES;
    }
    if (!requirements.empty()) {
      flags |= LOOM_TEMPLATE_DEF_BUILD_FLAG_HAS_REQUIRES;
    }
    check(loom_template_def_build(
        builder, flags, family.reference, /*visibility=*/0,
        annotated(symbol, "retain") ? LOOM_TEMPLATE_RETAIN_RETAIN : 0,
        is_device ? LOOM_TEMPLATE_CC_DEVICE : 0,
        /*effect_contract=*/0, /*temperature=*/0, target,
        loom_make_parameterized_attr_array(requirements.data(),
                                           requirements.size()),
        template_definition->priority.value_or(0),
        callees_.at({symbol->canonical(), instance.receiver_abi}),
        arguments.data(), arguments.size(),
        /*signature_flags=*/iree_const_byte_span_empty(), results.data(),
        results.size(), nullptr, 0, predicates.data(), predicates.size(),
        locations.get(definition), &op));
  } else {
    launches_.reject_ordinary_function(symbol);
    const auto target = target_definitions_.reference(symbol);
    const bool link_once =
        exported_.contains(symbol) && symbol->canonical()->isInline();
    const bool requires_inline = requires_inline_expansion(symbol);
    const loom_inline_policy_t inline_policy =
        requires_inline ? LOOM_INLINE_POLICY_INLINE
                        : source_inline_policy(symbol);
    const uint8_t temperature = source_temperature(symbol);
    const loom_attribute_t source_signature =
        requires_inline ? loom_attr_absent()
                        : build_c_source_signature(unit_, diagnostics_, module_,
                                                   symbol, definition, types);
    check(loom_func_def_build(
        builder,
        (annotated(symbol, "device") ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_CC : 0) |
            (exported_.contains(symbol)
                 ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_VISIBILITY
                 : 0) |
            (annotated(symbol, "retain") ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_RETAIN
                                         : 0) |
            (inline_policy != LOOM_INLINE_POLICY_UNSPECIFIED
                 ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_INLINE_POLICY
                 : 0) |
            (temperature != 0 ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_TEMPERATURE : 0) |
            (link_once ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_LINKAGE : 0) |
            (loom_symbol_ref_is_valid(target)
                 ? LOOM_FUNC_DEF_BUILD_FLAG_HAS_TARGET
                 : 0) |
            (requirements.empty() ? 0 : LOOM_FUNC_DEF_BUILD_FLAG_HAS_REQUIRES) |
            (predicates.empty() ? 0 : LOOM_FUNC_DEF_BUILD_FLAG_HAS_PREDICATES) |
            (callable_signature.signature_flags.empty()
                 ? 0
                 : LOOM_FUNC_DEF_BUILD_FLAG_HAS_SIGNATURE_FLAGS),
        exported_.contains(symbol) ? LOOM_FUNC_VISIBILITY_PUBLIC : 0,
        link_once ? LOOM_SYMBOL_LINKAGE_LINK_ONCE : 0,
        annotated(symbol, "retain") ? LOOM_FUNC_RETAIN_RETAIN : 0,
        annotated(symbol, "device") ? LOOM_FUNC_CC_DEVICE : 0,
        /*effect_contract=*/0, temperature, inline_policy, target,
        source_signature, 0, {}, 0, {},
        callees_.at({symbol->canonical(), instance.receiver_abi}),
        arguments.data(), arguments.size(),
        iree_make_const_byte_span(callable_signature.signature_flags.data(),
                                  callable_signature.signature_flags.size()),
        results.data(), results.size(), nullptr, 0,
        loom_make_parameterized_attr_array(requirements.data(),
                                           requirements.size()),
        predicates.data(), predicates.size(), locations.get(definition), &op));
  }
  auto* region = check_case            ? loom_check_case_body(op)
                 : check_scenario      ? loom_check_scenario_body(op)
                 : command_program     ? loom_command_def_body(op)
                 : pipeline            ? loom_pipeline_def_body(op)
                 : kernel              ? loom_kernel_def_body(op)
                 : template_definition ? loom_template_def_body(op)
                                       : loom_func_def_body(op);
  FunctionBody function_body = {
      definition,
      body ? body->statement : nullptr,
      op,
      region,
      signature->returnType(),
      check_case            ? FunctionKind::CheckCase
      : check_scenario      ? FunctionKind::CheckScenario
      : command_program     ? FunctionKind::CommandProgram
      : pipeline            ? FunctionKind::Pipeline
      : kernel              ? FunctionKind::Kernel
      : template_definition ? FunctionKind::TemplateDefinition
                            : FunctionKind::Ordinary,
      parameter_contracts,
      indirect_parameters(symbol),
      implicit_object(instance, definition),
      control_flow(symbol),
      (command_program || pipeline) ? staged_signature.projection : nullptr,
      adapts_template_inputs ? template_family->function : nullptr,
  };
  std::optional<FunctionBody> configuration;
  if (launch_configuration) {
    configuration = FunctionBody{
        launch_configuration->source,
        launch_configuration->body,
        op,
        loom_kernel_def_config(op),
        launch_configuration->result_type,
        launch_configuration->kind == LaunchConfigurationKind::Clustered
            ? FunctionKind::ClusteredLaunchConfiguration
            : FunctionKind::LaunchConfiguration,
        {},
        {},
        std::nullopt,
        nullptr,
    };
  }
  return {function_body, configuration};
}

}  // namespace loom::cxx_import
