// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOM_IMPORT_CXX_BINDING_INTRINSICS_H_
#define LOOM_IMPORT_CXX_BINDING_INTRINSICS_H_

#include <cxx/attributes.h>
#include <cxx/symbols_fwd.h>

#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <variant>

#include "loom/import/cxx/binding/assembly.h"
#include "loom/import/cxx/binding/async.h"
#include "loom/import/cxx/binding/atomic.h"
#include "loom/import/cxx/binding/buffer.h"
#include "loom/import/cxx/binding/channel.h"
#include "loom/import/cxx/binding/check.h"
#include "loom/import/cxx/binding/command.h"
#include "loom/import/cxx/binding/decode.h"
#include "loom/import/cxx/binding/encoding.h"
#include "loom/import/cxx/binding/fragment.h"
#include "loom/import/cxx/binding/function_contracts.h"
#include "loom/import/cxx/binding/index_values.h"
#include "loom/import/cxx/binding/kernel.h"
#include "loom/import/cxx/binding/kernel_launch.h"
#include "loom/import/cxx/binding/launch.h"
#include "loom/import/cxx/binding/math.h"
#include "loom/import/cxx/binding/numeric_conversion.h"
#include "loom/import/cxx/binding/object.h"
#include "loom/import/cxx/binding/operation_projection.h"
#include "loom/import/cxx/binding/pipeline.h"
#include "loom/import/cxx/binding/pipeline_contracts.h"
#include "loom/import/cxx/binding/refinement.h"
#include "loom/import/cxx/binding/scalar_bindings.h"
#include "loom/import/cxx/binding/shaped.h"
#include "loom/import/cxx/binding/target.h"
#include "loom/import/cxx/binding/template_apply.h"
#include "loom/import/cxx/binding/vector_arithmetic.h"
#include "loom/import/cxx/binding/vector_memory.h"
#include "loom/import/cxx/binding/view.h"
#include "loom/import/cxx/source/source.h"
#include "loom/import/cxx/value/types.h"

namespace loom::cxx_import {

class SymbolNames;
class Locations;
class Scalars;
class Vectors;

// Result of one operation binding that has already claimed a source call.
// Void intrinsics have no value; absence never means that the call was missed.
struct IntrinsicCallResult {
  // Emitted source value, absent for a handled void operation.
  std::optional<Value> value;
};

// Admits an operation and its type-independent selectors at each annotated
// declaration. Ordinary declarations and first uses of template instances
// bind that operation to a concrete signature. Later uses share the binding.
class Intrinsics {
 public:
  struct TemplateFamily {
    // Module-local reference shared by declarations, applications, and
    // providers.
    loom_symbol_ref_t reference;
    // Canonical source declaration owning the exact C++ signature.
    cxx::FunctionSymbol* function;
  };

  struct ScalarOperation {
    // Immutable generated binding for this source declaration.
    const loom_cxx_scalar_binding_t* scalar;
    // Explicit source permissions in addition to invocation permissions.
    uint8_t flags = 0;

    bool operator==(const ScalarOperation& other) const = default;
  };
  struct ScalarBinding {
    // Operation and permissions admitted independently of the concrete type.
    ScalarOperation operation;
    // Source-selected variable representation within the admitted category.
    loom_type_t type;
    // Retained source result shape, including nominal record identity.
    const Partition* result;

    bool equivalent(const ScalarBinding& other) const {
      return operation == other.operation &&
             loom_type_equal(type, other.type) && result == other.result;
    }
  };
  using Binding = std::variant<
      ScalarBinding, ShapedIntrinsic, RefinementIntrinsic, EncodingIntrinsic,
      DecodeIntrinsic, FragmentIntrinsic, BufferIntrinsic, ViewIntrinsic,
      ChannelIntrinsic, VectorArithmeticIntrinsic, VectorMemoryIntrinsic,
      AsyncIntrinsic, AtomicIntrinsic, FenceIntrinsic,
      KernelCollectiveIntrinsic, SubgroupShuffleIntrinsic, BarrierIntrinsic,
      TargetIntrinsic, AssemblyIntrinsic, TemplateApplyIntrinsic,
      CheckIntrinsic, KernelLaunchIntrinsic, CommandLaunchIntrinsic,
      CommandParameterIntrinsic, PipelineMemoryIntrinsic,
      PipelineComposeIntrinsic, AddressIntrinsic, NumericConversionIntrinsic,
      MathOutputIntrinsic, ObjectIntrinsic>;

  Intrinsics(cxx::TranslationUnit& unit, Diagnostics& diagnostics, Types& types,
             Scalars& scalars, Vectors& vectors, Locations& locations,
             SymbolNames& names, LaunchContracts& launches,
             CommandPrograms& command_programs,
             PipelineContracts& pipeline_contracts,
             FunctionContracts& function_contracts, loom_module_t* module);
  ~Intrinsics();
  Intrinsics(const Intrinsics&) = delete;
  Intrinsics& operator=(const Intrinsics&) = delete;

  // Admits raw attribute arguments before the frontend's string-only semantic
  // attribute map can erase unsupported arguments or duplicate bindings.
  void declaration(cxx::FunctionSymbol* function,
                   cxx::List<cxx::AttributeSpecifierAST*>* attributes,
                   cxx::AST* owner);

  // Returns an admitted check operation, or null for another declaration.
  // Check-body translation owns its source constants and emission.
  const CheckIntrinsic* check_binding(cxx::FunctionSymbol* function,
                                      cxx::AST* owner);

  // Returns an admitted explicit kernel launch, or null for another
  // declaration. Check and command bodies consume the same source contract.
  const KernelLaunchIntrinsic* kernel_launch_binding(
      cxx::FunctionSymbol* function, cxx::AST* owner);

  // Returns an admitted explicit command-program launch, or null for another
  // declaration.
  const CommandLaunchIntrinsic* command_launch_binding(
      cxx::FunctionSymbol* function, cxx::AST* owner);

  // Resolves a concrete operation once for call admission. The returned binding
  // remains stable until this invocation ends, including across nested calls.
  // NULL means an ordinary source function rather than an owned operation.
  Binding* lookup(cxx::FunctionSymbol* function, cxx::AST* owner);

  // Admits a reached builtin or bodyless C math declaration into the same
  // binding cache. Functions owns exclusion of authored definitions and
  // explicit imports/symbols. Null means an ordinary external declaration.
  Binding* bind_math(cxx::FunctionSymbol* function, cxx::AST* owner);

  // Resolves and materializes a LOOM_TEMPLATE_DECL family for a bodyful
  // provider. Other source functions diagnose at the provider annotation.
  TemplateFamily bind_template_family(cxx::FunctionSymbol* function,
                                      cxx::AST* owner, loom_builder_t* builder);

  // Emits an ordinary concrete operation using source-preserving values.
  // Assembly literals and check expectations are handled by their source
  // owners.
  IntrinsicCallResult call(const Binding& binding,
                           std::span<const Value> arguments, ValueArena& arena,
                           Storage& storage, cxx::AST* owner,
                           uint8_t math_flags, loom_builder_t* builder,
                           loom_location_id_t location);

 private:
  // Shared type-independent admission result for ordinary declarations and
  // template patterns. Source arguments remain available at specialization.
  using Operation =
      std::variant<OperationProjection, ScalarOperation,
                   ShapedIntrinsic::Operation,
                   VectorArithmeticIntrinsic::Operation,
                   EncodingIntrinsic::Family, TemplateApplyIntrinsic::Family*>;

  struct TemplateBinding {
    // Immutable source binding interned by the owning translation unit.
    const cxx::Attribute* attribute;
    // Operation selected before the source types are concrete.
    Operation operation;
  };

  Operation admit(cxx::FunctionSymbol* function,
                  const cxx::Attribute& attribute, cxx::AST* owner);
  Binding resolve(const Operation& operation, cxx::FunctionSymbol* function,
                  const cxx::Attribute& attribute, cxx::AST* owner);
  ScalarOperation resolve_scalar_operation(
      const loom_cxx_scalar_binding_t* scalar, const cxx::Attribute& attribute,
      cxx::AST* owner);
  ScalarBinding resolve_scalar(ScalarOperation operation,
                               const cxx::FunctionType* signature,
                               cxx::AST* owner);
  TemplateApplyIntrinsic::Family* intern_template_family(
      std::string_view spelling, cxx::AST* owner);
  Binding* concrete_binding(cxx::FunctionSymbol* function, cxx::AST* owner);

  // Invocation-owned frontend supplying canonical semantic types.
  cxx::TranslationUnit& unit_;
  // Invocation-owned diagnostic boundary for source rejection.
  Diagnostics& diagnostics_;
  // Invocation-owned source type projection shared with ordinary translation.
  Types& types_;
  // Scalar numeric conversion builder shared with ordinary expressions.
  Scalars& scalars_;
  // Vector numeric conversion builder shared with ordinary expressions.
  Vectors& vectors_;
  // Invocation-owned source provenance retained by family declarations.
  Locations& locations_;
  // Shared output namespace preventing external-family/callable collisions.
  SymbolNames& names_;
  // Source launch contracts supplying configured-kernel workload signatures.
  LaunchContracts& launches_;
  // Source/native command signature projections shared with call emission.
  CommandPrograms& command_programs_;
  // External kernel-scoped pipeline contracts shared with launch emission.
  PipelineContracts& pipeline_contracts_;
  // Callable predicates projected onto lazy template family declarations.
  FunctionContracts& function_contracts_;
  // Invocation-owned output module interning static source specifications.
  loom_module_t* module_;
  // Validated bindings indexed by canonical semantic function symbol.
  std::unordered_map<cxx::FunctionSymbol*, Binding> bindings_;
  // Template source contracts indexed by admitted primary declaration.
  std::unordered_map<cxx::FunctionSymbol*, TemplateBinding> template_bindings_;
  // Family names borrow frontend attribute storage for the lifetime of the
  // invocation. Each linked name is interned once in the output module.
  std::unordered_map<std::string_view, TemplateApplyIntrinsic::Family>
      template_families_;
};

}  // namespace loom::cxx_import

#endif  // LOOM_IMPORT_CXX_BINDING_INTRINSICS_H_
