// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/runtime/program/program.h"

#include <array>
#include <cstring>
#include <memory>
#include <utility>

#include "iree/base/tooling/flags.h"
#include "iree/hal/vm/types.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/vm/buffer.h"
#include "iree/vm/error.h"
#include "iree/vm/module_test_util.h"
#include "iree/vm/sync.h"
#include "loom/model/card.h"
#include "loom/runtime/program/input.h"
#include "loom/runtime/program/package.h"
#include "loomc/iree.h"
#include "loomc/target/vm.h"

IREE_FLAG(string, binding_source, "", "Source-defined host binding contracts.");

namespace {

using iree::testing::status::StatusIs;

void ExpectInvalidContract(iree_status_t raw_status, const char* message,
                           const char* detail = nullptr) {
  const iree::Status status(std::move(raw_status));
  EXPECT_THAT(status, StatusIs(iree::StatusCode::kInvalidArgument));
  EXPECT_THAT(status.ToString(), ::testing::HasSubstr(message));
  if (detail) {
    EXPECT_THAT(status.ToString(), ::testing::HasSubstr(detail));
  }
}

iree_vm_signature_type_t Scalar(iree_vm_scalar_type_t type) {
  return {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_SCALAR,
      .value = {.scalar = type},
  };
}

iree_vm_signature_type_t Reference(iree_vm_ref_type_t type) {
  return {
      .kind = IREE_VM_SIGNATURE_TYPE_KIND_REF,
      .value = {.ref = type},
  };
}

class ProgramTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(iree_status_from_loomc(loomc_target_environment_create_vm(
        loomc_allocator_from_iree(host_allocator_), &target_environment_)));
    IREE_ASSERT_OK(
        iree_vm_environment_allocate(host_allocator_, &environment_));
    IREE_ASSERT_OK(iree_vm_ref_types_resolve(
        iree_vm_environment_lookup_ref_type_table(environment_, IREE_SV("vm")),
        &vm_types_));
    const iree_vm_ref_type_table_t* table = nullptr;
    IREE_ASSERT_OK(iree_hal_vm_register_types(environment_, &table));
    IREE_ASSERT_OK(iree_hal_vm_types_resolve(table, &hal_types_));
    IREE_ASSERT_OK(loom_runtime_input_module_create(environment_, nullptr,
                                                    host_allocator_, &input_));
    const iree_string_view_t roots[] = {
        IREE_SVL("scalars"),     IREE_SVL("references"), IREE_SVL("empty"),
        IREE_SVL("uppercase"),   IREE_SVL("diagnostic"), IREE_SVL("delayed"),
        IREE_SVL("select_input")};
    const loom_runtime_sources_t sources = {.base_directory = IREE_SV(".")};
    IREE_ASSERT_OK(loom_runtime_program_allocate(
        target_environment_, environment_, &sources,
        iree_make_cstring_view(FLAG_binding_source), IREE_ARRAYSIZE(roots),
        roots, {&input_, 1}, &compilation_, host_allocator_, &program_));
  }

  void TearDown() override {
    loom_runtime_program_free(program_);
    iree_vm_module_release(input_);
    iree_vm_environment_free(environment_);
    loomc_target_environment_release(target_environment_);
  }

  iree_status_t Bind(iree_string_view_t name,
                     iree_vm_signature_type_span_t arguments,
                     iree_vm_signature_type_span_t results) {
    const loom_runtime_program_binding_t binding = {name, arguments, results,
                                                    &function_};
    return loom_runtime_program_bind_service(program_, 1, &binding);
  }

  // Host memory owning the actual JIT, linked program, and native capability.
  const iree_allocator_t host_allocator_ = iree_allocator_system();
  // Explicit VM-only grammar for the source-defined binding fixtures.
  loomc_target_environment_t* target_environment_ = nullptr;
  // Canonical reference namespace outliving every module and returned value.
  iree_vm_environment_t* environment_ = nullptr;
  // Builtin VM identities used by the host call contract.
  iree_vm_ref_types_t vm_types_ = {};
  // HAL identities, with no device or GPU allocation required by these tests.
  iree_hal_vm_types_t hal_types_ = {};
  // Real native assertion capability proving binding does not execute exports.
  iree_vm_module_t* input_ = nullptr;
  // JIT diagnostics owned independently from the program.
  loom_runtime_compilation_report_t compilation_ = {};
  // Source-defined bytecode and invocation under test.
  loom_runtime_program_t* program_ = nullptr;
  // Last successful binding; failed binding must leave it untouched.
  iree_vm_function_t function_ = {};
};

TEST_F(ProgramTest, CardRolesNeverFallBackToBareExports) {
  constexpr char card_json[] = R"json({
    "schema_version": 1,
    "model": {"id": "fixture/text", "name": "Text fixture"},
    "programs": {"source": {"inputs": ["prepare.loom"], "libraries": []}},
    "services": {"chat": {"kind": "text", "version": 1}},
    "variants": {"small": {"services": {"chat": {"programs": ["source"]}}}}
  })json";
  constexpr char source[] = "func.def public @prepare() { func.return }";
  const loom_runtime_package_file_t file = {
      IREE_SV("prepare.loom"),
      iree_make_const_byte_span(source, sizeof(source) - 1)};
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"), 1, &file,
                                             host_allocator_, &package));
  std::unique_ptr<loom_runtime_package_t,
                  decltype(&loom_runtime_package_release)>
      package_owner(package, loom_runtime_package_release);
  loom_model_card_t* card = nullptr;
  IREE_ASSERT_OK(loom_model_card_parse(iree_make_cstring_view(card_json),
                                       nullptr, host_allocator_, &card));
  std::unique_ptr<loom_model_card_t, decltype(&loom_model_card_release)>
      card_owner(card, loom_model_card_release);
  const loom_runtime_sources_t card_sources = {
      .package = package,
      .card = card,
  };
  const iree_string_view_t role = IREE_SV("prepare");
  iree_vm_module_t* module = nullptr;
  // The exact-name API proves the bare export exists in this same provider set.
  IREE_ASSERT_OK(loom_runtime_program_compile(
      target_environment_, environment_, &card_sources, {}, 1, &role,
      &compilation_, host_allocator_, &module));
  std::unique_ptr<iree_vm_module_t, decltype(&iree_vm_module_release)>
      module_owner(module, iree_vm_module_release);
  loom_runtime_program_t* program = nullptr;
  IREE_ASSERT_OK(loom_runtime_program_link_service(module, card, nullptr,
                                                   iree_vm_module_span_empty(),
                                                   host_allocator_, &program));
  iree_vm_function_t function = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_NOT_FOUND,
      loom_runtime_program_lookup_service(program, role, &function));
  IREE_ASSERT_OK(loom_runtime_program_lookup(program, role, &function));
  loom_runtime_program_free(program);
  module_owner.reset();
  module = nullptr;
  iree::Status status = loom_runtime_program_compile_service(
      target_environment_, environment_, &card_sources, {}, 1, &role, {},
      &compilation_, host_allocator_, &module);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(module, nullptr);
  iree_vm_module_release(module);
}

TEST_F(ProgramTest, UnconfiguredProviderNamesMissingImporter) {
  constexpr char kCard[] = R"json({
    "schema_version": 1,
    "model": {"id": "fixture/foreign", "name": "Foreign provider fixture"},
    "programs": {"source": {
      "inputs": [{"path": "program.source", "format": "missing"}],
      "libraries": []
    }},
    "services": {"test": {"kind": "test", "version": 1}},
    "variants": {"default": {"services": {"test": {
      "programs": ["source"]
    }}}}
  })json";
  loom_model_card_t* card = nullptr;
  IREE_ASSERT_OK(loom_model_card_parse(iree_make_cstring_view(kCard), nullptr,
                                       host_allocator_, &card));
  std::unique_ptr<loom_model_card_t, decltype(&loom_model_card_release)>
      card_owner(card, loom_model_card_release);
  const loom_runtime_sources_t sources = {.card = card};
  const iree_string_view_t root = IREE_SV("answer");
  iree_vm_module_t* module = nullptr;
  iree::Status status = loom_runtime_program_compile(
      target_environment_, environment_, &sources, {}, 1, &root, &compilation_,
      host_allocator_, &module);
  EXPECT_THAT(status, StatusIs(iree::StatusCode::kUnimplemented));
  EXPECT_THAT(status.ToString(),
              ::testing::HasSubstr(
                  "input format 'missing' is not linked into this tool"));
  EXPECT_EQ(module, nullptr);
}

TEST_F(ProgramTest, ComponentAbiSurvivesCompileLinkLookupAndBinding) {
  for (int version : {0, 1, 7}) {
    const std::string component =
        version ? "\"version\":" + std::to_string(version) : "";
    const std::string card_json =
        R"({"schema_version":1,
      "model":{"id":"fixture/text","name":"Fixture"},
      "programs":{"all":{"inputs":["bundle.loom"],"libraries":[]}},
      "services":{"chat":{"kind":"text","version":2,"components":{"image":{)" +
        component +
        R"(}}}},"variants":{"only":{"services":{"chat":{"programs":["all"]}}}}})";
    const std::string name =
        "text_image_prepare" + (version ? "_v" + std::to_string(version) : "");
    const std::string source =
        "func.def public @text_prepare_v2() { func.return }\n"
        "func.def public @" +
        name +
        "() -> (i32) { %value = scalar.constant 7 : i32 func.return %value : "
        "i32 }";
    const loom_runtime_package_file_t file = {
        IREE_SV("bundle.loom"),
        iree_make_const_byte_span(source.data(), source.size())};
    loom_runtime_package_t* package = nullptr;
    IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"), 1, &file,
                                               host_allocator_, &package));
    std::unique_ptr<loom_runtime_package_t,
                    decltype(&loom_runtime_package_release)>
        package_owner(package, loom_runtime_package_release);
    loom_model_card_t* card = nullptr;
    IREE_ASSERT_OK(
        loom_model_card_parse(iree_make_cstring_view(card_json.c_str()),
                              nullptr, host_allocator_, &card));
    std::unique_ptr<loom_model_card_t, decltype(&loom_model_card_release)>
        card_owner(card, loom_model_card_release);
    const loom_runtime_sources_t sources = {
        .package = package,
        .card = card,
        .component = loom_model_selection_component(
            loom_model_card_selection(card), IREE_SV("image")),
    };
    const iree_string_view_t role = IREE_SV("prepare");
    loom_runtime_program_free(program_);
    program_ = nullptr;
    IREE_ASSERT_OK(loom_runtime_program_allocate_service(
        target_environment_, environment_, &sources, {}, 1, &role,
        iree_vm_module_span_empty(), &compilation_, host_allocator_,
        &program_));
    card_owner.reset();
    package_owner.reset();
    IREE_ASSERT_OK(
        loom_runtime_program_lookup_service(program_, role, &function_));
    const auto result_type = Scalar(IREE_VM_SCALAR_TYPE_I32);
    IREE_ASSERT_OK(Bind(role, {}, {&result_type, 1}));
    iree_vm_variant_t result = {};
    IREE_ASSERT_OK(loom_runtime_program_invoke(
        program_, function_, iree_vm_variant_span_empty(), {&result, 1}));
    int32_t value = 0;
    IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &value));
    EXPECT_EQ(value, 7);
  }
}

TEST_F(ProgramTest, ServiceExportUsesDefinitionSurfaceAcrossPeerOrder) {
  constexpr char kRequester[] = R"(
func.decl pure @text_chat_image_limits_v2() -> (i64, i64, i64, i64, i64)
)";
  constexpr char kDefinition[] = R"(
func.def public pure @text_chat_image_limits_v2() -> (i64, i64, i64, i64, i64) {
  %one = scalar.constant 1 : i64
  %two = scalar.constant 2 : i64
  %three = scalar.constant 3 : i64
  %four = scalar.constant 4 : i64
  %five = scalar.constant 5 : i64
  func.return %one, %two, %three, %four, %five : i64, i64, i64, i64, i64
}
)";
  const loom_runtime_package_file_t files[] = {
      {IREE_SV("requester.loom"),
       iree_make_const_byte_span(kRequester, sizeof(kRequester) - 1)},
      {IREE_SV("definition.loom"),
       iree_make_const_byte_span(kDefinition, sizeof(kDefinition) - 1)},
  };
  const iree_string_view_t role = IREE_SV("chat_image_limits");
  const std::array result_types = {
      Scalar(IREE_VM_SCALAR_TYPE_I64), Scalar(IREE_VM_SCALAR_TYPE_I64),
      Scalar(IREE_VM_SCALAR_TYPE_I64), Scalar(IREE_VM_SCALAR_TYPE_I64),
      Scalar(IREE_VM_SCALAR_TYPE_I64)};

  for (bool definition_first : {false, true}) {
    SCOPED_TRACE(definition_first ? "definition-first" : "declaration-first");
    const std::string inputs = definition_first
                                   ? R"(["definition.loom","requester.loom"])"
                                   : R"(["requester.loom","definition.loom"])";
    const std::string card_json =
        R"({"schema_version":1,
      "model":{"id":"fixture/text","name":"Fixture"},
      "programs":{"all":{"inputs":)" +
        inputs +
        R"(,"libraries":[]}},
      "services":{"chat":{"kind":"text","version":2}},
      "variants":{"only":{"services":{"chat":{"programs":["all"]}}}}})";
    loom_runtime_package_t* package = nullptr;
    IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"),
                                               IREE_ARRAYSIZE(files), files,
                                               host_allocator_, &package));
    std::unique_ptr<loom_runtime_package_t,
                    decltype(&loom_runtime_package_release)>
        package_owner(package, loom_runtime_package_release);
    loom_model_card_t* card = nullptr;
    IREE_ASSERT_OK(
        loom_model_card_parse(iree_make_cstring_view(card_json.c_str()),
                              nullptr, host_allocator_, &card));
    std::unique_ptr<loom_model_card_t, decltype(&loom_model_card_release)>
        card_owner(card, loom_model_card_release);
    const loom_runtime_sources_t sources = {
        .package = package,
        .card = card,
    };
    loom_runtime_compilation_report_t report = {};
    loom_runtime_program_t* program = nullptr;
    IREE_ASSERT_OK(loom_runtime_program_allocate_service(
        target_environment_, environment_, &sources, {}, 1, &role,
        iree_vm_module_span_empty(), &report, host_allocator_, &program));
    std::unique_ptr<loom_runtime_program_t,
                    decltype(&loom_runtime_program_free)>
        program_owner(program, loom_runtime_program_free);

    iree_vm_function_t function = {};
    const loom_runtime_program_binding_t binding = {
        role,
        {},
        {result_types.data(), result_types.size()},
        &function,
    };
    IREE_ASSERT_OK(loom_runtime_program_bind_service(program, 1, &binding));
    iree_vm_variant_t results[5] = {};
    IREE_ASSERT_OK(loom_runtime_program_invoke(
        program, function, iree_vm_variant_span_empty(),
        {results, IREE_ARRAYSIZE(results)}));
    for (size_t i = 0; i < IREE_ARRAYSIZE(results); ++i) {
      int64_t value = 0;
      IREE_ASSERT_OK(iree_vm_i64_from_variant(results[i], &value));
      EXPECT_EQ(value, i + 1);
    }
  }
}

TEST_F(ProgramTest, ExactScalarFamiliesMatchOnBothSides) {
  const std::array types = {
      Scalar(IREE_VM_SCALAR_TYPE_I8),       Scalar(IREE_VM_SCALAR_TYPE_I16),
      Scalar(IREE_VM_SCALAR_TYPE_I32),      Scalar(IREE_VM_SCALAR_TYPE_I64),
      Scalar(IREE_VM_SCALAR_TYPE_F8E4M3FN), Scalar(IREE_VM_SCALAR_TYPE_F8E5M2),
      Scalar(IREE_VM_SCALAR_TYPE_F16),      Scalar(IREE_VM_SCALAR_TYPE_BF16),
      Scalar(IREE_VM_SCALAR_TYPE_F32),      Scalar(IREE_VM_SCALAR_TYPE_F64)};
  IREE_ASSERT_OK(Bind(IREE_SV("scalars"), {types.data(), types.size()},
                      {types.data(), types.size()}));
  // Swapping fields of equal size must not be accepted as ABI-compatible.
  for (size_t i = 0; i < types.size(); ++i) {
    auto changed = types;
    changed[i] = types[(i + 1) % types.size()];
    for (bool arguments : {true, false}) {
      SCOPED_TRACE(::testing::Message()
                   << "field=" << i << " arguments=" << arguments);
      const iree_vm_function_t saved = function_;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Bind(IREE_SV("scalars"),
               {arguments ? changed.data() : types.data(), types.size()},
               {arguments ? types.data() : changed.data(), types.size()}));
      EXPECT_EQ(std::memcmp(&saved, &function_, sizeof(saved)), 0);
    }
  }
}

TEST_F(ProgramTest, ArityDiagnosticsIdentifyExportAndSide) {
  const iree_vm_signature_type_t types[] = {Reference(vm_types_.buffer),
                                            Reference(hal_types_.buffer)};
  ExpectInvalidContract(Bind(IREE_SV("references"), {types, 1}, {types, 2}),
                        "model export 'references' argument count mismatch: "
                        "host expects 1, source declares 2");
  ExpectInvalidContract(Bind(IREE_SV("references"), {types, 2}, {types, 1}),
                        "model export 'references' result count mismatch: host "
                        "expects 1, source declares 2");
}

TEST_F(ProgramTest, ReferenceIdentityIncludesNamespaceAndFieldOrder) {
  const iree_vm_signature_type_t types[] = {Reference(vm_types_.buffer),
                                            Reference(hal_types_.buffer)};
  IREE_ASSERT_OK(Bind(IREE_SV("references"), {types, 2}, {types, 2}));
  const iree_vm_signature_type_t swapped[] = {types[1], types[0]};
  ExpectInvalidContract(
      Bind(IREE_SV("references"), {swapped, 2}, {types, 2}),
      "model export 'references' argument 0 type mismatch",
      "host expects ref<hal.buffer>, source declares ref<vm.buffer>");
  ExpectInvalidContract(
      Bind(IREE_SV("references"), {types, 2}, {swapped, 2}),
      "model export 'references' result 0 type mismatch",
      "host expects ref<hal.buffer>, source declares ref<vm.buffer>");
  const iree_vm_signature_type_t scalar[] = {Scalar(IREE_VM_SCALAR_TYPE_I64),
                                             types[1]};
  ExpectInvalidContract(Bind(IREE_SV("references"), {scalar, 2}, {types, 2}),
                        "model export 'references' argument 0 type mismatch",
                        "host expects i64, source declares ref<vm.buffer>");
}

TEST(ProgramBindingTest, PreservesDeclaredReferenceMode) {
  using iree::vm::testing::TableModule;
  using iree::vm::testing::TableModuleDefinition;
  iree_vm_environment_t* environment = nullptr;
  IREE_ASSERT_OK(
      iree_vm_environment_allocate(iree_allocator_system(), &environment));
  std::unique_ptr<iree_vm_environment_t, decltype(&iree_vm_environment_free)>
      environment_owner(environment, iree_vm_environment_free);
  iree_vm_ref_types_t types = {};
  IREE_ASSERT_OK(iree_vm_ref_types_resolve(
      iree_vm_environment_lookup_ref_type_table(environment, IREE_SV("vm")),
      &types));
  const iree_vm_ref_type_t ref_types[] = {types.buffer};
  const iree_vm_module_signature_type_t fields[] = {
      {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_REF, 0},
      {IREE_VM_MODULE_SIGNATURE_TYPE_KIND_PTR, 0},
  };
  const iree_vm_module_callable_type_declaration_t callables[] = {
      {{{fields, 1, 0, 1, 0}, {fields, 1, 0, 1, 0}}, 0, 0, 0},
      {{{fields + 1, 1, 0, 1, 0}, {fields + 1, 1, 0, 1, 0}}, 0, 0, 0},
  };
  const iree_vm_module_export_declaration_t exports[] = {
      {IREE_SV("borrow"), 1, 1, 0}, {IREE_SV("owned"), 0, 0, 0}};
  TableModule module;
  IREE_ASSERT_OK(module.Publish(TableModuleDefinition(IREE_SV("test"), 2)
                                    .WithRefTypes(ref_types)
                                    .WithCallableTypes(callables)
                                    .WithExports(exports)));
  loom_runtime_program_t* program = nullptr;
  IREE_ASSERT_OK(loom_runtime_program_link(module.module(), {},
                                           iree_allocator_system(), &program));
  std::unique_ptr<loom_runtime_program_t, decltype(&loom_runtime_program_free)>
      program_owner(program, loom_runtime_program_free);
  for (const auto name : {IREE_SV("owned"), IREE_SV("borrow")}) {
    const bool owning = iree_string_view_equal(name, IREE_SV("owned"));
    const iree_vm_signature_type_t exact = {
        .kind = static_cast<iree_vm_signature_type_kind_t>(
            owning ? IREE_VM_SIGNATURE_TYPE_KIND_REF
                   : IREE_VM_SIGNATURE_TYPE_KIND_PTR),
        .value = {.ref = types.buffer},
    };
    iree_vm_signature_type_t other = exact;
    other.kind = owning ? IREE_VM_SIGNATURE_TYPE_KIND_PTR
                        : IREE_VM_SIGNATURE_TYPE_KIND_REF;
    iree_vm_function_t function = {};
    loom_runtime_program_binding_t binding = {
        name, {&exact, 1}, {&exact, 1}, &function};
    IREE_ASSERT_OK(loom_runtime_program_bind(program, 1, &binding));
    for (bool argument : {true, false}) {
      binding.arguments.data = argument ? &other : &exact;
      binding.results.data = argument ? &exact : &other;
      ExpectInvalidContract(
          loom_runtime_program_bind(program, 1, &binding),
          owning ? "expects ptr<vm.buffer>, source declares ref<vm.buffer>"
                 : "expects ref<vm.buffer>, source declares ptr<vm.buffer>");
    }
    const iree_vm_signature_type_t callable = {
        .kind = IREE_VM_SIGNATURE_TYPE_KIND_FUNCTION,
        .value = {.callable = {module.module(), 0}},
    };
    binding.arguments.data = &callable;
    binding.results.data = &exact;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                          loom_runtime_program_bind(program, 1, &binding));
  }
}

TEST_F(ProgramTest, OnlyTheDesignatedErrorLeavesTheOrdinaryTuple) {
  const auto name = IREE_SV("diagnostic");
  const iree_vm_signature_type_t condition = Scalar(IREE_VM_SCALAR_TYPE_I32);
  const iree_vm_signature_type_t outputs[] = {Scalar(IREE_VM_SCALAR_TYPE_I64),
                                              Reference(vm_types_.error),
                                              Reference(vm_types_.error)};
  ExpectInvalidContract(Bind(name, {&condition, 1}, {outputs, 3}),
                        "result count mismatch", "source declares 2");
  IREE_ASSERT_OK(Bind(name, {&condition, 1}, {outputs, 2}));
  for (int32_t fail : {0, 1}) {
    iree_vm_variant_t arguments[] = {iree_vm_variant_from_i32(fail)};
    iree_vm_variant_t results[] = {iree_vm_variant_from_i32(7),
                                   iree_vm_variant_from_i32(9)};
    iree_vm_error_t* raised = nullptr;
    IREE_ASSERT_OK(
        iree_vm_invoke(loom_runtime_program_invocation(program_), function_,
                       iree_vm_variant_span_from_array(arguments),
                       iree_vm_variant_span_from_array(results), &raised));
    iree_vm_error_t* problem = raised;
    if (fail) {
      ASSERT_NE(raised, nullptr);
      EXPECT_EQ(results[0].payload, 7u);
      EXPECT_EQ(results[1].payload, 9u);
    } else {
      ASSERT_EQ(raised, nullptr);
      EXPECT_EQ(results[0].payload, 42u);
      IREE_ASSERT_OK(iree_vm_error_ptr_from_variant_move(
          &vm_types_, &results[1], &problem));
    }
    EXPECT_EQ(iree_vm_error_code(problem), IREE_STATUS_INVALID_ARGUMENT);
    iree_vm_error_release(problem);
  }
}

TEST_F(ProgramTest, SynchronousBindingRejectsYieldPermission) {
  IREE_ASSERT_OK(Bind(IREE_SV("empty"), {}, {}));
  const iree_vm_function_t saved = function_;
  ExpectInvalidContract(Bind(IREE_SV("delayed"), {}, {}),
                        "must be synchronous");
  EXPECT_EQ(std::memcmp(&saved, &function_, sizeof(saved)), 0);
}

TEST_F(ProgramTest, SelectsAnOwnedBufferFromABorrowedArray) {
  auto selected = Reference(vm_types_.buffer);
  auto span = selected;
  span.kind |= IREE_VM_SIGNATURE_TYPE_SPAN_READ_ONLY;
  iree_vm_signature_type_t inputs[] = {Scalar(IREE_VM_SCALAR_TYPE_I64),
                                       Scalar(IREE_VM_SCALAR_TYPE_I64), span};
  const auto bind = [&] {
    return Bind(IREE_SV("select_input"), {inputs, 3}, {&selected, 1});
  };
  inputs[2] = selected;
  ExpectInvalidContract(
      bind(), "host expects single value, source declares read-only span");
  inputs[2].kind |= IREE_VM_SIGNATURE_TYPE_SPAN_READ_WRITE;
  ExpectInvalidContract(
      bind(), "host expects read-write span, source declares read-only span");
  inputs[2] = span;
  inputs[2].value.ref = hal_types_.buffer;
  ExpectInvalidContract(
      bind(), "expects ref<hal.buffer>, source declares ref<vm.buffer>");
  inputs[2] = span;
  IREE_ASSERT_OK(bind());

  iree_vm_buffer_t* second = nullptr;
  IREE_ASSERT_OK(iree_vm_buffer_create(7, 1, host_allocator_, &second));
  iree_vm_ref_t cells[] = {iree_vm_ref_null(), iree_vm_buffer_ref_from_ptr_move(
                                                   &vm_types_, &second)};
  const iree_vm_typed_span_t items = {
      .data = cells,
      .count = 2,
      .access = IREE_VM_SPAN_ACCESS_READ,
      .ref_type = vm_types_.buffer,
  };
  iree_vm_variant_t result = {};
  const auto invoke = [&](int64_t ordinal) {
    iree_vm_variant_t arguments[] = {
        iree_vm_variant_from_i64(ordinal), iree_vm_variant_from_i64(2),
        iree_vm_variant_from_span_borrowed(&items)};
    auto status = loom_runtime_program_invoke(
        program_, function_, iree_vm_variant_span_from_array(arguments),
        iree_vm_variant_span_from_ptr(&result, 1));
    iree_vm_variant_span_reset(iree_vm_variant_span_from_array(arguments));
    return status;
  };
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, invoke(2));
  IREE_ASSERT_OK(invoke(1));
  iree_vm_ref_reset(&cells[1]);
  iree_vm_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(
      iree_vm_buffer_ptr_from_variant_borrowed(&vm_types_, result, &buffer));
  EXPECT_EQ(iree_vm_buffer_length(buffer), 7u);
  iree_vm_variant_reset(&result);
}

TEST_F(ProgramTest, BindingDoesNotInvokeSourceAndRemainsCallable) {
  IREE_ASSERT_OK(Bind(IREE_SV("empty"), {}, {}));
  ExpectInvalidContract(
      loom_runtime_program_invoke(program_, function_, {}, {}),
      "binding must not execute");
  const iree_vm_function_t saved = function_;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        Bind(IREE_SV("missing"), {}, {}));
  EXPECT_EQ(std::memcmp(&saved, &function_, sizeof(saved)), 0);
}

TEST_F(ProgramTest, StringCodepointImportsUseSharedRuntimeCapability) {
  const iree_vm_signature_type_t types[] = {
      Scalar(IREE_VM_SCALAR_TYPE_I32), Scalar(IREE_VM_SCALAR_TYPE_I32),
      Scalar(IREE_VM_SCALAR_TYPE_I32), Scalar(IREE_VM_SCALAR_TYPE_I32)};
  IREE_ASSERT_OK(Bind(IREE_SV("uppercase"), {types, 1}, {types, 4}));
  iree_vm_variant_t argument = iree_vm_variant_from_i32(0x0390);
  iree_vm_variant_t results[4] = {};
  IREE_ASSERT_OK(loom_runtime_program_invoke(program_, function_,
                                             {&argument, 1}, {results, 4}));
  const int32_t expected[] = {3, 0x0399, 0x0308, 0x0301};
  for (size_t i = 0; i < IREE_ARRAYSIZE(expected); ++i) {
    int32_t actual = 0;
    IREE_ASSERT_OK(iree_vm_i32_from_variant(results[i], &actual));
    EXPECT_EQ(actual, expected[i]);
  }
}

TEST_F(ProgramTest, CompileServiceOptionalRootsIncludesPresentAndSkipsMissing) {
  constexpr char kSource[] =
      "func.decl @text_imported_only_v1() -> (i32)\n"
      "func.def public @text_prepare_v1() { func.return }\n"
      "func.def public @text_optional_v1() -> (i32) {\n"
      "  %c7 = scalar.constant 7 : i32\n"
      "  func.return %c7 : i32\n"
      "}\n";
  constexpr char kCard[] = R"json({
    "schema_version": 1,
    "model": {"id": "fixture/optional", "name": "Optional root fixture"},
    "programs": {"source": {"inputs": ["prepare.loom"], "libraries": []}},
    "services": {"chat": {"kind": "text", "version": 1}},
    "variants": {"small": {"services": {"chat": {"programs": ["source"]}}}}
  })json";
  const loom_runtime_package_file_t file = {
      IREE_SV("prepare.loom"),
      iree_make_const_byte_span(kSource, sizeof(kSource) - 1)};
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model.json"), 1, &file,
                                             host_allocator_, &package));
  std::unique_ptr<loom_runtime_package_t,
                  decltype(&loom_runtime_package_release)>
      package_owner(package, loom_runtime_package_release);
  loom_model_card_t* card = nullptr;
  IREE_ASSERT_OK(loom_model_card_parse(iree_make_cstring_view(kCard), nullptr,
                                       host_allocator_, &card));
  std::unique_ptr<loom_model_card_t, decltype(&loom_model_card_release)>
      card_owner(card, loom_model_card_release);
  const loom_runtime_sources_t sources = {.package = package, .card = card};
  const iree_string_view_t role = IREE_SV("prepare");
  const iree_string_view_t optional[] = {
      IREE_SVL("optional"),
      IREE_SVL("missing_export"),
      IREE_SVL("imported_only"),
  };
  iree_vm_module_t* module = nullptr;
  IREE_ASSERT_OK(loom_runtime_program_compile_service_optional(
      target_environment_, environment_, &sources, {}, 1, &role, {},
      {IREE_ARRAYSIZE(optional), optional}, &compilation_, host_allocator_,
      &module));
  std::unique_ptr<iree_vm_module_t, decltype(&iree_vm_module_release)>
      module_owner(module, iree_vm_module_release);
  loom_runtime_program_t* program = nullptr;
  IREE_ASSERT_OK(loom_runtime_program_link_service(module, card, nullptr,
                                                   iree_vm_module_span_empty(),
                                                   host_allocator_, &program));
  iree_vm_function_t fn = {};
  IREE_ASSERT_OK(
      loom_runtime_program_lookup_service(program, IREE_SV("optional"), &fn));
  iree_vm_variant_t result = {};
  IREE_ASSERT_OK(iree_vm_invoke(loom_runtime_program_invocation(program), fn,
                                {}, {&result, 1}));
  int32_t value = 0;
  IREE_ASSERT_OK(iree_vm_i32_from_variant(result, &value));
  EXPECT_EQ(value, 7);
  iree_vm_variant_reset(&result);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        loom_runtime_program_lookup_service(
                            program, IREE_SV("imported_only"), &fn));
  loom_runtime_program_free(program);
}

}  // namespace
