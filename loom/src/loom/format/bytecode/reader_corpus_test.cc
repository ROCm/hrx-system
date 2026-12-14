// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// C bytecode reader round-trip coverage over the checked-in text corpus.
//
// The text corpus is the durable source of representative Loom IR. This test
// uses it as bytecode reader seeds without checking in generated .loombc blobs:
// parse text, write bytecode, read bytecode through the C reader, and require a
// second write to produce identical bytes.

#include <string>
#include <vector>

#include "iree/base/internal/arena.h"
#include "iree/io/vec_stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/repr.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/error/diagnostic.h"
#include "loom/format/bytecode/reader.h"
#include "loom/format/bytecode/selected_reader.h"
#include "loom/format/bytecode/writer.h"
#include "loom/format/testdata/golden_text_corpus.h"
#include "loom/format/text/parser.h"
#include "loom/format/text/printer.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/ops/op_defs.h"
#include "loom/target/low_descriptor_registry_core_test.h"
#include "loom/testing/context.h"

namespace loom {
namespace {

struct ScopedEnumPacket {
  // Canonical packet operation carrying the scoped identity.
  loom_op_t* op = nullptr;
  // Scoped-enum attribute storing the contract-local ordinal.
  loom_attribute_t* descriptor_attr = nullptr;
};

static iree_status_t CaptureDiagnostic(void* user_data,
                                       const loom_diagnostic_t* diagnostic) {
  auto* error_ids = static_cast<std::vector<std::string>*>(user_data);
  error_ids->push_back(loom_error_def_id(diagnostic->error));
  return loom_diagnostic_stderr_sink(nullptr, diagnostic);
}

// A deliberately reordered view of the descriptor used by the stable-key
// test below. The opaque set token and ordinal have no relationship to the
// generated core-test tables: only the stable contract and descriptor keys are
// shared across the two codec environments.
static const uint8_t kReorderedDescriptorSetToken = 0;
static constexpr uint32_t kReorderedAddI32Ordinal = 73;

static const loom_low_repr_descriptor_set_t* ReorderedLookupDescriptorSet(
    const loom_low_repr_environment_state_t* state, iree_string_view_t key) {
  (void)state;
  if (!iree_string_view_equal(key, IREE_SV("test.low.core"))) {
    return nullptr;
  }
  return reinterpret_cast<const loom_low_repr_descriptor_set_t*>(
      &kReorderedDescriptorSetToken);
}

static bool ReorderedResolveDescriptor(
    const loom_low_repr_environment_state_t* state,
    const loom_low_repr_descriptor_set_t* descriptor_set,
    iree_string_view_t key, loom_low_repr_descriptor_value_t* out_value) {
  (void)state;
  if (descriptor_set != reinterpret_cast<const loom_low_repr_descriptor_set_t*>(
                            &kReorderedDescriptorSetToken) ||
      !iree_string_view_equal(key, IREE_SV("test.add.i32"))) {
    return false;
  }
  *out_value = {
      .ordinal = kReorderedAddI32Ordinal,
      .effective_traits = LOOM_TRAIT_PURE,
  };
  return true;
}

static iree_string_view_t ReorderedDescriptorKey(
    const loom_low_repr_environment_state_t* state,
    const loom_low_repr_descriptor_set_t* descriptor_set, uint32_t ordinal) {
  (void)state;
  if (descriptor_set != reinterpret_cast<const loom_low_repr_descriptor_set_t*>(
                            &kReorderedDescriptorSetToken) ||
      ordinal != kReorderedAddI32Ordinal) {
    return iree_string_view_empty();
  }
  return IREE_SV("test.add.i32");
}

static iree_status_t ReorderedResolvePacketAttributes(
    const loom_low_repr_environment_state_t*,
    const loom_low_repr_descriptor_set_t*, loom_module_t*, loom_op_t*) {
  // This environment's only descriptor has no immediate attributes.
  return iree_ok_status();
}

static iree_string_view_t ReorderedEnumValueToken(
    const loom_low_repr_environment_state_t*,
    const loom_low_repr_descriptor_set_t*, uint16_t, int64_t) {
  return iree_string_view_empty();
}

class ReaderCorpusTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    // This is a full text-corpus integration test: every checked-in dialect can
    // appear in corpus entries and must round-trip through bytecode.
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_testing_context_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    loom_target_core_test_low_descriptor_registry_initialize(&low_registry_);
    loom_low_repr_environment_initialize(&low_registry_.registry,
                                         &low_repr_environment_);
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  loom_module_t* Parse(iree_string_view_t source, iree_string_view_t filename) {
    loom_text_parse_options_t options = {
        .diagnostic_sink = {loom_diagnostic_stderr_sink, nullptr},
        .max_errors = 20,
    };
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &options.low_asm_environment);
    loom_module_t* module = nullptr;
    IREE_EXPECT_OK(loom_text_parse(source, filename, &context_, &block_pool_,
                                   &options, &module));
    EXPECT_NE(module, nullptr)
        << "parse failed for " << std::string(filename.data, filename.size);
    return module;
  }

  std::string Print(const loom_module_t* module) {
    iree_string_builder_t builder;
    iree_string_builder_initialize(iree_allocator_system(), &builder);
    loom_text_low_asm_environment_t low_asm_environment = {};
    loom_low_descriptor_text_asm_environment_initialize(&low_registry_.registry,
                                                        &low_asm_environment);
    const loom_text_print_options_t options = {
        .flags = LOOM_TEXT_PRINT_DEFAULT,
        .low_asm_environment = low_asm_environment,
    };
    IREE_EXPECT_OK(loom_text_print_module_to_builder_with_options(
        module, &builder, &options));
    std::string printed(iree_string_builder_buffer(&builder),
                        iree_string_builder_size(&builder));
    iree_string_builder_deinitialize(&builder);
    return printed;
  }

  ScopedEnumPacket FindScopedEnumPacket(loom_module_t* module) {
    loom_op_t* module_op = nullptr;
    loom_block_for_each_op(loom_module_block(module), module_op) {
      loom_func_like_t function = loom_func_like_cast(module, module_op);
      if (!loom_func_like_isa(function)) {
        continue;
      }
      loom_region_t* body = loom_func_like_body(function);
      if (!body || body->block_count == 0) {
        continue;
      }
      loom_op_t* body_op = nullptr;
      loom_block_for_each_op(loom_region_entry_block(body), body_op) {
        loom_attribute_t* attrs = loom_op_attrs(body_op);
        for (uint8_t i = 0; i < body_op->attribute_count; ++i) {
          if (attrs[i].kind == LOOM_ATTR_SCOPED_ENUM) {
            ScopedEnumPacket packet;
            packet.op = body_op;
            packet.descriptor_attr = &attrs[i];
            return packet;
          }
        }
      }
    }
    return {};
  }

  iree_status_t WriteModule(
      const loom_module_t* module,
      const loom_low_repr_environment_t& low_repr_environment,
      loom_bytecode_write_flags_t flags, std::vector<uint8_t>* out_bytes) {
    iree_io_stream_t* stream = nullptr;
    IREE_RETURN_IF_ERROR(iree_io_vec_stream_create(
        IREE_IO_STREAM_MODE_WRITABLE | IREE_IO_STREAM_MODE_SEEKABLE |
            IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_RESIZABLE,
        4096, iree_allocator_system(), &stream));
    loom_bytecode_write_options_t options = {
        .low_repr_environment = low_repr_environment,
        .flags = flags,
    };
    iree_status_t status =
        loom_bytecode_write_module(module, stream, &options, &block_pool_);

    if (iree_status_is_ok(status)) {
      iree_io_stream_pos_t length = iree_io_stream_length(stream);
      out_bytes->resize((size_t)length);
      status = iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, 0);
    }
    if (iree_status_is_ok(status)) {
      status = iree_io_stream_read(stream, out_bytes->size(), out_bytes->data(),
                                   nullptr);
    }
    iree_io_stream_release(stream);
    return status;
  }

  loom_bytecode_read_result_t ReadModule(
      const std::vector<uint8_t>& bytes,
      const loom_low_repr_environment_t& low_repr_environment,
      std::vector<std::string>* error_ids, loom_module_t** out_module) {
    loom_bytecode_read_options_t options = {
        .diagnostic_sink =
            {
                .fn = CaptureDiagnostic,
                .user_data = error_ids,
            },
        .low_repr_environment = low_repr_environment,
    };
    loom_bytecode_read_result_t result = {0};
    IREE_EXPECT_OK(loom_bytecode_read_module(
        iree_make_const_byte_span(bytes.data(), bytes.size()),
        IREE_SV("corpus.loombc"), &context_, &block_pool_, &options,
        iree_allocator_system(), &result, out_module));
    return result;
  }

  iree_arena_block_pool_t block_pool_;
  loom_context_t context_;
  loom_target_low_descriptor_registry_t low_registry_;
  loom_low_repr_environment_t low_repr_environment_;
};

TEST_F(ReaderCorpusTest, CorpusIsNotEmpty) {
  EXPECT_GT(loom_test_corpus_text_size(), 0u);
}

TEST_F(ReaderCorpusTest, StrippingIgnoresPresentationAndPreservesSemanticData) {
  const char documented[] = R"(
// File documentation.

// Record documentation.
test.record @record {label = "retained"}

// Global documentation.
global.variable @state : i32 = 7

// Function documentation.
func.def @add(%input: i32) -> (i32) {

^documented_entry:
  // Operation documentation.
  %increment = scalar.constant 7 : i32

  %result = scalar.addi %input, %increment : i32
  func.return %result : i32
}
func.def @site() -> (buffer) {
  %capture = func.location [#func.location.file<"kept.cc", range = [12, 3, 12, 28]>] : buffer
  func.return %capture : buffer
}
low.func.def target<test.low.core> @assembly(%value: reg<test.i32>) -> (reg<test.i32>) asm {
  return %value
}
)";
  const char plain[] = R"(
test.record @record {label = "retained"}
global.variable @state : i32 = 7
func.def @add(%a: i32) -> (i32) {
^renamed:
  %b = scalar.constant 7 : i32
  %c = scalar.addi %a, %b : i32
  func.return %c : i32
}
func.def @site() -> (buffer) {
  %d = func.location [#func.location.file<"kept.cc", range = [12, 3, 12, 28]>] : buffer
  func.return %d : buffer
}
low.func.def target<test.low.core> @assembly(%v: reg<test.i32>) -> (reg<test.i32>) {
  low.return %v : reg<test.i32>
}
)";
  std::vector<uint8_t> stripped[2];
  std::vector<uint8_t> preserved[2];
  const char* sources[] = {documented, plain};
  const char* paths[] = {"/checkout/first.loom", "/relocated/second.loom"};
  for (size_t i = 0; i < 2; ++i) {
    loom_module_t* module = Parse(iree_make_cstring_view(sources[i]),
                                  iree_make_cstring_view(paths[i]));
    ASSERT_NE(module, nullptr);
    IREE_ASSERT_OK(loom_module_intern_string(
        module, IREE_SV("//component:library"), &module->name_id));
    IREE_ASSERT_OK(
        WriteModule(module, low_repr_environment_, /*flags=*/0, &preserved[i]));
    IREE_ASSERT_OK(WriteModule(module, low_repr_environment_,
                               LOOM_BYTECODE_WRITE_FLAG_STRIP_DEBUG,
                               &stripped[i]));
    std::vector<uint8_t> unchanged;
    IREE_ASSERT_OK(
        WriteModule(module, low_repr_environment_, /*flags=*/0, &unchanged));
    EXPECT_EQ(unchanged, preserved[i]);
    EXPECT_LT(stripped[i].size(), preserved[i].size());
    loom_module_free(module);
  }
  EXPECT_NE(preserved[0], preserved[1]);
  EXPECT_EQ(stripped[0], stripped[1]);

  loom_module_t* decoded = nullptr;
  std::vector<std::string> errors;
  const auto result =
      ReadModule(stripped[0], low_repr_environment_, &errors, &decoded);
  ASSERT_EQ(result.error_count, 0u);
  ASSERT_NE(decoded, nullptr);
  EXPECT_EQ(decoded->sources.count, 0u);
  EXPECT_EQ(decoded->locations.count, 0u);
  // Explicit source captures are program data, independent of debug tables.
  const std::string printed = Print(decoded);
  EXPECT_NE(printed.find("kept.cc"), std::string::npos);
  EXPECT_NE(printed.find("retained"), std::string::npos);
  std::vector<uint8_t> roundtrip;
  IREE_ASSERT_OK(WriteModule(decoded, low_repr_environment_,
                             LOOM_BYTECODE_WRITE_FLAG_STRIP_DEBUG, &roundtrip));
  EXPECT_EQ(roundtrip, stripped[0]);
  loom_module_free(decoded);

  std::string changed = plain;
  changed.replace(changed.find("constant 7"), 10, "constant 9");
  loom_module_t* module =
      Parse(iree_make_string_view(changed.data(), changed.size()),
            IREE_SV("/relocated/second.loom"));
  ASSERT_NE(module, nullptr);
  IREE_ASSERT_OK(loom_module_intern_string(
      module, IREE_SV("//component:library"), &module->name_id));
  std::vector<uint8_t> semantic_change;
  IREE_ASSERT_OK(WriteModule(module, low_repr_environment_,
                             LOOM_BYTECODE_WRITE_FLAG_STRIP_DEBUG,
                             &semantic_change));
  EXPECT_NE(semantic_change, stripped[0]);
  loom_module_free(module);
}

TEST_F(ReaderCorpusTest, TextCorpusBytecodeRoundTripsCanonically) {
  const iree_file_toc_t* corpus = loom_test_corpus_text_create();
  size_t supported_count = 0;
  for (size_t i = 0; i < loom_test_corpus_text_size(); ++i) {
    const iree_file_toc_t& file = corpus[i];
    SCOPED_TRACE(file.name);
    iree_string_view_t filename = iree_make_cstring_view(file.name);
    iree_string_view_t source =
        iree_make_string_view(file.data, (iree_host_size_t)file.size);

    loom_module_t* module = Parse(source, filename);
    if (!module) {
      continue;
    }
    std::vector<uint8_t> first;
    iree_status_t write_status =
        WriteModule(module, low_repr_environment_, /*flags=*/0, &first);
    if (!iree_status_is_ok(write_status)) {
      IREE_EXPECT_OK(write_status);
      loom_module_free(module);
      continue;
    }
    std::string source_text = Print(module);
    const auto read_spaces = loom_region_read_memory_spaces(module->body);
    const auto write_spaces = loom_region_written_memory_spaces(module->body);
    loom_module_free(module);
    ++supported_count;

    loom_module_t* read_module = nullptr;
    std::vector<std::string> error_ids;
    loom_bytecode_read_result_t result =
        ReadModule(first, low_repr_environment_, &error_ids, &read_module);
    EXPECT_EQ(result.error_count, 0u)
        << (error_ids.empty() ? "" : error_ids.front());
    EXPECT_TRUE(error_ids.empty())
        << (error_ids.empty() ? "" : error_ids.front());
    ASSERT_NE(read_module, nullptr);

    EXPECT_EQ(source_text, Print(read_module));
    EXPECT_EQ(loom_region_read_memory_spaces(read_module->body), read_spaces);
    EXPECT_EQ(loom_region_written_memory_spaces(read_module->body),
              write_spaces);

    std::vector<uint8_t> second;
    IREE_EXPECT_OK(
        WriteModule(read_module, low_repr_environment_, /*flags=*/0, &second));
    loom_module_free(read_module);

    EXPECT_EQ(first, second);
  }
  EXPECT_GT(supported_count, 0u);
}

TEST_F(ReaderCorpusTest, OnlyReachedRegisterClassesMustBeAvailable) {
  const char source[] = R"(
low.func.decl target<test.low.core> @available(%v: reg<test.i32>)
low.func.decl target<test.low.core> @retired(%v: reg<test.i8 : i8>)
low.func.decl target<test.low.core> @future(%width: reg<test.i32 : index>, %v: reg<test.f32 : vector<[%width]xf32>>)
)";
  loom_module_t* module =
      Parse(iree_make_cstring_view(source), IREE_SV("r.loom"));
  ASSERT_NE(module, nullptr);
  std::vector<uint8_t> bytes;
  IREE_ASSERT_OK(WriteModule(module, low_repr_environment_, 0, &bytes));
  loom_module_free(module);

  // The reader knows class 0, has retired class 1, and predates class 2.
  auto set = *loom_target_core_test_low_descriptor_set_lookup(
      IREE_SV("test.low.core"));
  const loom_low_reg_class_t classes[] = {
      set.reg_classes[0], {.name_string_ref = LOOM_STRING_REF_NONE}};
  set.reg_classes = classes;
  set.reg_class_count = IREE_ARRAYSIZE(classes);
  const loom_low_descriptor_set_t* sets[] = {&set};
  const loom_low_descriptor_registry_t registry = {
      .descriptor_sets = sets,
      .descriptor_set_count = IREE_ARRAYSIZE(sets),
  };
  loom_bytecode_read_options_t options = {};
  loom_low_repr_environment_initialize(&registry,
                                       &options.low_repr_environment);

  std::vector<std::string> errors;
  auto result =
      ReadModule(bytes, options.low_repr_environment, &errors, &module);
  EXPECT_EQ(result.error_count, 1u);
  EXPECT_EQ(errors, std::vector<std::string>{"ERR_BYTECODE_018"});
  EXPECT_EQ(module, nullptr);

  iree_const_byte_span_t input =
      iree_make_const_byte_span(bytes.data(), bytes.size());
  iree_arena_allocator_t arena;
  iree_arena_initialize(&block_pool_, &arena);
  loom_bytecode_file_metadata_t file = {};
  IREE_ASSERT_OK(loom_bytecode_read_index(input, IREE_SV("r.loombc"), &context_,
                                          &block_pool_, &arena, nullptr,
                                          &result, &file));
  ASSERT_EQ(result.error_count, 0u);
  ASSERT_EQ(file.modules[0].symbol_count, 3u);
  for (iree_host_size_t i = 0; i < file.modules[0].symbol_count; ++i) {
    const bool available = iree_string_view_equal(
        file.modules[0].symbols[i].name, IREE_SV("available"));
    IREE_ASSERT_OK(loom_bytecode_materialize_module_symbols(
        input, IREE_SV("r.loombc"), &context_, &block_pool_, &file,
        /*module_ordinal=*/0, {1, &i}, &options, iree_allocator_system(),
        &result, &module));
    EXPECT_EQ(result.error_count, available ? 0u : 1u);
    EXPECT_EQ(module != nullptr, available);
    loom_module_free(module);
  }
  iree_arena_deinitialize(&arena);
}

TEST_F(ReaderCorpusTest, MissingLowCodecIsDiagnosedWithoutPublishingModule) {
  const char source[] = R"(
test.target<low_core> @target
low.func.def target<test.low.core>(@target) @f() {
  low.return
}
)";
  loom_module_t* module =
      Parse(iree_make_cstring_view(source), IREE_SV("codec.loom"));
  ASSERT_NE(module, nullptr);
  std::vector<uint8_t> bytes;
  IREE_ASSERT_OK(
      WriteModule(module, low_repr_environment_, /*flags=*/0, &bytes));
  loom_module_free(module);
  for (bool capture : {false, true}) {
    uint32_t diagnostics = 0;
    loom_bytecode_read_options_t options = {};
    if (capture) {
      options.diagnostic_sink = {
          [](void* data, const loom_diagnostic_t* diagnostic) {
            ++*static_cast<uint32_t*>(data);
            EXPECT_STREQ(loom_error_def_id(diagnostic->error),
                         "ERR_BYTECODE_006");
            EXPECT_TRUE(iree_string_view_equal(diagnostic->origin.filename,
                                               IREE_SV("codec.loombc")));
            EXPECT_GT(diagnostic->origin.start, 0u);
            EXPECT_EQ(diagnostic->origin.end, diagnostic->origin.start + 1);
            return iree_ok_status();
          },
          &diagnostics,
      };
    }
    loom_bytecode_read_result_t result = {};
    module = nullptr;
    IREE_ASSERT_OK(loom_bytecode_read_module(
        iree_make_const_byte_span(bytes.data(), bytes.size()),
        IREE_SV("codec.loombc"), &context_, &block_pool_, &options,
        iree_allocator_system(), &result, &module));
    EXPECT_EQ(result.error_count, 1u);
    EXPECT_EQ(diagnostics, capture ? 1u : 0u);
    EXPECT_EQ(module, nullptr);
    loom_module_free(module);
  }
}

TEST_F(ReaderCorpusTest, DescriptorRowOrderIsNotSerialized) {
  static constexpr char kSource[] = R"(
test.target<low_core> @test_target

low.func.def target<test.low.core>(@test_target) @add(
    %lhs: reg<test.i32>, %rhs: reg<test.i32>) -> (reg<test.i32>) {
  %sum = low.op<test.add.i32>(%lhs, %rhs) :
      (reg<test.i32>, reg<test.i32>) -> reg<test.i32>
  low.return %sum : reg<test.i32>
}
)";

  loom_module_t* module =
      Parse(iree_make_cstring_view(kSource), IREE_SV("row_order.loom"));
  ASSERT_NE(module, nullptr);
  ScopedEnumPacket original_packet = FindScopedEnumPacket(module);
  ASSERT_NE(original_packet.op, nullptr);
  ASSERT_NE(original_packet.descriptor_attr, nullptr);
  const uint32_t original_ordinal =
      loom_attr_as_scoped_enum(*original_packet.descriptor_attr);
  EXPECT_EQ(original_packet.op->traits, LOOM_TRAIT_PURE);
  const std::string original_text = Print(module);
  std::vector<uint8_t> first;
  IREE_ASSERT_OK(
      WriteModule(module, low_repr_environment_, /*flags=*/0, &first));
  loom_module_free(module);

  // Packet ordinals changed independently of the register classes.
  auto reordered_vtable = *low_repr_environment_.vtable;
  reordered_vtable.lookup_descriptor_set = ReorderedLookupDescriptorSet;
  reordered_vtable.resolve_descriptor = ReorderedResolveDescriptor;
  reordered_vtable.descriptor_key = ReorderedDescriptorKey;
  reordered_vtable.resolve_packet_attributes = ReorderedResolvePacketAttributes;
  reordered_vtable.enum_value_token = ReorderedEnumValueToken;
  const loom_low_repr_environment_t reordered_environment = {
      .vtable = &reordered_vtable,
      .state = low_repr_environment_.state,
  };
  loom_module_t* reordered_module = nullptr;
  std::vector<std::string> error_ids;
  loom_bytecode_read_result_t result =
      ReadModule(first, reordered_environment, &error_ids, &reordered_module);
  ASSERT_EQ(result.error_count, 0u)
      << (error_ids.empty() ? "" : error_ids.front());
  ASSERT_TRUE(error_ids.empty())
      << (error_ids.empty() ? "" : error_ids.front());
  ASSERT_NE(reordered_module, nullptr);
  ScopedEnumPacket reordered_packet = FindScopedEnumPacket(reordered_module);
  ASSERT_NE(reordered_packet.op, nullptr);
  ASSERT_NE(reordered_packet.descriptor_attr, nullptr);
  EXPECT_EQ(loom_attr_as_scoped_enum(*reordered_packet.descriptor_attr),
            kReorderedAddI32Ordinal);
  EXPECT_EQ(reordered_packet.op->traits, LOOM_TRAIT_PURE);

  std::vector<uint8_t> second;
  IREE_ASSERT_OK(WriteModule(reordered_module, reordered_environment,
                             /*flags=*/0, &second));
  EXPECT_EQ(second, first);
  loom_module_free(reordered_module);

  loom_module_t* restored_module = nullptr;
  error_ids.clear();
  result =
      ReadModule(second, low_repr_environment_, &error_ids, &restored_module);
  ASSERT_EQ(result.error_count, 0u)
      << (error_ids.empty() ? "" : error_ids.front());
  ASSERT_TRUE(error_ids.empty())
      << (error_ids.empty() ? "" : error_ids.front());
  ASSERT_NE(restored_module, nullptr);
  ScopedEnumPacket restored_packet = FindScopedEnumPacket(restored_module);
  ASSERT_NE(restored_packet.op, nullptr);
  ASSERT_NE(restored_packet.descriptor_attr, nullptr);
  EXPECT_EQ(loom_attr_as_scoped_enum(*restored_packet.descriptor_attr),
            original_ordinal);
  EXPECT_EQ(restored_packet.op->traits, LOOM_TRAIT_PURE);
  EXPECT_EQ(Print(restored_module), original_text);
  loom_module_free(restored_module);
}

}  // namespace
}  // namespace loom
