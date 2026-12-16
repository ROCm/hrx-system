// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/cmd/lower/program_plan.h"

#include <algorithm>
#include <vector>

#include "iree/base/alignment.h"
#include "iree/io/vec_stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/bytecode/writer.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ir/module.h"
#include "loom/link/module_index.h"
#include "loom/ops/buffer/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/kernel/ops.h"
#include "loom/ops/low/ops.h"
#include "loom/ops/op_registry.h"
#include "loom/ops/target/ops.h"
#include "loom/ops/test/ops.h"
#include "loom/ops/test/registry.h"
#include "loom/ops/view/ops.h"
#include "loom/pass/builtin_registry.h"
#include "loom/runtime/command/program.h"
#include "loom/target/arch/cmd/artifact_set.h"
#include "loom/target/arch/cmd/descriptors/descriptors.h"
#include "loom/target/arch/cmd/lower/program_plan_index.h"
#include "loom/target/arch/cmd/lower/serialize.h"
#include "loom/testing/diagnostic_matchers.h"
#include "loom/testing/module_ptr.h"
#include "loom/transforms/cleanup/configured.h"
#include "loom/verify/verify.h"

namespace loom {
namespace {

using ::loom::testing::DiagnosticCapture;
using ::loom::testing::DiagnosticEmissionCapture;
using ModulePtr = ::loom::testing::ModulePtr;

typedef struct CapturedKernelRequest {
  uint32_t entry_requirement_index;
  loom_cmd_program_kernel_request_kind_t kind;
  iree_host_size_t source_symbol_ordinal;
  loom_decision_class_ordinal_t class_ordinal;
  iree_host_size_t member_count;
  loom_kernel_class_product_t product;
} CapturedKernelRequest;

typedef struct KernelRequestCapture {
  iree_arena_block_pool_t* block_pool;
  std::vector<CapturedKernelRequest> requests;
} KernelRequestCapture;

static iree_status_t CaptureKernelRequest(
    void* user_data, const loom_cmd_program_kernel_request_t* request) {
  KernelRequestCapture* capture = static_cast<KernelRequestCapture*>(user_data);
  loom_kernel_class_product_t product = {0};
  IREE_RETURN_IF_ERROR(loom_cmd_program_kernel_request_materialize(
      request, {}, capture->block_pool, iree_allocator_system(), &product));
  capture->requests.push_back(CapturedKernelRequest{
      .entry_requirement_index = request->entry_requirement_index,
      .kind = request->kind,
      .source_symbol_ordinal =
          request->kind == LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_INDEXED
              ? request->source.indexed->source_symbol_ordinal
              : LOOM_LINK_MODULE_INDEX_INVALID_ORDINAL,
      .class_ordinal = static_cast<loom_decision_class_ordinal_t>(
          request->kind == LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_INDEXED
              ? request->source.indexed->class_ordinal
              : LOOM_DECISION_CLASS_ORDINAL_INVALID),
      .member_count =
          request->kind == LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_INDEXED
              ? request->source.indexed->member_count
              : 0,
      .product = product,
  });
  return iree_ok_status();
}

typedef struct RejectKernelRequestState {
  iree_host_size_t publish_count;
} RejectKernelRequestState;

typedef struct CleanupPatternVisitState {
  iree_host_size_t count;
} CleanupPatternVisitState;

typedef struct CleanupPatternVisitData {
  CleanupPatternVisitState* state;
} CleanupPatternVisitData;

static iree_status_t CountCleanupPatternVisits(
    const loom_rewrite_pattern_t* pattern, void* context, loom_op_t* op,
    loom_rewriter_t* rewriter, bool* out_changed) {
  (void)context;
  (void)op;
  (void)rewriter;
  const CleanupPatternVisitData* data =
      static_cast<const CleanupPatternVisitData*>(pattern->user_data);
  ++data->state->count;
  *out_changed = false;
  return iree_ok_status();
}

static iree_status_t RejectKernelRequest(
    void* user_data, const loom_cmd_program_kernel_request_t* request) {
  (void)request;
  RejectKernelRequestState* state =
      static_cast<RejectKernelRequestState*>(user_data);
  ++state->publish_count;
  return iree_make_status(IREE_STATUS_ABORTED, "kernel request sink stopped");
}

class CmdProgramPlanTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_test_dialect_register(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  ModulePtr ParseAndVerify(const char* source) {
    loom_text_parse_options_t parse_options = {
        .max_errors = 20,
    };
    const loom_low_descriptor_set_provider_t descriptor_set_providers[] = {
        loom_cmd_core_descriptor_set,
    };
    const loom_low_descriptor_registry_t descriptor_registry = {
        .descriptor_sets = {},
        .descriptor_set_count = {},
        .descriptor_set_providers = descriptor_set_providers,
        .descriptor_set_provider_count =
            IREE_ARRAYSIZE(descriptor_set_providers),
    };
    loom_low_descriptor_text_asm_environment_initialize(
        &descriptor_registry, &parse_options.low_asm_environment);
    DiagnosticCapture capture;
    parse_options.diagnostic_sink = capture.sink();
    loom_module_t* module = nullptr;
    IREE_CHECK_OK(loom_text_parse(
        iree_make_cstring_view(source), IREE_SV("cmd_program_plan_test.loom"),
        &context_, &block_pool_, &parse_options, &module));
    ModulePtr module_ptr(module);
    if (!module) {
      for (const auto& diagnostic : capture.diagnostics) {
        ADD_FAILURE() << loom_error_def_summary(diagnostic.error) << " at line "
                      << diagnostic.origin_line << ", column "
                      << diagnostic.origin_column;
      }
      return module_ptr;
    }

    loom_verify_options_t verify_options = {
        .max_errors = 20,
    };
    verify_options.sink = capture.sink();
    loom_verify_result_t result = {};
    IREE_CHECK_OK(loom_verify_module(module, &verify_options, &result));
    for (const auto& diagnostic : capture.diagnostics) {
      ADD_FAILURE() << loom_error_def_summary(diagnostic.error) << " at line "
                    << diagnostic.origin_line << ", column "
                    << diagnostic.origin_column;
    }
    EXPECT_EQ(result.error_count, 0u);
    return module_ptr;
  }

  std::vector<uint8_t> WriteBytecode(const loom_module_t* module) {
    iree_io_stream_t* stream = nullptr;
    IREE_CHECK_OK(iree_io_vec_stream_create(
        IREE_IO_STREAM_MODE_WRITABLE | IREE_IO_STREAM_MODE_SEEKABLE |
            IREE_IO_STREAM_MODE_READABLE | IREE_IO_STREAM_MODE_RESIZABLE,
        4096, iree_allocator_system(), &stream));
    IREE_CHECK_OK(loom_bytecode_write_module(
        module, stream, /*options=*/nullptr, &block_pool_));
    std::vector<uint8_t> bytes(iree_io_stream_length(stream));
    IREE_CHECK_OK(iree_io_stream_seek(stream, IREE_IO_STREAM_SEEK_SET, 0));
    IREE_CHECK_OK(
        iree_io_stream_read(stream, bytes.size(), bytes.data(), nullptr));
    iree_io_stream_release(stream);
    return bytes;
  }

  loom_op_t* FindSymbol(loom_module_t* module, iree_string_view_t name) {
    const loom_string_id_t name_id = loom_module_lookup_string(module, name);
    IREE_ASSERT_NE(name_id, LOOM_STRING_ID_INVALID);
    const loom_symbol_id_t symbol_id = loom_module_find_symbol(module, name_id);
    IREE_ASSERT_NE(symbol_id, LOOM_SYMBOL_ID_INVALID);
    return module->symbols.entries[symbol_id].defining_op;
  }

  loom_symbol_ref_t FindSymbolRef(loom_module_t* module,
                                  iree_string_view_t name) {
    const loom_string_id_t name_id = loom_module_lookup_string(module, name);
    IREE_ASSERT_NE(name_id, LOOM_STRING_ID_INVALID);
    const loom_symbol_id_t symbol_id = loom_module_find_symbol(module, name_id);
    IREE_ASSERT_NE(symbol_id, LOOM_SYMBOL_ID_INVALID);
    return loom_symbol_ref_t{.module_id = 0, .symbol_id = symbol_id};
  }

  // Shared arena block pool backing source and prepared modules.
  iree_arena_block_pool_t block_pool_;

  // Source dialect context used by parsing, linking, and lowering.
  loom_context_t context_;
};

TEST_F(CmdProgramPlanTest, MaterializesGeneratedKernelRequests) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.def @generated() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%storage: buffer) {
  kernel.return
}
)");
  ASSERT_NE(source_module, nullptr);

  const loom_kernel_class_product_t generated_product = {
      .module = source_module.get(),
      .kernel = FindSymbolRef(source_module.get(), IREE_SV("generated")),
  };
  const loom_cmd_program_kernel_request_t request = {
      .entry_requirement_index = 7,
      .kind = LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_GENERATED,
      .source = {.generated = &generated_product},
  };
  loom_kernel_class_product_t materialized_product = {};
  IREE_ASSERT_OK(loom_cmd_program_kernel_request_materialize(
      &request, {}, &block_pool_, iree_allocator_system(),
      &materialized_product));
  ASSERT_NE(materialized_product.module, nullptr);
  EXPECT_NE(materialized_product.module, source_module.get());
  EXPECT_EQ(materialized_product.kernel.symbol_id,
            generated_product.kernel.symbol_id);
  ASSERT_LT(materialized_product.kernel.symbol_id,
            materialized_product.module->symbols.count);
  EXPECT_TRUE(iree_string_view_equal(
      loom_string_table_get(&materialized_product.module->strings,
                            materialized_product.module->symbols
                                .entries[materialized_product.kernel.symbol_id]
                                .name_id),
      IREE_SV("generated")));
  loom_verify_options_t verify_options = {};
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(materialized_product.module,
                                    &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);
  loom_kernel_class_product_deinitialize(&materialized_product);
}

TEST_F(CmdProgramPlanTest, PreservesProjectedBufferLaunchArguments) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.entry.decl @step(%storage: buffer)

command.def public @root() launch(%storage: buffer) {
  %global = buffer.assume.memory_space<global> %storage : buffer
  %aligned = buffer.assume.alignment %global {minimum_alignment = 64} : buffer
  %unique = buffer.assume.noalias %aligned : buffer
  %same = buffer.assume.same_root %unique, %storage : buffer
  %one = index.constant 1 : index
  kernel.dispatch @step[%one](%same) : [index](buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t root_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root"));
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };
  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, &root_ref, /*program_count=*/1,
      /*kernel_source=*/nullptr, /*live_kernel_entry_validator=*/nullptr,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));
  ASSERT_TRUE(valid);
  ASSERT_EQ(plan.root_count, 1u);
  EXPECT_EQ(plan.roots[0].abi_layout.rebindable_binding_count, 1u);
  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, RealizesStorageBackedLaunchCountsOnDevice) {
  ModulePtr source_module = ParseAndVerify(R"(
test.target<device> @device

kernel.def target(@device) @consume(%count_storage: buffer) {
  %base = index.constant 0 : offset
  %index = index.constant 0 : index
  %global = buffer.assume.memory_space<global> %count_storage : buffer
  %aligned = buffer.assume.alignment %global {minimum_alignment = 4} : buffer
  %unique = buffer.assume.noalias %aligned : buffer
  %same = buffer.assume.same_root %unique, %count_storage : buffer
  %raw_words = buffer.view %same[%base] : buffer -> view<2xi32>
  %raw_bytes = view.bitcast %raw_words : view<2xi32> -> view<8xi8>
  %reinterpreted = view.bitcast %raw_bytes : view<8xi8> -> view<2xi32>
  %refined = view.refine %reinterpreted : view<2xi32> -> view<2xi32>
  %raw_counts = view.subview %refined[0] : view<2xi32> -> view<2xi32>
  %aligned_counts = view.assume.alignment %raw_counts {minimum_alignment = 8} : view<2xi32>
  %extent_i32 = view.load %aligned_counts[%index] : view<2xi32> -> i32
  %extent_i64 = scalar.extui %extent_i32 : i32 to i64
  %extent = index.cast %extent_i64 : i64 to index
  %counts = buffer.view %same[%base] : buffer -> view<[%extent]xi32>
  %count_i32 = view.load %counts[%index] : view<[%extent]xi32> -> i32
  %count_i64 = scalar.extui %count_i32 : i32 to i64
  %count = index.cast %count_i64 : i64 to index
  %unit = index.constant 1 : index
  %divisor = index.constant 4 : index
  %quotient, %remainder = index.divrem %count, %divisor : index
  kernel.launch.config workgroups(%quotient, %remainder, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%output: buffer) {
  kernel.return
}

command.def public @root() launch(%count_storage: buffer, %first_output: buffer, %second_output: buffer) {
  %unique_counts = buffer.assume.noalias %count_storage : buffer
  %unique_first = buffer.assume.noalias %first_output : buffer
  %unique_second = buffer.assume.noalias %second_output : buffer
  kernel.launch @consume[%unique_counts](%unique_first) : [buffer](buffer)
  kernel.launch @consume[%unique_counts](%unique_second) : [buffer](buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t root_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root"));
  loom_link_module_index_t* index = nullptr;
  IREE_ASSERT_OK(loom_link_module_index_allocate(
      &context_, &block_pool_, iree_allocator_system(), &index));
  const loom_link_module_index_add_options_t add_options = {
      .provider_name = IREE_SV("storage_backed_launch_count_test"),
  };
  iree_host_size_t provider_ordinal = 0;
  IREE_ASSERT_OK(loom_link_module_index_add_materialized(
      index, source_module.get(), &add_options, &provider_ordinal));
  const loom_link_module_index_provider_t* provider =
      loom_link_module_index_provider_at(index, provider_ordinal);
  ASSERT_NE(provider, nullptr);
  const loom_link_module_index_module_t* indexed_module =
      loom_link_module_index_module_at(index, provider->module_start_ordinal);
  ASSERT_NE(indexed_module, nullptr);
  const iree_host_size_t root_symbol_ordinal =
      indexed_module->symbol_start_ordinal + root_ref.symbol_id;

  KernelRequestCapture request_capture = {
      .block_pool = &block_pool_,
  };
  loom_cmd_program_plan_index_options_t plan_options;
  loom_cmd_program_plan_index_options_initialize(&plan_options);
  plan_options.kernel_request_sink = {
      .publish = CaptureKernelRequest,
      .user_data = &request_capture,
  };
  const loom_link_plan_materialization_environment_t environment = {
      .context = &context_,
      .block_pool = &block_pool_,
      .allocator = iree_allocator_system(),
  };

  iree_arena_allocator_t body_blind_scratch_arena;
  iree_arena_initialize(&block_pool_, &body_blind_scratch_arena);
  loom_cmd_program_plan_t body_blind_plan = {};
  bool body_blind_valid = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      loom_cmd_program_plan_build_from_index(
          index, &root_symbol_ordinal, /*program_count=*/1, /*options=*/nullptr,
          loom_pass_builtin_registry(),
          loom_cleanup_configured_pattern_provider_set(),
          /*diagnostic_emitter=*/{}, &environment, &body_blind_scratch_arena,
          &body_blind_valid, &body_blind_plan));
  EXPECT_FALSE(body_blind_valid);
  EXPECT_EQ(body_blind_plan.root_module, nullptr);
  iree_arena_deinitialize(&body_blind_scratch_arena);

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(&block_pool_, &scratch_arena);

  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_index(
      index, &root_symbol_ordinal, /*program_count=*/1, &plan_options,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &environment, &scratch_arena, &valid, &plan));
  ASSERT_TRUE(valid);
  ASSERT_EQ(request_capture.requests.size(), 2u);
  const auto generated_request = std::find_if(
      request_capture.requests.begin(), request_capture.requests.end(),
      [](const CapturedKernelRequest& request) {
        return request.kind == LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_GENERATED;
      });
  ASSERT_NE(generated_request, request_capture.requests.end());
  ASSERT_NE(generated_request->product.module, nullptr);
  loom_verify_options_t verify_options = {};
  loom_verify_result_t verify_result = {};
  IREE_ASSERT_OK(loom_verify_module(generated_request->product.module,
                                    &verify_options, &verify_result));
  EXPECT_EQ(verify_result.error_count, 0u);

  loom_module_t* generated_module = generated_request->product.module;
  ASSERT_TRUE(loom_symbol_ref_is_valid(generated_request->product.kernel));
  ASSERT_EQ(generated_request->product.kernel.module_id, 0u);
  ASSERT_LT(generated_request->product.kernel.symbol_id,
            generated_module->symbols.count);
  loom_op_t* generated_kernel =
      generated_module->symbols
          .entries[generated_request->product.kernel.symbol_id]
          .defining_op;
  ASSERT_TRUE(loom_kernel_def_isa(generated_kernel));
  const loom_symbol_ref_t generated_target =
      loom_kernel_def_target(generated_kernel);
  ASSERT_TRUE(loom_symbol_ref_is_valid(generated_target));
  ASSERT_EQ(generated_target.module_id, 0u);
  ASSERT_LT(generated_target.symbol_id, generated_module->symbols.count);
  EXPECT_TRUE(loom_test_target_isa(
      generated_module->symbols.entries[generated_target.symbol_id]
          .defining_op));

  const loom_func_like_t generated_function =
      loom_func_like_cast(generated_module, generated_kernel);
  uint16_t generated_argument_count = 0;
  const loom_value_id_t* generated_arguments =
      loom_func_like_arg_ids(generated_function, &generated_argument_count);
  ASSERT_EQ(generated_argument_count, 2u);
  EXPECT_TRUE(loom_type_equal(
      loom_module_value_type(generated_module, generated_arguments[0]),
      loom_type_buffer()));
  EXPECT_TRUE(loom_type_equal(
      loom_module_value_type(generated_module, generated_arguments[1]),
      loom_type_shaped_1d(LOOM_TYPE_VIEW, LOOM_SCALAR_TYPE_I32,
                          loom_dim_pack_static(6), /*encoding_id=*/0)));

  loom_block_t* config_block =
      loom_region_entry_block(loom_kernel_def_config(generated_kernel));
  loom_op_t* config_op = config_block->last_op;
  ASSERT_TRUE(loom_kernel_launch_config_isa(config_op));
  const loom_value_id_t config_one =
      loom_kernel_launch_config_workgroup_count_x(config_op);
  EXPECT_EQ(loom_kernel_launch_config_workgroup_count_y(config_op), config_one);
  EXPECT_EQ(loom_kernel_launch_config_workgroup_count_z(config_op), config_one);
  EXPECT_EQ(loom_kernel_launch_config_workgroup_size_x(config_op), config_one);
  EXPECT_EQ(loom_kernel_launch_config_workgroup_size_y(config_op), config_one);
  EXPECT_EQ(loom_kernel_launch_config_workgroup_size_z(config_op), config_one);
  loom_op_t* config_one_op =
      loom_value_def_op(loom_module_value(generated_module, config_one));
  ASSERT_TRUE(loom_index_constant_isa(config_one_op));
  EXPECT_EQ(loom_attr_as_i64(loom_index_constant_value(config_one_op)), 1);

  iree_host_size_t load_count = 0;
  iree_host_size_t store_count = 0;
  bool has_alignment = false;
  bool has_view_alignment = false;
  bool has_memory_space = false;
  bool has_noalias = false;
  bool has_same_root = false;
  bool has_buffer_view = false;
  bool has_subview = false;
  bool has_bitcast = false;
  loom_block_t* body_block =
      loom_region_entry_block(loom_kernel_def_body(generated_kernel));
  loom_op_t* body_op = nullptr;
  loom_block_for_each_op(body_block, body_op) {
    if (loom_view_load_isa(body_op)) {
      ++load_count;
    } else if (loom_view_store_isa(body_op)) {
      ++store_count;
      EXPECT_EQ(loom_view_store_view(body_op), generated_arguments[1]);
    }
    has_alignment |= loom_buffer_assume_alignment_isa(body_op);
    has_view_alignment |= loom_view_assume_alignment_isa(body_op);
    has_memory_space |= loom_buffer_assume_memory_space_isa(body_op);
    has_noalias |= loom_buffer_assume_noalias_isa(body_op);
    has_same_root |= loom_buffer_assume_same_root_isa(body_op);
    has_buffer_view |= loom_buffer_view_isa(body_op);
    has_subview |= loom_view_subview_isa(body_op);
    has_bitcast |= loom_view_bitcast_isa(body_op);
  }
  EXPECT_EQ(load_count, 4u);
  EXPECT_EQ(store_count, 6u);
  EXPECT_TRUE(has_alignment);
  EXPECT_TRUE(has_view_alignment);
  EXPECT_TRUE(has_memory_space);
  EXPECT_TRUE(has_noalias);
  EXPECT_TRUE(has_same_root);
  EXPECT_TRUE(has_buffer_view);
  EXPECT_TRUE(has_subview);
  EXPECT_TRUE(has_bitcast);

  ASSERT_EQ(plan.root_count, 1u);
  ASSERT_EQ(plan.entry_requirement_count, 2u);
  EXPECT_LT(generated_request->entry_requirement_index,
            plan.entry_requirement_count);
  EXPECT_EQ(plan.roots[0].transient.binding_index, 3u);
  EXPECT_EQ(plan.roots[0].transient.required_byte_length, 24u);
  EXPECT_EQ(plan.roots[0].transient.minimum_alignment, 4u);

  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  ASSERT_EQ(program.commands.count, 3u);
  const loom_cmd_program_command_t producer =
      loom_cmd_program_command_at(&program, 0);
  const loom_cmd_program_command_t first_consumer =
      loom_cmd_program_command_at(&program, 1);
  const loom_cmd_program_command_t second_consumer =
      loom_cmd_program_command_at(&program, 2);
  EXPECT_EQ(producer.kind, LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT);
  EXPECT_EQ(producer.dependency.source, 0);
  EXPECT_EQ(producer.dependency.target, 0);
  EXPECT_EQ(first_consumer.kind,
            LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT);
  EXPECT_EQ(first_consumer.dependency.source, LOOM_CMD_PROGRAM_DOMAIN_DISPATCH);
  EXPECT_EQ(
      first_consumer.dependency.target,
      LOOM_CMD_PROGRAM_DOMAIN_DISPATCH | LOOM_CMD_PROGRAM_DOMAIN_INDIRECT);
  EXPECT_EQ(second_consumer.kind,
            LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT);
  EXPECT_EQ(second_consumer.dependency.source,
            LOOM_CMD_PROGRAM_DOMAIN_DISPATCH);
  EXPECT_EQ(second_consumer.dependency.target,
            LOOM_CMD_PROGRAM_DOMAIN_DISPATCH);
  EXPECT_EQ(producer.payload.dispatch_direct.workgroup_count_x, 1u);
  EXPECT_EQ(producer.payload.dispatch_direct.workgroup_count_y, 1u);
  EXPECT_EQ(producer.payload.dispatch_direct.workgroup_count_z, 1u);
  ASSERT_LT(producer.payload.dispatch_direct.entry_index,
            plan.roots[0].entry_requirement_count);
  EXPECT_EQ(
      plan.roots[0].entry_requirement_indices[producer.payload.dispatch_direct
                                                  .entry_index],
      generated_request->entry_requirement_index);
  const loom_cmd_program_buffer_ref_t first_count_ref =
      loom_cmd_program_buffer_ref_at(
          &program,
          first_consumer.payload.dispatch_indirect.workgroup_count_buffer_ref);
  EXPECT_EQ(first_count_ref.role, LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
  EXPECT_EQ(first_count_ref.root_index, plan.roots[0].transient.binding_index);
  EXPECT_EQ(first_count_ref.byte_offset, 0u);
  EXPECT_EQ(first_count_ref.byte_length, 12u);
  const loom_cmd_program_buffer_ref_t second_count_ref =
      loom_cmd_program_buffer_ref_at(
          &program,
          second_consumer.payload.dispatch_indirect.workgroup_count_buffer_ref);
  EXPECT_EQ(second_count_ref.role, LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
  EXPECT_EQ(second_count_ref.root_index, plan.roots[0].transient.binding_index);
  EXPECT_EQ(second_count_ref.byte_offset, 12u);
  EXPECT_EQ(second_count_ref.byte_length, 12u);

  iree_allocator_free(iree_allocator_system(), data.data);
  loom_cmd_program_plan_deinitialize(&plan);
  for (auto& request : request_capture.requests) {
    loom_kernel_class_product_deinitialize(&request.product);
  }
  iree_arena_deinitialize(&scratch_arena);
  loom_link_module_index_free(index);
}

TEST_F(CmdProgramPlanTest, CapturesNestedLaunchCountRefinements) {
  ModulePtr source_module = ParseAndVerify(R"(
test.target<device> @device
kernel.entry.decl target(@device) @consume()

command.def public @root() launch(%control: view<2xi32>) {
  %zero = index.constant 0 : index
  %limit = index.constant 64 : index
  %flag = view.load %control[0] : view<2xi32> -> i32
  %zero_word = scalar.constant 0 : i32
  %active = scalar.cmpi ne, %flag, %zero_word : i32
  %count = scf.if %active -> (index) {
    %word = view.load %control[1] : view<2xi32> -> i32
    %raw = index.cast %word : i32 to index
    %bounded = index.assume %raw [ge(%raw, 0), lt(%raw, %limit)] : index
    scf.yield %bounded : index
  } else {
    scf.yield %zero : index
  }
  kernel.dispatch @consume[%count]() : [index]()
  kernel.dispatch @consume[%count]() : [index]()
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t root_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root"));
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };
  KernelRequestCapture request_capture = {
      .block_pool = &block_pool_,
  };
  const loom_cmd_program_kernel_source_t kernel_source = {
      .sink = {.publish = CaptureKernelRequest, .user_data = &request_capture},
  };
  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, &root_ref, /*program_count=*/1, &kernel_source,
      /*live_kernel_entry_validator=*/nullptr, loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));
  ASSERT_TRUE(valid);
  ASSERT_EQ(request_capture.requests.size(), 1u);
  const CapturedKernelRequest& request = request_capture.requests.front();
  EXPECT_EQ(request.kind, LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_GENERATED);
  ASSERT_NE(request.product.module, nullptr);
  // The outlined source must independently own the predicate's limit as well
  // as its runtime operands. A dangling source-module ID fails verification.
  loom_verify_result_t verification = {};
  IREE_ASSERT_OK(loom_verify_module(request.product.module, /*options=*/nullptr,
                                    &verification));
  EXPECT_EQ(verification.error_count, 0u);
  ASSERT_EQ(plan.root_count, 1u);
  EXPECT_EQ(plan.roots[0].transient.required_byte_length, 12u);
  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  EXPECT_EQ(program.commands.count, 3u);
  iree_allocator_free(iree_allocator_system(), data.data);
  loom_cmd_program_plan_deinitialize(&plan);
  for (auto& captured : request_capture.requests) {
    loom_kernel_class_product_deinitialize(&captured.product);
  }
}

TEST_F(CmdProgramPlanTest, SplitsLaunchCountProducersAcrossPossibleWrites) {
  ModulePtr source_module = ParseAndVerify(R"(
test.target<device> @device

kernel.def target(@device) @consume(%count_storage: buffer) {
  %offset = index.constant 0 : offset
  %index = index.constant 0 : index
  %counts = buffer.view %count_storage[%offset] : buffer -> view<1xi32>
  %raw_count = view.load %counts[%index] : view<1xi32> -> i32
  %wide_count = scalar.extui %raw_count : i32 to i64
  %count = index.cast %wide_count : i64 to index
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%count, %one, %one) workgroup_size(%one, %one, %one) : index
} launch() {
  kernel.return
}

kernel.def target(@device) @overwrite() {
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%one, %one, %one) workgroup_size(%one, %one, %one) : index
} launch(%storage: buffer) {
  kernel.return
}

command.def public @root() launch(%count_storage: buffer) {
  %unique_counts = buffer.assume.noalias %count_storage : buffer
  kernel.launch @consume[%unique_counts]() : [buffer]()
  kernel.launch @overwrite(%unique_counts) : (buffer)
  kernel.launch @consume[%unique_counts]() : [buffer]()
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t root_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root"));
  loom_link_module_index_t* index = nullptr;
  IREE_ASSERT_OK(loom_link_module_index_allocate(
      &context_, &block_pool_, iree_allocator_system(), &index));
  const loom_link_module_index_add_options_t add_options = {
      .provider_name = IREE_SV("launch_count_write_barrier_test"),
  };
  iree_host_size_t provider_ordinal = 0;
  IREE_ASSERT_OK(loom_link_module_index_add_materialized(
      index, source_module.get(), &add_options, &provider_ordinal));
  const loom_link_module_index_provider_t* provider =
      loom_link_module_index_provider_at(index, provider_ordinal);
  ASSERT_NE(provider, nullptr);
  const loom_link_module_index_module_t* indexed_module =
      loom_link_module_index_module_at(index, provider->module_start_ordinal);
  ASSERT_NE(indexed_module, nullptr);
  const iree_host_size_t root_symbol_ordinal =
      indexed_module->symbol_start_ordinal + root_ref.symbol_id;

  KernelRequestCapture request_capture = {
      .block_pool = &block_pool_,
  };
  loom_cmd_program_plan_index_options_t plan_options;
  loom_cmd_program_plan_index_options_initialize(&plan_options);
  plan_options.kernel_request_sink = {
      .publish = CaptureKernelRequest,
      .user_data = &request_capture,
  };
  const loom_link_plan_materialization_environment_t environment = {
      .context = &context_,
      .block_pool = &block_pool_,
      .allocator = iree_allocator_system(),
  };
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(&block_pool_, &scratch_arena);

  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_index(
      index, &root_symbol_ordinal, /*program_count=*/1, &plan_options,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &environment, &scratch_arena, &valid, &plan));
  ASSERT_TRUE(valid);
  EXPECT_EQ(
      std::count_if(request_capture.requests.begin(),
                    request_capture.requests.end(),
                    [](const CapturedKernelRequest& request) {
                      return request.kind ==
                             LOOM_CMD_PROGRAM_KERNEL_REQUEST_KIND_GENERATED;
                    }),
      2);

  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  ASSERT_EQ(program.commands.count, 5u);
  const auto first = loom_cmd_program_command_at(&program, 1);
  const auto overwrite = loom_cmd_program_command_at(&program, 2);
  const auto second = loom_cmd_program_command_at(&program, 4);
  constexpr auto kShader = LOOM_CMD_PROGRAM_DOMAIN_DISPATCH;
  constexpr auto kGrid = kShader | LOOM_CMD_PROGRAM_DOMAIN_INDIRECT;
  EXPECT_EQ(first.dependency.target, kGrid);
  EXPECT_EQ(overwrite.dependency.source, kGrid);
  EXPECT_EQ(overwrite.dependency.target, kShader);
  EXPECT_EQ(second.dependency.target, kGrid);
  const auto first_ref = loom_cmd_program_buffer_ref_at(
      &program, first.payload.dispatch_indirect.workgroup_count_buffer_ref);
  const auto second_ref = loom_cmd_program_buffer_ref_at(
      &program, second.payload.dispatch_indirect.workgroup_count_buffer_ref);
  EXPECT_EQ(first_ref.root_index, second_ref.root_index);
  EXPECT_EQ(first_ref.byte_offset, second_ref.byte_offset);
  iree_allocator_free(iree_allocator_system(), data.data);

  loom_cmd_program_plan_deinitialize(&plan);
  for (auto& request : request_capture.requests) {
    loom_kernel_class_product_deinitialize(&request.product);
  }
  iree_arena_deinitialize(&scratch_arena);
  loom_link_module_index_free(index);
}

TEST_F(CmdProgramPlanTest, UsesSelectedCleanupProvidersInNestedPipeline) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.entry.decl @step()

command.def public @root() launch() {
  %count = index.constant 1 : index
  kernel.dispatch @step[%count]() : [index]()
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);

  CleanupPatternVisitState visit_state = {};
  const CleanupPatternVisitData pattern_data = {&visit_state};
  const loom_rewrite_pattern_t pattern = {
      .root_kind = LOOM_OP_INDEX_CONSTANT,
      .match_and_rewrite = CountCleanupPatternVisits,
      .user_data = &pattern_data,
  };
  const loom_rewrite_pattern_provider_t provider = {
      .name = IREE_SVL("cmd-program-plan-test"),
      .patterns = &pattern,
      .pattern_count = 1,
  };
  const loom_rewrite_pattern_provider_t* providers[] = {&provider};
  const loom_cleanup_pattern_provider_set_t provider_set = {
      .region_initialization = {},
      .universal_pre_fold = loom_rewrite_pattern_provider_list_make(
          providers, IREE_ARRAYSIZE(providers)),
      .universal_post_type = {},
      .source_combine = {},
  };

  const loom_symbol_ref_t root_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root"));
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };
  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, &root_ref, /*program_count=*/1,
      /*kernel_source=*/nullptr, /*live_kernel_entry_validator=*/nullptr,
      loom_pass_builtin_registry(), &provider_set,
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));

  ASSERT_TRUE(valid);
  EXPECT_GT(visit_state.count, 0u);
  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, OwnsMultipleRootsAndDeduplicatesEntries) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.entry.decl @increment(%source: buffer, %target: buffer)
kernel.entry.decl @double(%source: buffer, %target: buffer)

command.def public @increment_then_double() launch(%source: buffer, %scratch: buffer, %target: buffer) {
  %count = index.constant 1 : index
  kernel.dispatch @increment[%count](%source, %scratch) : [index](buffer, buffer)
  kernel.dispatch @double[%count](%scratch, %target) : [index](buffer, buffer)
  command.return
}

command.def public @increment_twice() launch(%source: buffer, %scratch: buffer, %target: buffer) requires [#target.subgroup.size<32>] {
  %count = index.constant 1 : index
  kernel.dispatch @increment[%count](%source, %scratch) : [index](buffer, buffer)
  kernel.dispatch @increment[%count](%scratch, %target) : [index](buffer, buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t program_refs[] = {
      FindSymbolRef(source_module.get(), IREE_SV("increment_twice")),
      FindSymbolRef(source_module.get(), IREE_SV("increment_then_double")),
  };
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };

  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, program_refs, IREE_ARRAYSIZE(program_refs),
      /*kernel_source=*/nullptr, /*live_kernel_entry_validator=*/nullptr,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));
  ASSERT_TRUE(valid);
  EXPECT_EQ(materialization.module, nullptr);

  ASSERT_EQ(plan.root_count, 2u);
  ASSERT_NE(plan.roots, nullptr);
  ASSERT_NE(plan.root_module, nullptr);
  const loom_cmd_program_root_t& twice = plan.roots[0];
  const loom_cmd_program_root_t& mixed = plan.roots[1];
  EXPECT_EQ(FindSymbol(plan.root_module, IREE_SV("increment_twice")),
            twice.function_op);
  EXPECT_EQ(FindSymbol(plan.root_module, IREE_SV("increment_then_double")),
            mixed.function_op);
  EXPECT_TRUE(loom_low_func_def_isa(twice.function_op));
  EXPECT_TRUE(loom_low_func_def_isa(mixed.function_op));
  const loom_func_like_t twice_function =
      loom_func_like_cast(plan.root_module, twice.function_op);
  ASSERT_TRUE(loom_func_like_has_requires(twice_function));
  const loom_parameterized_attr_array_t requirements =
      loom_func_like_requires(twice_function);
  ASSERT_EQ(requirements.count, 1u);
  EXPECT_EQ(loom_target_subgroup_size_attr_size(requirements.values[0]), 32);
  EXPECT_FALSE(loom_func_like_has_requires(
      loom_func_like_cast(plan.root_module, mixed.function_op)));

  ASSERT_EQ(plan.entry_requirement_count, 2u);
  ASSERT_NE(plan.entry_requirements, nullptr);
  EXPECT_EQ(plan.entry_requirements[0].declaration_op,
            FindSymbol(plan.root_module, IREE_SV("increment")));
  EXPECT_EQ(plan.entry_requirements[1].declaration_op,
            FindSymbol(plan.root_module, IREE_SV("double")));
  ASSERT_EQ(twice.entry_requirement_count, 1u);
  ASSERT_NE(twice.entry_requirement_indices, nullptr);
  EXPECT_EQ(twice.entry_requirement_indices[0], 0u);
  ASSERT_EQ(mixed.entry_requirement_count, 2u);
  ASSERT_NE(mixed.entry_requirement_indices, nullptr);
  EXPECT_EQ(mixed.entry_requirement_indices[0], 0u);
  EXPECT_EQ(mixed.entry_requirement_indices[1], 1u);

  loom_cmd_program_artifact_set_t artifact_set = {};
  IREE_ASSERT_OK(loom_cmd_program_artifact_set_build(
      &plan, /*report=*/nullptr, iree_allocator_system(), &artifact_set));
  ASSERT_EQ(artifact_set.programs.count, 2u);
  EXPECT_TRUE(iree_string_view_equal(artifact_set.programs.values[0].symbol,
                                     IREE_SV("increment_twice")));
  EXPECT_TRUE(iree_string_view_equal(artifact_set.programs.values[1].symbol,
                                     IREE_SV("increment_then_double")));
  ASSERT_EQ(artifact_set.entries.count, 2u);
  EXPECT_TRUE(iree_string_view_equal(artifact_set.entries.values[0].symbol,
                                     IREE_SV("increment")));
  EXPECT_TRUE(iree_string_view_equal(artifact_set.entries.values[1].symbol,
                                     IREE_SV("double")));
  ASSERT_EQ(artifact_set.programs.values[0].entry_requirement_count, 1u);
  EXPECT_EQ(artifact_set.programs.values[0].entry_requirement_indices[0], 0u);
  ASSERT_EQ(artifact_set.programs.values[1].entry_requirement_count, 2u);
  EXPECT_EQ(artifact_set.programs.values[1].entry_requirement_indices[0], 0u);
  EXPECT_EQ(artifact_set.programs.values[1].entry_requirement_indices[1], 1u);
  loom_cmd_program_artifact_set_deinitialize(&artifact_set);

  loom_cmd_program_plan_deinitialize(&plan);
  EXPECT_EQ(plan.root_module, nullptr);
  EXPECT_EQ(plan.roots, nullptr);
  EXPECT_EQ(plan.entry_requirements, nullptr);
}

TEST_F(CmdProgramPlanTest, IndexedPreparationExpandsNestedCommandTemplates) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.def @one_group() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%storage: buffer) {
  kernel.return
}

kernel.def @eight_groups() {
  %unit = index.constant 1 : index
  %c8 = index.constant 8 : index
  kernel.launch.config workgroups(%c8, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%storage: buffer) {
  kernel.return
}

template.decl @test.command_schedule(%token_count: index, %storage: buffer)
template.decl @test.dispatch_schedule(%token_count: index, %storage: buffer)

template.def<@test.command_schedule> @decode(%token_count: index, %storage: buffer) {
  template.apply<@test.dispatch_schedule>(%token_count, %storage) : (index, buffer)
  template.return
}

template.def<@test.dispatch_schedule> @dispatch_one(%token_count: index, %storage: buffer) where [eq(%token_count, 1)] {
  kernel.launch @one_group(%storage) : (buffer)
  template.return
}

template.def<@test.dispatch_schedule> @dispatch_many(%token_count: index, %storage: buffer) where [range(%token_count, 2, 8)] {
  kernel.launch @eight_groups(%storage) : (buffer)
  template.return
}

command.def public @selected_schedule() launch(%storage: buffer) {
  %token_count = index.constant 1 : index
  template.apply<@test.command_schedule>(%token_count, %storage) : (index, buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);

  loom_link_module_index_t* index = nullptr;
  IREE_ASSERT_OK(loom_link_module_index_allocate(
      &context_, &block_pool_, iree_allocator_system(), &index));
  const loom_link_module_index_add_options_t add_options = {
      .provider_name = IREE_SV("indexed_command_test"),
  };
  iree_host_size_t provider_ordinal = 0;
  IREE_ASSERT_OK(loom_link_module_index_add_materialized(
      index, source_module.get(), &add_options, &provider_ordinal));
  const loom_link_module_index_provider_t* provider =
      loom_link_module_index_provider_at(index, provider_ordinal);
  ASSERT_NE(provider, nullptr);
  const loom_link_module_index_module_t* indexed_module =
      loom_link_module_index_module_at(index, provider->module_start_ordinal);
  ASSERT_NE(indexed_module, nullptr);
  const loom_symbol_ref_t source_root =
      FindSymbolRef(source_module.get(), IREE_SV("selected_schedule"));
  const iree_host_size_t root_symbol_ordinal =
      indexed_module->symbol_start_ordinal + source_root.symbol_id;

  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(&block_pool_, &scratch_arena);
  loom_cmd_program_plan_t plan = {};
  DiagnosticEmissionCapture diagnostic_capture;
  bool valid = false;
  const loom_link_plan_materialization_environment_t environment = {
      .context = &context_,
      .block_pool = &block_pool_,
      .low_repr_environment = {},
      .diagnostic_sink = nullptr,
      .prepare_module = nullptr,
      .user_data = nullptr,
      .allocator = iree_allocator_system(),
  };
  iree_status_t status = loom_cmd_program_plan_build_from_index(
      index, &root_symbol_ordinal, 1, /*options=*/nullptr,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      diagnostic_capture.emitter(), &environment, &scratch_arena, &valid,
      &plan);
  loom_link_module_index_free(index);
  source_module.reset();
  iree_arena_deinitialize(&scratch_arena);
  if (!iree_status_is_ok(status)) {
    loom_cmd_program_plan_deinitialize(&plan);
    IREE_ASSERT_OK(status);
  }
  if (!valid) {
    for (const auto& emission : diagnostic_capture.emissions) {
      std::string detail = loom_error_def_summary(emission.error);
      for (const std::string& parameter : emission.string_params) {
        detail.append(" [").append(parameter).append("]");
      }
      ADD_FAILURE() << detail;
    }
    loom_cmd_program_plan_deinitialize(&plan);
    ASSERT_TRUE(valid);
  }

  ASSERT_EQ(plan.root_count, 1u);
  ASSERT_EQ(plan.entry_requirement_count, 1u);
  const loom_cmd_program_root_t& root = plan.roots[0];
  ASSERT_EQ(root.entry_requirement_count, 1u);
  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  ASSERT_EQ(program.commands.count, 1u);
  const loom_cmd_program_command_t dispatch =
      loom_cmd_program_command_at(&program, 0);
  ASSERT_EQ(dispatch.kind, LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT);
  EXPECT_EQ(dispatch.payload.dispatch_direct.workgroup_count_x, 1u);

  iree_allocator_free(iree_allocator_system(), data.data);
  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, PreparationDoesNotReadUnselectedKernelRegions) {
  ModulePtr provider_module = ParseAndVerify(R"(
kernel.def @logical_child() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch() {
  kernel.return
}

kernel.def @physical_child() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch() {
  kernel.return
}
)");
  ASSERT_NE(provider_module, nullptr);
  ModulePtr caller_module = ParseAndVerify(R"(
kernel.decl @logical_child() launch()
kernel.entry.decl @physical_child()

command.def public @root() launch() {
  kernel.launch @logical_child() : ()
  command.return
}

command.def public @configured_root() launch() {
  %unit = index.constant 1 : index
  kernel.dispatch @physical_child[%unit]() : [index]()
  command.return
}
)");
  ASSERT_NE(caller_module, nullptr);
  std::vector<uint8_t> provider_bytecode = WriteBytecode(provider_module.get());
  const std::vector<uint8_t> caller_bytecode =
      WriteBytecode(caller_module.get());

  loom_link_module_index_t* index = nullptr;
  IREE_ASSERT_OK(loom_link_module_index_allocate(
      &context_, &block_pool_, iree_allocator_system(), &index));
  loom_bytecode_index_options_t index_options = {
      .diagnostic_sink = {loom_diagnostic_stderr_sink, nullptr},
  };
  IREE_ASSERT_OK(loom_link_module_index_add_bytecode(
      index,
      iree_make_const_byte_span(provider_bytecode.data(),
                                provider_bytecode.size()),
      IREE_SV("provider.loombc"), &index_options, /*options=*/nullptr,
      /*out_provider_ordinal=*/nullptr));
  IREE_ASSERT_OK(loom_link_module_index_add_bytecode(
      index,
      iree_make_const_byte_span(caller_bytecode.data(), caller_bytecode.size()),
      IREE_SV("caller.loombc"), &index_options, /*options=*/nullptr,
      /*out_provider_ordinal=*/nullptr));
  const loom_link_module_index_symbol_t* logical_child =
      loom_link_module_index_lookup_name(index, IREE_SV("logical_child"));
  const loom_link_module_index_symbol_t* physical_child =
      loom_link_module_index_lookup_name(index, IREE_SV("physical_child"));
  ASSERT_NE(logical_child, nullptr);
  ASSERT_NE(physical_child, nullptr);

  const loom_link_module_index_provider_t* provider =
      loom_link_module_index_symbol_provider(index, logical_child);
  const loom_link_module_index_module_t* indexed_module =
      loom_link_module_index_symbol_module(index, logical_child);
  ASSERT_NE(provider, nullptr);
  ASSERT_NE(indexed_module, nullptr);
  ASSERT_EQ(loom_link_module_index_symbol_provider(index, physical_child),
            provider);
  const loom_bytecode_module_metadata_t* metadata =
      &provider->bytecode.metadata
           .modules[indexed_module->provider_module_ordinal];
  const loom_bytecode_symbol_metadata_t* logical_symbol =
      &metadata->symbols[logical_child->module_symbol_ordinal];
  const loom_bytecode_symbol_metadata_t* physical_symbol =
      &metadata->symbols[physical_child->module_symbol_ordinal];
  for (const loom_bytecode_symbol_metadata_t* symbol :
       {logical_symbol, physical_symbol}) {
    ASSERT_NE(symbol->body_region_payload_ordinal_plus_one, 0u);
    const loom_bytecode_region_payload_metadata_t* body_payload =
        &metadata
             ->region_payloads[symbol->first_region_payload_index +
                               symbol->body_region_payload_ordinal_plus_one -
                               1];
    ASSERT_GT(body_payload->length, 0u);
    std::fill_n(provider_bytecode.data() + body_payload->absolute_offset,
                body_payload->length, UINT8_C(0xFF));
  }
  ASSERT_NE(physical_symbol->kernel_workload_region_payload_ordinal_plus_one,
            0u);
  const loom_bytecode_region_payload_metadata_t* physical_config_payload =
      &metadata->region_payloads
           [physical_symbol->first_region_payload_index +
            physical_symbol->kernel_workload_region_payload_ordinal_plus_one -
            1];
  ASSERT_GT(physical_config_payload->length, 0u);

  const loom_link_plan_materialization_environment_t environment = {
      .context = &context_,
      .block_pool = &block_pool_,
      .low_repr_environment = {},
      .diagnostic_sink = nullptr,
      .prepare_module = nullptr,
      .user_data = nullptr,
      .allocator = iree_allocator_system(),
  };
  for (iree_string_view_t root_name :
       {IREE_SV("root"), IREE_SV("configured_root")}) {
    const loom_link_module_index_symbol_t* root =
        loom_link_module_index_lookup_name(index, root_name);
    ASSERT_NE(root, nullptr);
    if (iree_string_view_equal(root_name, IREE_SV("configured_root"))) {
      std::fill_n(
          provider_bytecode.data() + physical_config_payload->absolute_offset,
          physical_config_payload->length, UINT8_C(0xFF));
    }
    iree_arena_allocator_t body_blind_arena;
    iree_arena_initialize(&block_pool_, &body_blind_arena);
    loom_cmd_program_plan_t body_blind_plan = {};
    bool body_blind_valid = false;
    IREE_ASSERT_OK(loom_cmd_program_plan_build_from_index(
        index, &root->ordinal, /*program_count=*/1, /*options=*/nullptr,
        loom_pass_builtin_registry(),
        loom_cleanup_configured_pattern_provider_set(),
        /*diagnostic_emitter=*/{}, &environment, &body_blind_arena,
        &body_blind_valid, &body_blind_plan));
    ASSERT_TRUE(body_blind_valid);
    ASSERT_EQ(body_blind_plan.root_count, 1u);
    ASSERT_EQ(body_blind_plan.entry_requirement_count, 1u);
    loom_cmd_program_plan_deinitialize(&body_blind_plan);
    iree_arena_deinitialize(&body_blind_arena);

    KernelRequestCapture request_capture = {
        .block_pool = &block_pool_,
    };
    loom_cmd_program_plan_index_options_t request_options;
    loom_cmd_program_plan_index_options_initialize(&request_options);
    request_options.kernel_request_sink = {
        .publish = CaptureKernelRequest,
        .user_data = &request_capture,
    };
    iree_arena_allocator_t request_arena;
    iree_arena_initialize(&block_pool_, &request_arena);
    loom_cmd_program_plan_t request_plan = {};
    bool request_valid = false;
    IREE_EXPECT_OK(loom_cmd_program_plan_build_from_index(
        index, &root->ordinal, /*program_count=*/1, &request_options,
        loom_pass_builtin_registry(),
        loom_cleanup_configured_pattern_provider_set(),
        /*diagnostic_emitter=*/{}, &environment, &request_arena, &request_valid,
        &request_plan));
    EXPECT_FALSE(request_valid);
    EXPECT_EQ(request_plan.root_module, nullptr);
    EXPECT_TRUE(request_capture.requests.empty());
    loom_cmd_program_plan_deinitialize(&request_plan);
    iree_arena_deinitialize(&request_arena);
  }
  loom_link_module_index_free(index);
}

TEST_F(CmdProgramPlanTest,
       IndexedPreparationStreamsIndependentKernelsAndSharedClasses) {
  ModulePtr source_module = ParseAndVerify(R"(
template.decl @request.schedule(%size: index)

template.def<@request.schedule> priority(10) @large(%size: index) where [ge(%size, 128)] {
  template.return
}

template.def<@request.schedule> priority(1) @small(%size: index) {
  template.return
}

kernel.def @classified() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%size: index, %storage: buffer) {
  template.apply<@request.schedule>(%size) : (index)
  kernel.return
}

kernel.def @fixed() {
  %unit = index.constant 1 : index
  kernel.launch.config workgroups(%unit, %unit, %unit) workgroup_size(%unit, %unit, %unit) : index
} launch(%storage: buffer) {
  kernel.return
}

kernel.entry.decl @external(%storage: buffer)

command.def public @root_a() launch(%storage: buffer) {
  %small = index.constant 64 : index
  %large = index.constant 256 : index
  %unit = index.constant 1 : index
  kernel.launch @classified(%small, %storage) : (index, buffer)
  kernel.launch @classified(%large, %storage) : (index, buffer)
  kernel.launch @fixed(%storage) : (buffer)
  kernel.dispatch @external[%unit](%storage) : [index](buffer)
  command.return
}

command.def public @root_b() launch(%storage: buffer) {
  %small = index.constant 64 : index
  %large = index.constant 256 : index
  %unit = index.constant 1 : index
  kernel.launch @classified(%large, %storage) : (index, buffer)
  kernel.launch @classified(%small, %storage) : (index, buffer)
  kernel.launch @fixed(%storage) : (buffer)
  kernel.launch @fixed(%storage) : (buffer)
  kernel.dispatch @external[%unit](%storage) : [index](buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);

  loom_link_module_index_t* index = nullptr;
  IREE_ASSERT_OK(loom_link_module_index_allocate(
      &context_, &block_pool_, iree_allocator_system(), &index));
  const loom_link_module_index_add_options_t add_options = {
      .provider_name = IREE_SV("indexed_kernel_request_test"),
  };
  iree_host_size_t provider_ordinal = 0;
  IREE_ASSERT_OK(loom_link_module_index_add_materialized(
      index, source_module.get(), &add_options, &provider_ordinal));
  const loom_link_module_index_provider_t* provider =
      loom_link_module_index_provider_at(index, provider_ordinal);
  ASSERT_NE(provider, nullptr);
  const loom_link_module_index_module_t* indexed_module =
      loom_link_module_index_module_at(index, provider->module_start_ordinal);
  ASSERT_NE(indexed_module, nullptr);
  const loom_symbol_ref_t root_a_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root_a"));
  const loom_symbol_ref_t root_b_ref =
      FindSymbolRef(source_module.get(), IREE_SV("root_b"));
  const iree_host_size_t root_symbol_ordinals[] = {
      indexed_module->symbol_start_ordinal + root_a_ref.symbol_id,
      indexed_module->symbol_start_ordinal + root_b_ref.symbol_id,
  };

  KernelRequestCapture request_capture = {
      .block_pool = &block_pool_,
  };
  loom_cmd_program_plan_index_options_t plan_options;
  loom_cmd_program_plan_index_options_initialize(&plan_options);
  plan_options.kernel_request_sink = {
      .publish = CaptureKernelRequest,
      .user_data = &request_capture,
  };
  const loom_link_plan_materialization_environment_t environment = {
      .context = &context_,
      .block_pool = &block_pool_,
      .low_repr_environment = {},
      .diagnostic_sink = nullptr,
      .prepare_module = nullptr,
      .user_data = nullptr,
      .allocator = iree_allocator_system(),
  };
  iree_arena_allocator_t scratch_arena;
  iree_arena_initialize(&block_pool_, &scratch_arena);
  loom_cmd_program_plan_t plan = {};
  DiagnosticEmissionCapture diagnostic_capture;
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_index(
      index, root_symbol_ordinals, IREE_ARRAYSIZE(root_symbol_ordinals),
      &plan_options, loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      diagnostic_capture.emitter(), &environment, &scratch_arena, &valid,
      &plan));
  ASSERT_TRUE(valid);

  RejectKernelRequestState reject_state = {};
  plan_options.kernel_request_sink = {
      .publish = RejectKernelRequest,
      .user_data = &reject_state,
  };
  iree_arena_allocator_t reject_scratch_arena;
  iree_arena_initialize(&block_pool_, &reject_scratch_arena);
  loom_cmd_program_plan_t rejected_plan = {};
  bool rejected_valid = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      loom_cmd_program_plan_build_from_index(
          index, root_symbol_ordinals, IREE_ARRAYSIZE(root_symbol_ordinals),
          &plan_options, loom_pass_builtin_registry(),
          loom_cleanup_configured_pattern_provider_set(),
          diagnostic_capture.emitter(), &environment, &reject_scratch_arena,
          &rejected_valid, &rejected_plan));
  EXPECT_FALSE(rejected_valid);
  EXPECT_EQ(rejected_plan.root_module, nullptr);
  EXPECT_EQ(rejected_plan.roots, nullptr);
  EXPECT_EQ(reject_state.publish_count, 1u);

  loom_link_module_index_free(index);
  source_module.reset();
  iree_arena_deinitialize(&reject_scratch_arena);
  iree_arena_deinitialize(&scratch_arena);

  ASSERT_EQ(request_capture.requests.size(), 3u);
  EXPECT_EQ(request_capture.requests[0].member_count, 2u);
  EXPECT_EQ(request_capture.requests[1].member_count, 2u);
  EXPECT_EQ(request_capture.requests[2].member_count, 3u);
  EXPECT_NE(request_capture.requests[0].class_ordinal,
            request_capture.requests[1].class_ordinal);

  ASSERT_EQ(plan.entry_requirement_count, 4u);
  std::vector<uint32_t> requested_requirement_indices;
  for (const CapturedKernelRequest& request : request_capture.requests) {
    requested_requirement_indices.push_back(request.entry_requirement_index);
  }
  std::sort(requested_requirement_indices.begin(),
            requested_requirement_indices.end());
  EXPECT_EQ(requested_requirement_indices, (std::vector<uint32_t>{0, 1, 2}));

  ASSERT_EQ(plan.root_count, 2u);
  const loom_cmd_program_root_t& root_a = plan.roots[0];
  const loom_cmd_program_root_t& root_b = plan.roots[1];
  ASSERT_EQ(root_a.entry_requirement_count, 4u);
  ASSERT_EQ(root_b.entry_requirement_count, 4u);
  EXPECT_EQ(root_a.entry_requirement_indices[0],
            root_b.entry_requirement_indices[1]);
  EXPECT_EQ(root_a.entry_requirement_indices[1],
            root_b.entry_requirement_indices[0]);
  EXPECT_EQ(root_a.entry_requirement_indices[2],
            root_b.entry_requirement_indices[2]);
  EXPECT_EQ(root_a.entry_requirement_indices[3],
            root_b.entry_requirement_indices[3]);
  EXPECT_EQ(std::find(requested_requirement_indices.begin(),
                      requested_requirement_indices.end(),
                      root_a.entry_requirement_indices[3]),
            requested_requirement_indices.end());

  for (CapturedKernelRequest& request : request_capture.requests) {
    ASSERT_NE(request.product.module, nullptr);
    loom_verify_options_t verify_options = {};
    verify_options.sink.fn = loom_diagnostic_stderr_sink;
    loom_verify_result_t verify_result = {};
    IREE_ASSERT_OK(loom_verify_module(request.product.module, &verify_options,
                                      &verify_result));
    EXPECT_EQ(verify_result.error_count, 0u);
    loom_kernel_class_product_deinitialize(&request.product);
  }
  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, OwnsParameterRequirementTables) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.entry.decl @combine(%lhs: view<3xi32>, %rhs: view<4xi32>, %target: buffer)

command.def public @parameterized() launch(%parameters: buffer, %target: buffer) {
  %layer = index.constant 3 : index
  %count = index.constant 1 : index
  %lhs = command.parameter %parameters, "blk.{}.lhs"[%layer] : view<3xi32>
  %rhs = command.parameter %parameters, "shared.rhs" : view<4xi32>
  kernel.dispatch @combine[%count](%lhs, %rhs, %target) : [index](view<3xi32>, view<4xi32>, buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t program_refs[] = {
      FindSymbolRef(source_module.get(), IREE_SV("parameterized")),
  };
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };

  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, program_refs, IREE_ARRAYSIZE(program_refs),
      /*kernel_source=*/nullptr, /*live_kernel_entry_validator=*/nullptr,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));
  ASSERT_TRUE(valid);
  EXPECT_EQ(materialization.module, nullptr);

  ASSERT_EQ(plan.root_count, 1u);
  const loom_cmd_program_root_t& root = plan.roots[0];
  ASSERT_EQ(root.launch_binding_count, 2u);
  ASSERT_NE(root.launch_bindings, nullptr);
  EXPECT_EQ(root.launch_bindings[0].role, LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED);
  EXPECT_EQ(root.launch_bindings[0].root_index, 0u);
  EXPECT_EQ(root.launch_bindings[1].role,
            LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
  EXPECT_EQ(root.launch_bindings[1].root_index, 0u);
  ASSERT_EQ(root.parameters.root_count, 1u);
  ASSERT_NE(root.parameters.roots, nullptr);
  EXPECT_EQ(root.parameters.roots[0].fixed_buffer_index, 0u);
  EXPECT_EQ(root.parameters.roots[0].required_byte_length, 272u);
  EXPECT_EQ(root.parameters.roots[0].minimum_alignment, 256u);

  ASSERT_EQ(root.parameters.count, 2u);
  ASSERT_NE(root.parameters.entries, nullptr);
  const loom_cmd_program_parameter_t& lhs = root.parameters.entries[0];
  EXPECT_TRUE(iree_string_view_equal(lhs.key, IREE_SV("blk.3.lhs")));
  EXPECT_EQ(lhs.fixed_buffer_index, 0u);
  EXPECT_EQ(lhs.byte_offset, 0u);
  EXPECT_EQ(lhs.byte_length, 12u);
  EXPECT_EQ(lhs.minimum_alignment, 256u);
  const loom_cmd_program_parameter_t& rhs = root.parameters.entries[1];
  EXPECT_TRUE(iree_string_view_equal(rhs.key, IREE_SV("shared.rhs")));
  EXPECT_EQ(rhs.fixed_buffer_index, 0u);
  EXPECT_EQ(rhs.byte_offset, 256u);
  EXPECT_EQ(rhs.byte_length, 16u);
  EXPECT_EQ(rhs.minimum_alignment, 256u);
  EXPECT_EQ(root.parameters.key_storage_length, 19u);
  EXPECT_EQ(root.transient.binding_index, UINT32_MAX);
  EXPECT_EQ(root.transient.required_byte_length, 0u);
  EXPECT_EQ(root.transient.minimum_alignment, 0u);

  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  ASSERT_EQ(program.launch_bindings.count, 2u);
  const loom_cmd_program_launch_binding_t parameter_binding =
      loom_cmd_program_launch_binding_at(&program, 0);
  EXPECT_EQ(parameter_binding.role, LOOM_CMD_PROGRAM_BUFFER_ROLE_FIXED);
  EXPECT_EQ(parameter_binding.root_index, 0u);
  const loom_cmd_program_launch_binding_t target_binding =
      loom_cmd_program_launch_binding_at(&program, 1);
  EXPECT_EQ(target_binding.role, LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
  EXPECT_EQ(target_binding.root_index, 0u);
  iree_allocator_free(iree_allocator_system(), data.data);

  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, OwnsBodylessEntryRequirementsAndArtifact) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.entry.decl @configured_a(%element_index: index, %byte_offset: offset, %raw_bits: i64, %scale: i8, %output: buffer)
kernel.entry.decl @configured_b(%output: buffer)

command.def public @bodyless() launch(%output: buffer) {
  %count_x = index.constant 7 : index
  %count_y = index.constant 5 : index
  %element_index = index.constant 64 : index
  %byte_offset = index.constant 4294967296 : offset
  %raw_bits = scalar.constant 4886718345 : i64
  %scale = scalar.constant -1 : i8
  command.concurrent {
    kernel.dispatch @configured_a[%count_x](%element_index, %byte_offset, %raw_bits, %scale, %output) : [index](index, offset, i64, i8, buffer)
    kernel.dispatch @configured_a[%count_x](%element_index, %byte_offset, %raw_bits, %scale, %output) : [index](index, offset, i64, i8, buffer)
  }
  kernel.dispatch @configured_b[%count_x, %count_y](%output) : [index, index](buffer)
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t program_refs[] = {
      FindSymbolRef(source_module.get(), IREE_SV("bodyless")),
  };
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };

  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, program_refs, IREE_ARRAYSIZE(program_refs),
      /*kernel_source=*/nullptr, /*live_kernel_entry_validator=*/nullptr,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));
  ASSERT_TRUE(valid);
  EXPECT_EQ(materialization.module, nullptr);

  ASSERT_EQ(plan.root_count, 1u);
  ASSERT_NE(plan.root_module, nullptr);
  ASSERT_EQ(plan.entry_requirement_count, 2u);
  ASSERT_NE(plan.entry_requirements, nullptr);
  EXPECT_EQ(plan.entry_requirements[0].declaration_op,
            FindSymbol(plan.root_module, IREE_SV("configured_a")));
  EXPECT_EQ(plan.entry_requirements[1].declaration_op,
            FindSymbol(plan.root_module, IREE_SV("configured_b")));

  const loom_cmd_program_root_t& root = plan.roots[0];
  ASSERT_EQ(root.entry_requirement_count, 2u);
  ASSERT_NE(root.entry_requirement_indices, nullptr);
  EXPECT_EQ(root.entry_requirement_indices[0], 0u);
  EXPECT_EQ(root.entry_requirement_indices[1], 1u);

  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  EXPECT_EQ(program.requirements.executable_count, 2u);
  EXPECT_EQ(program.requirements.entry_count, 2u);
  ASSERT_EQ(program.entry_schemas.count, 2u);
  ASSERT_EQ(program.commands.count, 3u);
  const loom_cmd_program_command_t first =
      loom_cmd_program_command_at(&program, 0);
  const loom_cmd_program_command_t second =
      loom_cmd_program_command_at(&program, 1);
  const loom_cmd_program_command_t third =
      loom_cmd_program_command_at(&program, 2);
  EXPECT_EQ(first.kind, LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT);
  EXPECT_EQ(second.kind, LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT);
  EXPECT_EQ(third.kind, LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_DIRECT);
  EXPECT_EQ(third.dependency.source, LOOM_CMD_PROGRAM_DOMAIN_DISPATCH);
  EXPECT_EQ(third.dependency.target, LOOM_CMD_PROGRAM_DOMAIN_DISPATCH);
  EXPECT_EQ(first.payload.dispatch_direct.executable_index, 0u);
  EXPECT_EQ(first.payload.dispatch_direct.entry_index, 0u);
  EXPECT_EQ(first.payload.dispatch_direct.workgroup_count_x, 7u);
  EXPECT_EQ(first.payload.dispatch_direct.workgroup_count_y, 1u);
  EXPECT_EQ(first.payload.dispatch_direct.workgroup_count_z, 1u);
  const loom_cmd_program_entry_schema_t first_schema =
      loom_cmd_program_entry_schema_at(&program, first.argument_schema_index);
  EXPECT_EQ(first_schema.entry_index, 0u);
  ASSERT_EQ(first_schema.argument_count, 5u);
  EXPECT_EQ(first_schema.argument_byte_length, 49u);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &first_schema, 0),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_INDEX);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &first_schema, 1),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_OFFSET);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &first_schema, 2),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_B64);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &first_schema, 3),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_B8);
  EXPECT_EQ(loom_cmd_program_entry_schema_kind_at(&program, &first_schema, 4),
            LOOM_CMD_PROGRAM_ARGUMENT_KIND_BUFFER);
  const iree_const_byte_span_t first_argument_data =
      loom_cmd_program_command_argument_data(&program, &first);
  ASSERT_EQ(first_argument_data.data_length, 49u);
  EXPECT_EQ(iree_unaligned_load_le_u64(first_argument_data.data), 64u);
  EXPECT_EQ(iree_unaligned_load_le_u64(first_argument_data.data + 8),
            UINT64_C(4294967296));
  EXPECT_EQ(iree_unaligned_load_le_u64(first_argument_data.data + 16),
            UINT64_C(4886718345));
  EXPECT_EQ(first_argument_data.data[24], 255u);
  EXPECT_EQ(third.payload.dispatch_direct.executable_index, 1u);
  EXPECT_EQ(third.payload.dispatch_direct.entry_index, 1u);
  EXPECT_EQ(third.payload.dispatch_direct.workgroup_count_x, 7u);
  EXPECT_EQ(third.payload.dispatch_direct.workgroup_count_y, 5u);
  EXPECT_EQ(third.payload.dispatch_direct.workgroup_count_z, 1u);

  iree_allocator_free(iree_allocator_system(), data.data);
  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, SerializesIndirectCountOrigins) {
  ModulePtr source_module = ParseAndVerify(R"(
kernel.entry.decl @invocation_entry()
kernel.entry.decl @produce_counts(%counts: view<3xi32>)
kernel.entry.decl @transient_entry()

command.def public @invocation_root() launch(%count_storage: buffer) {
  %c0 = index.constant 0 : offset
  %counts = buffer.view %count_storage[%c0] : buffer -> view<3xi32>
  kernel.dispatch @invocation_entry[%counts]() : [view<3xi32>]()
  command.return
}

command.def public @transient_root() launch() {
  %c0 = index.constant 0 : offset
  %c1 = index.constant 1 : index
  %count_bytes = index.constant 12 : offset
  %count_storage = buffer.alloca<global> align(4) %count_bytes : buffer
  %counts = buffer.view %count_storage[%c0] : buffer -> view<3xi32>
  kernel.dispatch @produce_counts[%c1](%counts) : [index](view<3xi32>)
  kernel.dispatch @transient_entry[%counts]() : [view<3xi32>]()
  command.return
}
)");
  ASSERT_NE(source_module, nullptr);
  const loom_symbol_ref_t program_refs[] = {
      FindSymbolRef(source_module.get(), IREE_SV("invocation_root")),
      FindSymbolRef(source_module.get(), IREE_SV("transient_root")),
  };
  loom_link_plan_materialization_t materialization = {
      .module = source_module.release(),
  };

  loom_cmd_program_plan_t plan = {};
  bool valid = false;
  IREE_ASSERT_OK(loom_cmd_program_plan_build_from_materialization(
      &materialization, program_refs, IREE_ARRAYSIZE(program_refs),
      /*kernel_source=*/nullptr, /*live_kernel_entry_validator=*/nullptr,
      loom_pass_builtin_registry(),
      loom_cleanup_configured_pattern_provider_set(),
      /*diagnostic_emitter=*/{}, &block_pool_, iree_allocator_system(), &valid,
      &plan));
  ASSERT_TRUE(valid);
  EXPECT_EQ(materialization.module, nullptr);

  ASSERT_EQ(plan.root_count, 2u);
  iree_byte_span_t invocation_data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &invocation_data));
  loom_cmd_program_t invocation_program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(invocation_data.data,
                                invocation_data.data_length),
      &invocation_program));
  ASSERT_EQ(invocation_program.commands.count, 1u);
  const loom_cmd_program_command_t invocation_dispatch =
      loom_cmd_program_command_at(&invocation_program, 0);
  EXPECT_EQ(invocation_dispatch.kind,
            LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT);
  EXPECT_EQ(invocation_dispatch.dependency.source, 0);
  EXPECT_EQ(invocation_dispatch.dependency.target, 0);
  EXPECT_EQ(
      loom_cmd_program_buffer_ref_at(
          &invocation_program, invocation_dispatch.payload.dispatch_indirect
                                   .workgroup_count_buffer_ref)
          .root_index,
      0u);

  const loom_cmd_program_root_t& transient_root = plan.roots[1];
  EXPECT_EQ(transient_root.transient.binding_index, 0u);
  iree_byte_span_t transient_data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 1, /*report=*/nullptr, iree_allocator_system(), &transient_data));
  loom_cmd_program_t transient_program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(transient_data.data,
                                transient_data.data_length),
      &transient_program));
  ASSERT_EQ(transient_program.commands.count, 2u);
  const loom_cmd_program_command_t transient_dispatch =
      loom_cmd_program_command_at(&transient_program, 1);
  EXPECT_EQ(transient_dispatch.kind,
            LOOM_CMD_PROGRAM_COMMAND_KIND_DISPATCH_INDIRECT);
  EXPECT_EQ(transient_dispatch.dependency.source,
            LOOM_CMD_PROGRAM_DOMAIN_DISPATCH);
  EXPECT_EQ(
      transient_dispatch.dependency.target,
      LOOM_CMD_PROGRAM_DOMAIN_DISPATCH | LOOM_CMD_PROGRAM_DOMAIN_INDIRECT);
  const loom_cmd_program_buffer_ref_t transient_count_ref =
      loom_cmd_program_buffer_ref_at(
          &transient_program, transient_dispatch.payload.dispatch_indirect
                                  .workgroup_count_buffer_ref);
  EXPECT_EQ(transient_count_ref.role, LOOM_CMD_PROGRAM_BUFFER_ROLE_REBINDABLE);
  EXPECT_EQ(transient_count_ref.root_index,
            transient_program.requirements.transient.binding_index);

  iree_allocator_free(iree_allocator_system(), transient_data.data);
  iree_allocator_free(iree_allocator_system(), invocation_data.data);
  loom_cmd_program_plan_deinitialize(&plan);
}

TEST_F(CmdProgramPlanTest, SerializesMovedReferencesAndSparseDependencies) {
  ModulePtr module = ParseAndVerify(R"(
low.func.def target<cmd.core> abi(command_program) @moved_binding() {
  %binding = low.resource<command_input> {index = 0, source_type = buffer} : reg<cmd.binding>
  %moved = low.move %binding : reg<cmd.binding> -> reg<cmd.binding>
  %zero_u32 = low.const<cmd.constant.u32> {value = 0} : reg<cmd.u32>
  %one_u32 = low.const<cmd.constant.u32> {value = 1} : reg<cmd.u32>
  %zero_u64 = low.const<cmd.constant.u64> {value = 0} : reg<cmd.u64>
  %length = low.const<cmd.constant.u64> {value = 16} : reg<cmd.u64>
  %target_ref = low.op<cmd.buffer.ref.binding>(%moved, %zero_u64, %length) : (reg<cmd.binding>, reg<cmd.u64>, reg<cmd.u64>) -> reg<cmd.buffer_ref>
  low.op<cmd.fill>(%target_ref, %zero_u32, %one_u32) : (reg<cmd.buffer_ref>, reg<cmd.u32>, reg<cmd.u32>)
  low.op<cmd.fill.barrier>(%target_ref, %zero_u32, %one_u32) : (reg<cmd.buffer_ref>, reg<cmd.u32>, reg<cmd.u32>)
  low.op<cmd.fill.barrier>(%target_ref, %zero_u32, %one_u32) {source_domain = "transfer"} : (reg<cmd.buffer_ref>, reg<cmd.u32>, reg<cmd.u32>)
  low.op<cmd.fill.barrier>(%target_ref, %zero_u32, %one_u32) {target_domain = "transfer"} : (reg<cmd.buffer_ref>, reg<cmd.u32>, reg<cmd.u32>)
  low.return
}
)");
  ASSERT_NE(module, nullptr);

  loom_cmd_program_root_t root = {
      .function_op = FindSymbol(module.get(), IREE_SV("moved_binding")),
  };
  root.abi_layout.rebindable_binding_count = 1;
  root.transient.binding_index = UINT32_MAX;
  loom_cmd_program_plan_t plan = {
      .root_module = module.get(),
      .roots = &root,
      .root_count = 1,
  };

  iree_byte_span_t data = iree_byte_span_empty();
  IREE_ASSERT_OK(loom_cmd_program_plan_serialize_root(
      &plan, 0, /*report=*/nullptr, iree_allocator_system(), &data));
  loom_cmd_program_t program = {};
  IREE_ASSERT_OK(loom_cmd_program_parse(
      iree_make_const_byte_span(data.data, data.data_length), &program));
  EXPECT_EQ(program.requirements.rebindable_binding_count, 1u);
  const loom_cmd_program_dependency_t expected[] = {
      {0, 0},
      {LOOM_CMD_PROGRAM_DOMAIN_ALL, LOOM_CMD_PROGRAM_DOMAIN_ALL},
      {LOOM_CMD_PROGRAM_DOMAIN_TRANSFER, LOOM_CMD_PROGRAM_DOMAIN_ALL},
      {LOOM_CMD_PROGRAM_DOMAIN_ALL, LOOM_CMD_PROGRAM_DOMAIN_TRANSFER},
  };
  ASSERT_EQ(program.commands.count, IREE_ARRAYSIZE(expected));
  for (uint32_t i = 0; i < program.commands.count; ++i) {
    const auto command = loom_cmd_program_command_at(&program, i);
    EXPECT_EQ(command.kind, LOOM_CMD_PROGRAM_COMMAND_KIND_FILL);
    EXPECT_EQ(command.dependency.source, expected[i].source);
    EXPECT_EQ(command.dependency.target, expected[i].target);
  }
  iree_allocator_free(iree_allocator_system(), data.data);
}

}  // namespace
}  // namespace loom
