// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "iree/async/frontier_tracker.h"
#include "iree/async/util/proactor_pool.h"
#include "iree/base/internal/arena.h"
#include "iree/base/status_cc.h"
#include "iree/hal/api.h"
#include "iree/hal/driver/amd/registration/driver_module.h"
#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/hal/slab_pool.h"
#include "iree/schemas/xdna_transaction.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/codegen/low/text_asm.h"
#include "loom/format/text/parser.h"
#include "loom/ir/context.h"
#include "loom/ops/op_registry.h"
#include "loom/target/arch/amd/xdna/aie2/descriptors/low_registry.h"
#include "loom/target/arch/amd/xdna/aie2/emit/artifact.h"
#include "loom/target/arch/amd/xdna/aie2/ops/registry.h"
#include "loom/target/arch/amd/xdna/aie2/provider.h"
#include "loom/target/arch/amd/xdna/array/artifact.h"
#include "loom/target/emit/native/xdna/elf_compiler_provider.h"
#include "loom/target/low_descriptor_registry.h"
#include "loom/target/reporting/report.h"
#include "loom/target/types.h"
#include "loom/testing/diagnostic_matchers.h"

namespace loom {
namespace {

using ::loom::testing::DiagnosticEmissionCapture;

static std::vector<uint8_t> CloneByteSequence(iree_byte_sequence_t* sequence) {
  iree_byte_span_t span = iree_byte_span_empty();
  IREE_CHECK_OK(
      iree_byte_sequence_clone(sequence, iree_allocator_system(), &span));
  std::vector<uint8_t> bytes(span.data, span.data + span.data_length);
  iree_allocator_free(iree_allocator_system(), span.data);
  return bytes;
}

// Minimal live Phoenix HAL session used by the native scenario. Device
// creation failures are returned as status so tests can skip cleanly when the
// endpoint is unavailable.
class LivePhoenixHal {
 public:
  LivePhoenixHal() = default;
  ~LivePhoenixHal() { Close(); }

  iree_status_t Open() {
    iree_hal_driver_registry_t* registry = nullptr;
    IREE_RETURN_IF_ERROR(
        iree_hal_driver_registry_allocate(iree_allocator_system(), &registry));
    registry_ = registry;
    IREE_RETURN_IF_ERROR(iree_hal_amd_driver_module_register(registry_));
    IREE_RETURN_IF_ERROR(iree_hal_driver_registry_acquire_driver(
        registry_, IREE_SV("xdna"), &driver_));
    iree_host_size_t info_count = 0;
    iree_hal_device_info_t* infos = nullptr;
    IREE_RETURN_IF_ERROR(iree_hal_driver_query_available_devices(
        driver_, IREE_SV("xdna"), iree_allocator_system(), &info_count,
        &infos));
    std::string endpoint_path;
    if (info_count) {
      endpoint_path.assign(infos[0].path.data, infos[0].path.size);
    }
    iree_allocator_free(iree_allocator_system(), infos);
    if (endpoint_path.empty()) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "no native XDNA endpoint found");
    }
    IREE_RETURN_IF_ERROR(iree_async_proactor_pool_create(
        1, nullptr, iree_async_proactor_pool_options_default(),
        iree_allocator_system(), &pool_));
    iree_hal_device_create_params_t params =
        iree_hal_device_create_params_default();
    params.proactor_pool = pool_;
    IREE_RETURN_IF_ERROR(iree_hal_driver_create_device_by_path(
        driver_, IREE_SV("xdna"), iree_make_cstring_view(endpoint_path.c_str()),
        0, nullptr, &params, iree_allocator_system(), &device_));
    iree_hal_driver_release(driver_);
    driver_ = nullptr;
    iree_hal_driver_registry_free(registry_);
    registry_ = nullptr;
    iree_async_proactor_pool_release(pool_);
    pool_ = nullptr;
    queue_ = iree_hal_device_queue(device_, 0, 0);
    if (!queue_) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "device has no provisioned XDNA queue");
    }
    const iree_hal_executable_target_selection_t selection = {
        .family = IREE_SV("xdna"),
    };
    const iree_hal_executable_target_selection_result_t result =
        iree_hal_device_spec_select_executable_target(
            iree_hal_device_spec(device_), &selection);
    if (result.outcome !=
        IREE_HAL_EXECUTABLE_TARGET_SELECTION_OUTCOME_SELECTED) {
      return iree_make_status(IREE_STATUS_UNAVAILABLE,
                              "device exposes no selectable XDNA executable "
                              "target");
    }
    target_ = result.target;
    const std::string target_key(target_->target_key.data,
                                 target_->target_key.size);
    if (target_key.find("amd.xdna.phoenix.") == std::string::npos) {
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "requires a Phoenix/AIE2 executable target, got %s",
          target_key.c_str());
    }
    iree_async_frontier_tracker_t* frontier = nullptr;
    IREE_RETURN_IF_ERROR(iree_async_frontier_tracker_create(
        iree_async_frontier_tracker_options_default(), iree_allocator_system(),
        &frontier));
    iree_status_t status = iree_hal_device_group_create_from_device(
        device_, frontier, iree_allocator_system(), &device_group_);
    iree_async_frontier_tracker_release(frontier);
    IREE_RETURN_IF_ERROR(status);
    const iree_hal_pool_family_access_t access = {
        .family = iree_hal_queue_family(queue_),
        .usage = IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_STORAGE,
        .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA,
    };
    const iree_hal_pool_scope_t scope = {
        .family_count = 1,
        .families = &access,
        .host =
            {
                .access = IREE_HAL_MEMORY_ACCESS_ALL,
                .modes = IREE_HAL_MAPPING_MODE_SCOPED,
            },
    };
    iree_hal_slab_pool_options_t options;
    iree_hal_slab_pool_options_initialize(&options);
    return iree_hal_slab_pool_create(device_group_, scope, &options,
                                     iree_allocator_system(), &memory_pool_);
  }

  iree_status_t Run(iree_string_view_t function_name,
                    iree_const_byte_span_t executable_bytes,
                    iree_hal_buffer_t* input, iree_hal_buffer_t* output) {
    iree_hal_executable_load_params_t load_params;
    iree_hal_executable_load_params_initialize(&load_params);
    load_params.executable_data = executable_bytes;
    IREE_RETURN_IF_ERROR(iree_hal_executable_load(
        iree_hal_queue_family(queue_), target_, &load_params, &executable_));
    IREE_RETURN_IF_ERROR(iree_hal_executable_lookup_function_by_name(
        executable_, function_name, &function_));
    iree_hal_semaphore_t* done = nullptr;
    IREE_RETURN_IF_ERROR(
        iree_hal_semaphore_create(device_, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
                                  0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &done));
    semaphore_ = done;
    const iree_hal_buffer_ref_t bindings[] = {
        iree_hal_make_buffer_ref(input, 0, 64),
        iree_hal_make_buffer_ref(output, 0, 64),
    };
    uint64_t completion = 1;
    IREE_RETURN_IF_ERROR(iree_hal_queue_dispatch(
        queue_, {}, {1, &done, &completion}, executable_, function_,
        iree_hal_make_static_dispatch_config(1, 1, 1),
        iree_const_byte_span_empty(), {IREE_ARRAYSIZE(bindings), bindings},
        /*barriers=*/nullptr, IREE_HAL_DISPATCH_FLAG_NONE));
    iree_hal_executable_release(executable_);
    executable_ = nullptr;
    return iree_hal_semaphore_wait(done, completion,
                                   iree_make_timeout_ms(10000),
                                   IREE_ASYNC_WAIT_FLAG_NONE);
  }

  iree_status_t AllocateBuffer(size_t byte_length,
                               iree_hal_buffer_t** out_buffer) {
    IREE_RETURN_IF_ERROR(iree_hal_pool_allocate_buffer(
        memory_pool_, iree_hal_make_pool_reservation_request(byte_length, 1),
        iree_infinite_timeout(), out_buffer));
    return iree_ok_status();
  }

  void Close() {
    iree_hal_semaphore_release(semaphore_);
    semaphore_ = nullptr;
    for (iree_hal_buffer_t* buffer : buffers_) {
      iree_hal_buffer_release(buffer);
    }
    buffers_.clear();
    iree_hal_executable_release(executable_);
    executable_ = nullptr;
    iree_hal_pool_release(memory_pool_);
    memory_pool_ = nullptr;
    iree_hal_device_group_release(device_group_);
    device_group_ = nullptr;
    iree_hal_device_release(device_);
    device_ = nullptr;
    iree_async_proactor_pool_release(pool_);
    pool_ = nullptr;
    iree_hal_driver_release(driver_);
    driver_ = nullptr;
    iree_hal_driver_registry_free(registry_);
    registry_ = nullptr;
  }

  void TrackBuffer(iree_hal_buffer_t* buffer) {
    if (buffer) {
      buffers_.push_back(buffer);
    }
  }

 private:
  iree_hal_driver_registry_t* registry_ = nullptr;
  iree_hal_driver_t* driver_ = nullptr;
  iree_async_proactor_pool_t* pool_ = nullptr;
  iree_hal_device_t* device_ = nullptr;
  iree_hal_queue_t* queue_ = nullptr;
  const iree_hal_executable_target_t* target_ = nullptr;
  iree_hal_device_group_t* device_group_ = nullptr;
  iree_hal_pool_t* memory_pool_ = nullptr;
  iree_hal_executable_t* executable_ = nullptr;
  iree_hal_executable_function_t function_ =
      iree_hal_executable_function_invalid();
  iree_hal_semaphore_t* semaphore_ = nullptr;
  std::vector<iree_hal_buffer_t*> buffers_;
};

class Aie2EndToEndTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(),
                                     &block_pool_);
    iree_arena_initialize(&block_pool_, &arena_);
    loom_context_initialize(iree_allocator_system(), &context_);
    IREE_ASSERT_OK(loom_op_registry_register_all_dialects(&context_));
    IREE_ASSERT_OK(loom_aie2_target_provider.register_context(&context_));
    IREE_ASSERT_OK(loom_context_finalize(&context_));
    loom_aie2_low_descriptor_registry_initialize(&low_registry_);
  }

  void TearDown() override {
    loom_context_deinitialize(&context_);
    iree_arena_deinitialize(&arena_);
    iree_arena_block_pool_deinitialize(&block_pool_);
  }

  std::vector<uint8_t> CompileProduct(const std::string& source,
                                      const char* function_name,
                                      uint32_t expected_commands) {
    loom_text_parse_options_t parse_options = {.max_errors = 20};
    loom_low_descriptor_text_asm_environment_initialize(
        &low_registry_.registry, &parse_options.low_asm_environment);
    loom_module_t* module = nullptr;
    IREE_CHECK_OK(loom_text_parse(iree_make_cstring_view(source.c_str()),
                                  IREE_SV("aie2_e2e.loom"), &context_,
                                  &block_pool_, &parse_options, &module));
    if (!module) {
      ADD_FAILURE() << "failed to parse AIE2 end-to-end source";
      return {};
    }
    DiagnosticEmissionCapture capture;
    loom_target_emit_request_t request = {};
    request.module = module;
    request.low_descriptor_registry = &low_registry_.registry;
    request.flags = LOOM_TARGET_EMIT_REQUEST_FLAG_RETAIN_TARGET_BUNDLE;
    request.diagnostic_emitter = capture.emitter();
    request.scratch_arena = &arena_;
    request.allocator = iree_allocator_system();
    const loom_xdna_artifact_backend_t* backends[] = {
        &loom_aie2_artifact_backend};
    bool emitted = false;
    loom_target_emit_artifact_t artifact = {};
    IREE_CHECK_OK(loom_xdna_emit_artifact(
        &request, backends, IREE_ARRAYSIZE(backends), &emitted, &artifact));
    if (!capture.emissions.empty()) {
      ADD_FAILURE() << "diagnostic emitted during AIE2 end-to-end compile";
    }
    if (!emitted) {
      ADD_FAILURE() << "AIE2 artifact was not emitted";
      loom_module_free(module);
      return {};
    }
    EXPECT_EQ(artifact.target_artifact_format,
              LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION);
    if (!artifact.contents) {
      ADD_FAILURE() << "AIE2 artifact has no contents";
      loom_module_free(module);
      return {};
    }
    std::vector<uint8_t> bytes = CloneByteSequence(artifact.contents);

    // Validate the serialized transaction product through the runtime schema
    // and HAL image loader before any hardware access.
    iree_xdna_transaction_target_t target = {};
    iree_xdna_transaction_target_initialize_phoenix(1, &target);
    iree_xdna_transaction_image_t image = {};
    iree_xdna_transaction_issue_t issue = {};
    IREE_EXPECT_OK(iree_xdna_transaction_image_parse(
        iree_make_const_byte_span(bytes.data(), bytes.size()), &target, &image,
        &issue));
    EXPECT_EQ(image.header.required_column_count, 1u);
    EXPECT_EQ(image.header.binding_count, 2u);
    EXPECT_EQ(image.header.command_count, expected_commands);
    const auto entry = iree_xdna_transaction_image_entry(&image, 0);
    EXPECT_TRUE(iree_string_view_equal(
        iree_xdna_transaction_image_entry_name(&image, &entry),
        iree_make_cstring_view(function_name)));
    const auto binding = iree_xdna_transaction_image_binding(&image, 0);
    EXPECT_EQ(binding.minimum_byte_length, 8u);
    EXPECT_EQ(
        iree_xdna_transaction_image_binding(&image, 1).minimum_byte_length, 8u);
    const auto hal_target = iree_hal_amd_xdna_image_target_aie2(1, 6);
    iree_hal_amd_xdna_image_t* loaded_image = nullptr;
    IREE_EXPECT_OK(iree_hal_amd_xdna_image_allocate(
        artifact.contents, &hal_target, iree_allocator_system(),
        &loaded_image));
    if (loaded_image) {
      EXPECT_TRUE(iree_hal_amd_xdna_image_is_aie2_transaction(loaded_image));
    }
    iree_hal_amd_xdna_image_free(loaded_image);
    loom_target_emit_artifact_release(&artifact);
    loom_module_free(module);
    return bytes;
  }

  void DispatchAndCheck(iree_string_view_t function_name,
                        const std::vector<uint8_t>& product_bytes,
                        const std::array<uint32_t, 2>& input,
                        const std::array<uint32_t, 2>& expected) {
    LivePhoenixHal hal;
    iree_status_t open_status = hal.Open();
    if (!iree_status_is_ok(open_status)) {
      GTEST_SKIP() << "Phoenix hardware unavailable: "
                   << iree::Status(std::move(open_status)).ToString();
    }
    iree_hal_buffer_t* input_buffer = nullptr;
    IREE_ASSERT_OK(hal.AllocateBuffer(64, &input_buffer));
    hal.TrackBuffer(input_buffer);
    iree_hal_buffer_t* output_buffer = nullptr;
    IREE_ASSERT_OK(hal.AllocateBuffer(64, &output_buffer));
    hal.TrackBuffer(output_buffer);
    uint8_t input_bytes[64];
    std::memset(input_bytes, 0xA5, sizeof(input_bytes));
    std::memcpy(input_bytes, input.data(), sizeof(input));
    uint8_t output_bytes[64];
    std::memset(output_bytes, 0x5A, sizeof(output_bytes));
    IREE_ASSERT_OK(iree_hal_buffer_map_write(input_buffer, 0, input_bytes,
                                             sizeof(input_bytes)));
    IREE_ASSERT_OK(iree_hal_buffer_map_write(output_buffer, 0, output_bytes,
                                             sizeof(output_bytes)));
    IREE_ASSERT_OK(hal.Run(
        function_name,
        iree_make_const_byte_span(product_bytes.data(), product_bytes.size()),
        input_buffer, output_buffer));
    uint8_t actual[64] = {};
    IREE_ASSERT_OK(
        iree_hal_buffer_map_read(output_buffer, 0, actual, sizeof(actual)));
    for (size_t i = 0; i < input.size(); ++i) {
      const uint32_t value = (uint32_t)actual[i * 4 + 0] |
                             ((uint32_t)actual[i * 4 + 1] << 8) |
                             ((uint32_t)actual[i * 4 + 2] << 16) |
                             ((uint32_t)actual[i * 4 + 3] << 24);
      EXPECT_EQ(value, expected[i]) << "word " << i;
    }
    for (size_t i = sizeof(input); i < sizeof(actual); ++i) {
      EXPECT_EQ(actual[i], 0x5Au) << "guard byte " << i;
    }
  }

  iree_arena_block_pool_t block_pool_;
  iree_arena_allocator_t arena_;
  loom_context_t context_ = {};
  loom_target_low_descriptor_registry_t low_registry_ = {};
};

constexpr char kScalarElementwiseSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker_add3() asm {
  %c = movxm.lng.cg.bank.mmvscldstcg.er 3
  %pin0 = movxm.lng.cg.bank.mmvscldstcg.ep 458752
  %v0 = lda.dms.lda.idx.imm.bank.mldascl.er %pin0, 0
  %r0 = add %v0, %c
  %pout0 = movxm.lng.cg.bank.mmvscldstcg.ep 458768
  st.memory.i32.imm %r0, %pout0, 0
  %pin1 = movxm.lng.cg.bank.mmvscldstcg.ep 458756
  %v1 = lda.dms.lda.idx.imm.bank.mldascl.er %pin1, 0
  %r1 = add %v1, %c
  %pout1 = movxm.lng.cg.bank.mmvscldstcg.ep 458772
  st.memory.i32.imm %r1, %pout1, 0
  return
}
low.func.def public retain target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 2}) @kernel() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  group 1
  dma.load 0, 0, 0, 2, 0, 8 {acquire_lock = 0, release_lock = 1}
  group 1
  program.run @worker_add3, 0, 2 {storage_bytes = 24}
  group 1
  dma.store 1, 0, 0, 2, 16, 8 {acquire_lock = 1, release_lock = 0}
  return
}
)";

constexpr char kMultiTileSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker_row2_add3() asm {
  %c = movxm.lng.cg.bank.mmvscldstcg.er 3
  %pin0 = movxm.lng.cg.bank.mmvscldstcg.ep 458752
  %v0 = lda.dms.lda.idx.imm.bank.mldascl.er %pin0, 0
  %r0 = add %v0, %c
  %pout0 = movxm.lng.cg.bank.mmvscldstcg.ep 458752
  st.memory.i32.imm %r0, %pout0, 0
  %pin1 = movxm.lng.cg.bank.mmvscldstcg.ep 458756
  %v1 = lda.dms.lda.idx.imm.bank.mldascl.er %pin1, 0
  %r1 = add %v1, %c
  %pout1 = movxm.lng.cg.bank.mmvscldstcg.ep 458756
  st.memory.i32.imm %r1, %pout1, 0
  return
}
low.func.def target<amd.xdna.aie2.core>(@core) @worker_row3_add5() asm {
  %c = movxm.lng.cg.bank.mmvscldstcg.er 5
  %pin0 = movxm.lng.cg.bank.mmvscldstcg.ep 262144
  %v0 = lda.dms.lda.idx.imm.bank.mldascl.er %pin0, 0
  %r0 = add %v0, %c
  %pout0 = movxm.lng.cg.bank.mmvscldstcg.ep 458752
  st.memory.i32.imm %r0, %pout0, 0
  %pin1 = movxm.lng.cg.bank.mmvscldstcg.ep 262148
  %v1 = lda.dms.lda.idx.imm.bank.mldascl.er %pin1, 0
  %r1 = add %v1, %c
  %pout1 = movxm.lng.cg.bank.mmvscldstcg.ep 458756
  st.memory.i32.imm %r1, %pout1, 0
  return
}
low.func.def public retain target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 2}) @kernel() asm {
  lock.init 0, 2, 0, 1
  lock.init 0, 2, 1, 0
  lock.init 0, 3, 0, 1
  lock.init 0, 3, 1, 0
  group 1
  dma.load 0, 0, 0, 2, 0, 8 {acquire_lock = 0, release_lock = 1}
  group 1
  program.run @worker_row2_add3, 0, 2 {storage_bytes = 8}
  group 1
  program.run @worker_row3_add5, 0, 3 {storage_bytes = 8}
  group 1
  dma.store 1, 0, 0, 3, 0, 8 {acquire_lock = 0, release_lock = 1}
  return
}
)";

TEST_F(Aie2EndToEndTest, CompilesMultipleEntryTransactionProduct) {
  constexpr char kSource[] = R"(
aie2.target<core> @core
aie2.target<array> @array {device_profile = "amd.xdna.phoenix.1502_00:1x6"}
low.func.def target<amd.xdna.aie2.core>(@core) @worker_a() asm {
  return
}
low.func.def target<amd.xdna.aie2.core>(@core) @worker_b() asm {
  return
}
low.func.def public retain target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry_a() asm {
  group 1
  program.run @worker_a, 0, 2
  return
}
low.func.def public retain target<amd.xdna.aie2.array>(@array) abi(array_program) abi_layout({binding_count = 0}) @entry_b() asm {
  group 1
  program.run @worker_b, 0, 2
  return
}
)";
  loom_text_parse_options_t parse_options = {.max_errors = 20};
  loom_low_descriptor_text_asm_environment_initialize(
      &low_registry_.registry, &parse_options.low_asm_environment);
  loom_module_t* module = nullptr;
  IREE_ASSERT_OK(loom_text_parse(iree_make_cstring_view(kSource),
                                 IREE_SV("aie2_e2e.loom"), &context_,
                                 &block_pool_, &parse_options, &module));
  DiagnosticEmissionCapture capture;
  loom_target_emit_request_t request = {};
  request.module = module;
  request.low_descriptor_registry = &low_registry_.registry;
  request.flags = LOOM_TARGET_EMIT_REQUEST_FLAG_RETAIN_TARGET_BUNDLE;
  request.diagnostic_emitter = capture.emitter();
  request.scratch_arena = &arena_;
  request.allocator = iree_allocator_system();
  const loom_xdna_artifact_backend_t* backends[] = {
      &loom_aie2_artifact_backend};
  bool emitted = false;
  loom_target_emit_artifact_t artifact = {};
  IREE_ASSERT_OK(loom_xdna_emit_artifact(
      &request, backends, IREE_ARRAYSIZE(backends), &emitted, &artifact));
  ASSERT_TRUE(capture.emissions.empty());
  ASSERT_TRUE(emitted);
  ASSERT_TRUE(artifact.contents != nullptr);
  std::vector<uint8_t> bytes = CloneByteSequence(artifact.contents);
  iree_xdna_transaction_target_t target = {};
  iree_xdna_transaction_target_initialize_phoenix(1, &target);
  iree_xdna_transaction_image_t image = {};
  iree_xdna_transaction_issue_t issue = {};
  IREE_ASSERT_OK(iree_xdna_transaction_image_parse(
      iree_make_const_byte_span(bytes.data(), bytes.size()), &target, &image,
      &issue));
  EXPECT_EQ(image.header.entry_count, 2u);
  EXPECT_EQ(image.header.command_count, 2u);
  EXPECT_EQ(image.header.invocation_count, 2u);
  const auto entry0 = iree_xdna_transaction_image_entry(&image, 0);
  const auto entry1 = iree_xdna_transaction_image_entry(&image, 1);
  EXPECT_TRUE(iree_string_view_equal(
      iree_xdna_transaction_image_entry_name(&image, &entry0),
      IREE_SV("entry_a")));
  EXPECT_TRUE(iree_string_view_equal(
      iree_xdna_transaction_image_entry_name(&image, &entry1),
      IREE_SV("entry_b")));
  EXPECT_EQ(entry0.first_command, 0u);
  EXPECT_EQ(entry0.command_count, 1u);
  EXPECT_EQ(entry1.first_command, 1u);
  EXPECT_EQ(entry1.command_count, 1u);
  iree_hal_amd_xdna_image_t* loaded_image = nullptr;
  const auto hal_target = iree_hal_amd_xdna_image_target_aie2(1, 6);
  IREE_EXPECT_OK(iree_hal_amd_xdna_image_allocate(
      artifact.contents, &hal_target, iree_allocator_system(), &loaded_image));
  if (loaded_image) {
    EXPECT_TRUE(iree_hal_amd_xdna_image_is_aie2_transaction(loaded_image));
  }
  iree_hal_amd_xdna_image_free(loaded_image);
  loom_target_emit_artifact_release(&artifact);
  loom_module_free(module);
}

TEST_F(Aie2EndToEndTest, SelectsPhoenixOfflineProfile) {
  const loom_target_profile_t* profile = nullptr;
  IREE_ASSERT_OK(loom_xdna_select_profile(
      IREE_SV("amd.xdna.phoenix.1502_00:1x6"), &profile));
  ASSERT_NE(profile, nullptr);
  EXPECT_TRUE(iree_string_view_equal(loom_xdna_deployment_key(profile),
                                     IREE_SV("amd.xdna.phoenix.1502_00:1x6")));
  const loom_target_profile_t* matched = loom_xdna_match_partition(
      IREE_SV("amd.xdna.phoenix.1502_00:1x6"), nullptr);
  EXPECT_EQ(matched, profile);
}

TEST_F(Aie2EndToEndTest, CompilesAndExecutesScalarElementwiseDmaKernel) {
  const std::vector<uint8_t> product =
      CompileProduct(kScalarElementwiseSource, "kernel", 3);
  ASSERT_FALSE(product.empty());
  const std::array<uint32_t, 2> input = {10u, 0xFFFFFFFBu};
  const std::array<uint32_t, 2> expected = {13u, 0xFFFFFFFEu};
  DispatchAndCheck(IREE_SV("kernel"), product, input, expected);
}

TEST_F(Aie2EndToEndTest, CompilesAndExecutesMultiTileHandoffKernel) {
  const std::vector<uint8_t> product =
      CompileProduct(kMultiTileSource, "kernel", 4);
  ASSERT_FALSE(product.empty());
  const std::array<uint32_t, 2> input = {100u, 0xFFFFFFF0u};
  const std::array<uint32_t, 2> expected = {108u, 0xFFFFFFF8u};
  DispatchAndCheck(IREE_SV("kernel"), product, input, expected);
}

}  // namespace
}  // namespace loom
