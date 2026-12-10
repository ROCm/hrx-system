// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/target/arch/amd/xdna/aie2p/emit/artifact.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "iree/hal/driver/amd/xdna/image/image.h"
#include "iree/hal/driver/amd/xdna/image/target.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/target/arch/amd/xdna/aie2p/provider.h"
#include "loom/target/arch/amd/xdna/array/artifact_test_base.h"
#include "loom/target/arch/amd/xdna/error_catalog.h"
#include "loom/testing/diagnostic_matchers.h"
#include "loom/testing/module_ptr.h"

namespace loom {
namespace {

using ::loom::testing::DiagnosticEmissionCapture;
using ::loom::testing::ModulePtr;

bool ContainsCString(iree_const_byte_span_t bytes, const char* value) {
  const size_t value_length = std::strlen(value) + 1u;
  return std::search(bytes.data, bytes.data + bytes.data_length, value,
                     value + value_length) != bytes.data + bytes.data_length;
}

constexpr char kResidentNeighborSource[] = R"(
aie2p.target<array> @array_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
aie2p.target<core> @core_target {device_profile = "amd.xdna.strix_halo.17f0_11"}

low.func.def retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) @resident_neighbor() asm {
  %channel_capacity = constant.u32 1 : reg<aie2p.array.scalar : index>
  %records_per_activation = constant.u32 1 : reg<aie2p.array.scalar : index>
  %first_lane = constant.u32 0 : reg<aie2p.array.scalar : index>
  %second_lane = constant.u32 1 : reg<aie2p.array.scalar : index>
  %worker_count = constant.u32 2 : reg<aie2p.array.scalar : index>
  %column = constant.u32 0 : reg<aie2p.array.scalar : index>
  %producer_row = constant.u32 2 : reg<aie2p.array.scalar : index>
  %consumer_row = constant.u32 3 : reg<aie2p.array.scalar : index>
  %group = group %worker_count
  %producer = worker %group, %first_lane, @produce_i16
  %consumer = worker %group, %second_lane, @consume_i16
  %sender = sender %producer, 0 : reg<aie2p.array.sender : tile<1xi16>>
  %receiver = receiver %consumer, 0 : reg<aie2p.array.receiver : tile<1xi16>>
  %channel = channel %sender, %receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi16>>
  constrain.location %producer, %column, %producer_row
  constrain.location %consumer, %column, %consumer_row
  return
}

low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @produce_i16() asm {
  %output = resource<native_pointer> {index = 0, source_type = buffer} : reg<aie2p.ep>
  return
}

low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @consume_i16() asm {
  %input = resource<native_pointer> {index = 0, source_type = buffer} : reg<aie2p.ep>
  return
}
)";

constexpr char kSharedResidentSource[] = R"(
aie2p.target<array> @array_target {device_profile = "amd.xdna.strix_halo.17f0_11:2x6"}
aie2p.target<core> @core_target {device_profile = "amd.xdna.strix_halo.17f0_11"}

low.func.def retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) abi_layout({binding_count = 4}) @shared_resident() asm {
  %channel_capacity = constant.u32 1 : reg<aie2p.array.scalar : index>
  %records_per_activation = constant.u32 1 : reg<aie2p.array.scalar : index>
  %worker_count = constant.u32 2 : reg<aie2p.array.scalar : index>
  %first_lane = constant.u32 0 : reg<aie2p.array.scalar : index>
  %second_lane = constant.u32 1 : reg<aie2p.array.scalar : index>
  %column = constant.u32 0 : reg<aie2p.array.scalar : index>
  %first_row = constant.u32 2 : reg<aie2p.array.scalar : index>
  %second_row = constant.u32 3 : reg<aie2p.array.scalar : index>
  %group = group %worker_count
  %first = worker %group, %first_lane, @forward
  %second = worker %group, %second_lane, @forward
  %first_input = binding 0, "read"
  %second_input = binding 1, "read"
  %first_output = binding 2, "write"
  %second_output = binding 3, "write"
  %first_input_sender = sender %first_input, 0 : reg<aie2p.array.sender : tile<1xi32>>
  %first_input_receiver = receiver %first, 0 : reg<aie2p.array.receiver : tile<1xi32>>
  %first_input_channel = channel %first_input_sender, %first_input_receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi32>>
  %second_input_sender = sender %second_input, 0 : reg<aie2p.array.sender : tile<1xi32>>
  %second_input_receiver = receiver %second, 0 : reg<aie2p.array.receiver : tile<1xi32>>
  %second_input_channel = channel %second_input_sender, %second_input_receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi32>>
  %first_output_sender = sender %first, 1 : reg<aie2p.array.sender : tile<1xi32>>
  %first_output_receiver = receiver %first_output, 0 : reg<aie2p.array.receiver : tile<1xi32>>
  %first_output_channel = channel %first_output_sender, %first_output_receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi32>>
  %second_output_sender = sender %second, 1 : reg<aie2p.array.sender : tile<1xi32>>
  %second_output_receiver = receiver %second_output, 0 : reg<aie2p.array.receiver : tile<1xi32>>
  %second_output_channel = channel %second_output_sender, %second_output_receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi32>>
  constrain.location %first, %column, %first_row
  constrain.location %second, %column, %second_row
  return
}

low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @forward() asm {
  %input = resource<native_pointer> {index = 0, source_type = buffer} : reg<aie2p.ep>
  %output = resource<native_pointer> {index = 1, source_type = buffer} : reg<aie2p.ep>
  return
}
)";

constexpr char kSharedConfigurationWorkerSource[] = R"(
aie2p.target<configuration> @configuration_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
aie2p.target<configuration> @partition_target {device_profile = "amd.xdna.strix_halo.17f0_11:2x6"}
aie2p.target<core> @core_target {device_profile = "amd.xdna.strix_halo.17f0_11"}

low.func.def public retain target<amd.xdna.aie2p.configuration>(@configuration_target) abi(array_program) @first() asm {
  %columns = constant 1 : reg<aie2p.config.scalar : i64>
  entry %columns, @initialize, @invoke
  return
}

low.func.def public retain target<amd.xdna.aie2p.configuration>(@partition_target) abi(array_program) @second() asm {
  %columns = constant 1 : reg<aie2p.config.scalar : i64>
  entry %columns, @initialize, @invoke
  return
}

low.func.def target<amd.xdna.aie2p.configuration>(@configuration_target) @initialize() asm {
  %column = constant 0 : reg<aie2p.config.scalar : i64>
  %row = constant 2 : reg<aie2p.config.scalar : i64>
  program.load %column, %row, @worker
  return
}

low.func.def target<amd.xdna.aie2p.configuration>(@configuration_target) @invoke() asm {
  return
}

low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @worker() asm {
  %one = mova.i32 1
  %two = mova.i32 2
  %four = mova.i32 4
  %eight = mova.i32 8
  %sixteen = mova.i32 16
  return
}
)";

constexpr char kCoreRootSource[] = R"(
aie2p.target<core> @core_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
low.func.def retain target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @core_root() asm {
  return
}
)";

constexpr char kGenericProfileSource[] = R"(
aie2p.target<array> @array_target
low.func.def retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) @generic_array() asm {
  return
}
)";

constexpr char kEmptyArraySource[] = R"(
aie2p.target<array> @array_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
low.func.def retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) @empty_array() asm {
  return
}
)";

constexpr char kMixedProfileSource[] = R"(
aie2p.target<array> @strix_target {device_profile = "amd.xdna.strix.17f0_10"}
aie2p.target<array> @halo_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
low.func.def retain target<amd.xdna.aie2p.array>(@strix_target) abi(array_program) @strix_array() asm {
  return
}
low.func.def retain target<amd.xdna.aie2p.array>(@halo_target) abi(array_program) @halo_array() asm {
  return
}
)";

constexpr char kAggregateBindingOverflowSource[] = R"(
aie2p.target<configuration> @configuration_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
aie2p.target<array> @array_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
aie2p.target<core> @core_target {device_profile = "amd.xdna.strix_halo.17f0_11"}
low.func.def retain target<amd.xdna.aie2p.configuration>(@configuration_target) abi(array_program) @configuration_entry() asm {
  %columns = constant 1 : reg<aie2p.config.scalar : i64>
  entry %columns, @initialize, @invoke
  return
}
low.func.def target<amd.xdna.aie2p.configuration>(@configuration_target) @initialize() asm {
  %column = constant 0 : reg<aie2p.config.scalar : i64>
  %row = constant 2 : reg<aie2p.config.scalar : i64>
  program.load %column, %row, @configuration_worker
  return
}
low.func.def target<amd.xdna.aie2p.configuration>(@configuration_target) @invoke() asm {
  return
}
low.func.def retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) abi_layout({binding_count = 32768}) @first() asm {
  %channel_capacity = constant.u32 1 : reg<aie2p.array.scalar : index>
  %records_per_activation = constant.u32 1 : reg<aie2p.array.scalar : index>
  %first_lane = constant.u32 0 : reg<aie2p.array.scalar : index>
  %second_lane = constant.u32 1 : reg<aie2p.array.scalar : index>
  %worker_count = constant.u32 2 : reg<aie2p.array.scalar : index>
  %column = constant.u32 0 : reg<aie2p.array.scalar : index>
  %producer_row = constant.u32 2 : reg<aie2p.array.scalar : index>
  %consumer_row = constant.u32 3 : reg<aie2p.array.scalar : index>
  %group = group %worker_count
  %producer = worker %group, %first_lane, @produce_i16
  %consumer = worker %group, %second_lane, @consume_i16
  %sender = sender %producer, 0 : reg<aie2p.array.sender : tile<1xi16>>
  %receiver = receiver %consumer, 0 : reg<aie2p.array.receiver : tile<1xi16>>
  %channel = channel %sender, %receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi16>>
  constrain.location %producer, %column, %producer_row
  constrain.location %consumer, %column, %consumer_row
  return
}
low.func.def retain target<amd.xdna.aie2p.array>(@array_target) abi(array_program) abi_layout({binding_count = 32768}) @second() asm {
  %channel_capacity = constant.u32 1 : reg<aie2p.array.scalar : index>
  %records_per_activation = constant.u32 1 : reg<aie2p.array.scalar : index>
  %first_lane = constant.u32 0 : reg<aie2p.array.scalar : index>
  %second_lane = constant.u32 1 : reg<aie2p.array.scalar : index>
  %worker_count = constant.u32 2 : reg<aie2p.array.scalar : index>
  %column = constant.u32 0 : reg<aie2p.array.scalar : index>
  %producer_row = constant.u32 2 : reg<aie2p.array.scalar : index>
  %consumer_row = constant.u32 3 : reg<aie2p.array.scalar : index>
  %group = group %worker_count
  %producer = worker %group, %first_lane, @produce_i16
  %consumer = worker %group, %second_lane, @consume_i16
  %sender = sender %producer, 0 : reg<aie2p.array.sender : tile<1xi16>>
  %receiver = receiver %consumer, 0 : reg<aie2p.array.receiver : tile<1xi16>>
  %channel = channel %sender, %receiver, %channel_capacity, %records_per_activation : reg<aie2p.array.channel : tile<1xi16>>
  constrain.location %producer, %column, %producer_row
  constrain.location %consumer, %column, %consumer_row
  return
}
low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @produce_i16() asm {
  %output = resource<native_pointer> {index = 0, source_type = buffer} : reg<aie2p.ep>
  return
}
low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @consume_i16() asm {
  %input = resource<native_pointer> {index = 0, source_type = buffer} : reg<aie2p.ep>
  return
}
low.func.def target<amd.xdna.aie2p.core>(@core_target) abi(object_function) @configuration_worker() asm {
  return
}
)";

using XdnaArtifactTest =
    ::loom::testing::XdnaArtifactTestBase<&loom_aie2p_target_provider,
                                          &loom_aie2p_artifact_backend>;

TEST_F(XdnaArtifactTest, EmitsPrivateRetainedControlFreeResidentProduct) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kResidentNeighborSource), &module));

  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), {}, &compile_report_,
                         iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  ASSERT_NE(artifact_.contents, nullptr);
  EXPECT_EQ(compile_report_.artifact_kind,
            LOOM_TARGET_COMPILE_ARTIFACT_KIND_HAL_EXECUTABLE);
  EXPECT_TRUE(iree_string_view_equal(compile_report_.target_family_name,
                                     IREE_SV("amd.xdna.aie2p")));
  EXPECT_TRUE(iree_string_view_equal(compile_report_.target_key,
                                     IREE_SV("amd.xdna.strix_halo.17f0_11")));

  const auto image_target = iree_hal_amd_xdna_image_target_aie2p(
      IREE_SV("amd.xdna.strix_halo.17f0_11"), 1);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &image_target, iree_allocator_system(), &image_));
  iree_byte_sequence_release(artifact_.contents);
  artifact_.contents = nullptr;

  uint32_t entry_ordinal = UINT32_MAX;
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_find_entry(
      image_, IREE_SV("resident_neighbor"), &entry_ordinal));
  const iree_hal_amd_xdna_image_tables_t* tables =
      iree_hal_amd_xdna_image_tables(image_);
  const iree_xdna_elf_entry_record_t entry =
      iree_hal_amd_xdna_image_tables_entry(tables, entry_ordinal);
  EXPECT_EQ(entry.binding_count, 0u);
  ASSERT_EQ(entry.invocation_count, 2u);

  const iree_xdna_elf_invocation_record_t establishing =
      iree_hal_amd_xdna_image_tables_invocation(tables, entry.first_invocation);
  const iree_xdna_elf_invocation_record_t continuing =
      iree_hal_amd_xdna_image_tables_invocation(tables,
                                                entry.first_invocation + 1);
  EXPECT_GT(establishing.byte_length, 16u);
  EXPECT_EQ(establishing.next_invocation, 1u);
  EXPECT_EQ(continuing.byte_length, 16u);
  EXPECT_EQ(continuing.next_invocation, 1u);
}

TEST_F(XdnaArtifactTest, CompilesSharedResidentProgramOnceForMultipleTiles) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kSharedResidentSource), &module));

  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), {}, &compile_report_,
                         iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  ASSERT_NE(artifact_.contents, nullptr);
  EXPECT_EQ(compile_report_.entry_rows.count, 1u);
  std::vector<uint8_t> artifact_storage(
      (iree_host_size_t)iree_byte_sequence_length(artifact_.contents));
  IREE_ASSERT_OK(iree_byte_sequence_read(
      artifact_.contents, 0,
      iree_make_byte_span(artifact_storage.data(), artifact_storage.size())));
  const iree_const_byte_span_t artifact_bytes = iree_make_const_byte_span(
      artifact_storage.data(), artifact_storage.size());
  EXPECT_TRUE(ContainsCString(artifact_bytes, "shared_resident$worker$0"));
  EXPECT_TRUE(ContainsCString(artifact_bytes, "shared_resident$worker$1"));

  const auto image_target = iree_hal_amd_xdna_image_target_aie2p(
      IREE_SV("amd.xdna.strix_halo.17f0_11"), 2);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &image_target, iree_allocator_system(), &image_));
  uint32_t entry_ordinal = UINT32_MAX;
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_find_entry(
      image_, IREE_SV("shared_resident"), &entry_ordinal));
}

TEST_F(XdnaArtifactTest, CompilesSharedConfigurationWorkerOnce) {
  ModulePtr module;
  IREE_ASSERT_OK(
      ParseModule(IREE_SV(kSharedConfigurationWorkerSource), &module));

  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), {}, &compile_report_,
                         iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  ASSERT_NE(artifact_.contents, nullptr);
  EXPECT_EQ(compile_report_.entry_rows.count, 1u);
  EXPECT_EQ(compile_report_.pipeline_plans.count, 2u);
  iree_host_size_t plan_count = 0;
  for (const auto* block = compile_report_.pipeline_plans.head; block;
       block = block->next) {
    const auto* plans =
        static_cast<const loom_target_compile_report_pipeline_plan_t*>(
            loom_target_compile_report_vec_const_rows(block));
    for (iree_host_size_t i = 0; i < block->count; ++i, ++plan_count) {
      EXPECT_EQ(plans[i].summary.program_count, 1u);
      EXPECT_EQ(plans[i].summary.worker_count, 1u);
    }
  }
  EXPECT_EQ(plan_count, 2u);

  const auto image_target = iree_hal_amd_xdna_image_target_aie2p(
      IREE_SV("amd.xdna.strix_halo.17f0_11"), 2);
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_allocate(
      artifact_.contents, &image_target, iree_allocator_system(), &image_));
  uint32_t entry_ordinal = UINT32_MAX;
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_find_entry(image_, IREE_SV("first"),
                                                    &entry_ordinal));
  IREE_ASSERT_OK(iree_hal_amd_xdna_image_find_entry(image_, IREE_SV("second"),
                                                    &entry_ordinal));
}

TEST_F(XdnaArtifactTest, ChecksBothPartitionAndAuthoredEntryBounds) {
  struct Case {
    // Complete array source with an exact two-column target.
    const char* source;
    // Constant selecting either a physical column or the extent of an entry.
    const char* operand;
    // Invalid replacement for the single digit following the operand.
    char value;
    // Which placement constraint was violated.
    const loom_error_def_t* error;
  };
  const Case cases[] = {
      {kSharedResidentSource, "%column = constant.u32 ", '2',
       LOOM_ERR_XDNA_013},
      {kSharedConfigurationWorkerSource, "%columns = constant ", '3',
       LOOM_ERR_XDNA_041},
      {kSharedConfigurationWorkerSource, "%column = constant ", '1',
       LOOM_ERR_XDNA_046},
  };
  for (const auto& test_case : cases) {
    SCOPED_TRACE(test_case.operand);
    std::string source = test_case.source;
    const size_t position = source.find(test_case.operand);
    ASSERT_NE(position, std::string::npos);
    source[position + std::strlen(test_case.operand)] = test_case.value;
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_null(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_FALSE(capture.emissions.empty());
    EXPECT_EQ(capture.emissions[0].error, test_case.error);
  }
}

TEST_F(XdnaArtifactTest, RejectsHelperOwnedStorageAndImportsBeforeEmission) {
  for (const char* declaration : {
           "%storage = storage {byte_alignment = 32, byte_length = 32} : "
           "low.storage<stack>",
           "%storage = storage {byte_alignment = 32, byte_length = 32} : "
           "low.storage<scratch>",
           "%storage = storage {byte_alignment = 32, byte_length = 32} : "
           "low.storage<private>",
           "%storage = storage {byte_alignment = 32, byte_length = 32} : "
           "low.storage<workgroup>",
           "%input = resource<native_pointer> {index = 0, source_type = "
           "buffer} : reg<aie2p.ep>",
       }) {
    std::string source = kSharedConfigurationWorkerSource;
    const size_t insertion = source.find("  %one = mova.i32 1");
    ASSERT_NE(insertion, std::string::npos);
    source.insert(insertion, "  low.func.call @helper() : ()\n");
    source +=
        "low.func.def target<amd.xdna.aie2p.core>(@core_target) @helper() asm "
        "{\n";
    source += declaration;
    source += "\n  return\n}\n";
    ModulePtr module;
    IREE_ASSERT_OK(
        ParseModule(iree_make_cstring_view(source.c_str()), &module));
    DiagnosticEmissionCapture capture;
    bool emitted = false;
    IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                           iree_allocator_null(), &emitted));
    EXPECT_FALSE(emitted);
    ASSERT_FALSE(capture.emissions.empty());
    EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_065);
    EXPECT_EQ(capture.emissions[0].string_params[0], "helper");
  }
}

TEST_F(XdnaArtifactTest, DiagnosesUnrepresentableStackFrameBeforeEncoding) {
  std::string source = kSharedConfigurationWorkerSource;
  const size_t insertion = source.find("  %one = mova.i32 1");
  ASSERT_NE(insertion, std::string::npos);
  source.insert(insertion,
                "  %storage = storage {byte_alignment = 64, byte_length = "
                "262144} : low.storage<stack>\n");
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(iree_make_cstring_view(source.c_str()), &module));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                         iree_allocator_system(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_FALSE(capture.emissions.empty());
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_064);
}

TEST_F(XdnaArtifactTest, RejectsNonArtifactEntryRootWithDiagnostic) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kCoreRootSource), &module));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                         iree_allocator_null(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_053);
  ASSERT_EQ(capture.emissions[0].string_params.size(), 2u);
  EXPECT_EQ(capture.emissions[0].string_params[0], "core_root");
  EXPECT_EQ(capture.emissions[0].string_params[1], "amd.xdna.aie2p.core");
}

TEST_F(XdnaArtifactTest, RejectsGenericProfileWithDiagnostic) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kGenericProfileSource), &module));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                         iree_allocator_null(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_054);
  ASSERT_EQ(capture.emissions[0].string_params.size(), 1u);
  EXPECT_EQ(capture.emissions[0].string_params[0], "generic_array");
}

TEST_F(XdnaArtifactTest, RejectsMixedProfilesWithDiagnostic) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kMixedProfileSource), &module));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                         iree_allocator_null(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_055);
  ASSERT_EQ(capture.emissions[0].string_params.size(), 3u);
  EXPECT_EQ(capture.emissions[0].string_params[0], "halo_array");
  EXPECT_EQ(capture.emissions[0].string_params[1],
            "amd.xdna.strix_halo.17f0_11");
  EXPECT_EQ(capture.emissions[0].string_params[2], "amd.xdna.strix.17f0_10");
}

TEST_F(XdnaArtifactTest, RejectsEmptyArrayWithDiagnostic) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kEmptyArraySource), &module));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), nullptr,
                         iree_allocator_null(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_018);
  ASSERT_EQ(capture.emissions[0].u32_params.size(), 2u);
  EXPECT_EQ(capture.emissions[0].u32_params[0], 0u);
  EXPECT_EQ(capture.emissions[0].u32_params[1], 0u);
}

TEST_F(XdnaArtifactTest, RejectsAggregateBindingCountBeforeResidentCompile) {
  ModulePtr module;
  IREE_ASSERT_OK(
      ParseModule(IREE_SV(kAggregateBindingOverflowSource), &module));
  DiagnosticEmissionCapture capture;
  bool emitted = false;
  IREE_ASSERT_OK(Compile(module.get(), capture.emitter(), &compile_report_,
                         iree_allocator_system(), &emitted));
  EXPECT_FALSE(emitted);
  ASSERT_EQ(capture.emissions.size(), 1u);
  EXPECT_EQ(capture.emissions[0].error, LOOM_ERR_XDNA_056);
  ASSERT_EQ(capture.emissions[0].string_params.size(), 1u);
  EXPECT_EQ(capture.emissions[0].string_params[0], "binding records");
  ASSERT_EQ(capture.emissions[0].u64_params.size(), 2u);
  EXPECT_EQ(capture.emissions[0].u64_params[0], 65536u);
  EXPECT_EQ(capture.emissions[0].u64_params[1], 65535u);
  EXPECT_EQ(compile_report_.entry_rows.count, 0u);
  EXPECT_EQ(compile_report_.pipeline_plans.count, 0u);
}

TEST_F(XdnaArtifactTest, RetainsArrayTargetBundleForHalExecution) {
  ModulePtr module;
  IREE_ASSERT_OK(ParseModule(IREE_SV(kResidentNeighborSource), &module));

  bool emitted = false;
  IREE_ASSERT_OK(
      Compile(module.get(), {}, nullptr, iree_allocator_system(), &emitted));
  ASSERT_TRUE(emitted);
  ASSERT_NE(artifact_.target_bundle, nullptr);
  ASSERT_NE(artifact_.target_bundle->export_plan, nullptr);
  EXPECT_EQ(artifact_.target_bundle->export_plan->abi_kind,
            LOOM_TARGET_ABI_ARRAY_PROGRAM);
  EXPECT_EQ(artifact_.target_artifact_format, LOOM_TARGET_ARTIFACT_FORMAT_ELF);
  EXPECT_NE(artifact_.contents, nullptr);
}

}  // namespace
}  // namespace loom
