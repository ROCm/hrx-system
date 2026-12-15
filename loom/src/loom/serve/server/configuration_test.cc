// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/configuration.h"

#include <algorithm>
#include <filesystem>
#include <string>
#include <utility>

#include "iree/io/file_contents.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"
#include "loom/model/card.h"
#include "loom/runtime/storage/spill_file.h"

namespace {

std::string Document(const std::string& kind, const std::string& fields = "",
                     const std::string& envelope = "") {
  return R"({"name":"sc\u006fut","definition":{"kind":")" + kind +
         R"(","prepare":"boot.loombc","control":"run.loom","sources":["config.loom","kernel.loombc"])" +
         fields + "}" + envelope + "}";
}

std::string Text(const std::string& fields = "",
                 const std::string& envelope = "") {
  return Document(
      "text",
      R"(,"weights":"model.gguf","tokenizer":"tokenizer.json")" + fields,
      envelope);
}

std::string Image(const std::string& fields = "") {
  return Document("image", R"(,"checkpoint":"assets")" + fields);
}

class ConfigurationTest : public ::testing::Test {
 protected:
  void TearDown() override {
    loom_serve_model_configuration_deinitialize(&model_);
  }

  iree_status_t Parse(const std::string& json,
                      iree_string_view_t directory = IREE_SV("models/local"),
                      loom_runtime_package_t* package = nullptr) {
    loom_serve_model_configuration_deinitialize(&model_);
    return loom_serve_model_configuration_initialize(
        iree_make_string_view(json.data(), json.size()), directory, package,
        iree_allocator_system(), &model_);
  }

  static std::string String(iree_string_view_t value) {
    return std::string(value.data, value.size);
  }

  iree_status_t Load(const std::string& json,
                     iree_string_view_t preset = iree_string_view_empty()) {
    iree::testing::TempFilePath path("model-card", ".json");
    IREE_RETURN_IF_ERROR(iree_io_file_contents_write(
        path.path_view(), iree_make_const_byte_span(json.data(), json.size()),
        iree_allocator_system()));
    loom_serve_model_configuration_deinitialize(&model_);
    iree_status_t status = loom_serve_model_configuration_load(
        path.path_view(), preset, iree_allocator_system(), &model_);
    EXPECT_TRUE(path.Remove());
    return status;
  }

  // Owned declaration independent of parser input lifetime.
  loom_serve_model_configuration_t model_ = {};
};

std::string Card(const std::string& kind, int version,
                 const std::string& identity = "publisher/model") {
  return R"({"schema_version":1,"model":{"id":")" + identity +
         R"(","name":"A readable model name"},
    "programs":{"mixed":{"inputs":["absent.loom","absent.loombc"],"libraries":[]}},
    "services":{"serve":{"kind":")" +
         kind + R"(","version":)" + std::to_string(version) +
         R"(,"options":["batch_units"]}},
    "variants":{"original":{"services":{"serve":{"programs":["mixed"]}}}},
    "presets":{"interactive":{"service":"serve","variant":"original",
      "programs":"mixed","options":{"batch_units":64},
      "execution":{"pending_requests":7}}}})";
}

struct ServiceVersions {
  // Service selector published in a model card.
  const char* kind;
  // Oldest published ABI the native service accepts.
  int first;
  // Most recent published ABI.
  int current;
};

class CardConfigurationTest
    : public ConfigurationTest,
      public ::testing::WithParamInterface<ServiceVersions> {};

TEST_P(CardConfigurationTest, DirectCardOwnsPresetWithoutReadingPrograms) {
  auto json = Card(GetParam().kind, GetParam().current);
  IREE_ASSERT_OK(Load(json));
  json.assign(json.size(), 'x');
  EXPECT_EQ(String(model_.name), "publisher/model");
  EXPECT_EQ(model_.device_index, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(model_.pending_requests, 7u);
  EXPECT_EQ(String(model_.options), R"({"batch_units":64})");
  ASSERT_NE(model_.resolved_sources, nullptr);
  ASSERT_NE(model_.sources.card, nullptr);
  const auto* selection = loom_model_card_selection(model_.sources.card);
  EXPECT_EQ(String(selection->kind), GetParam().kind);
  EXPECT_EQ(String(selection->selector.preset), "interactive");
  EXPECT_EQ(selection->inputs.count, 2u);
  EXPECT_EQ(String(selection->inputs.values[0].file.path), "absent.loom");
  EXPECT_EQ(model_.sources.reference.path.size, 0u);
  EXPECT_NE(String(model_.document).find(R"("preset":"interactive")"),
            std::string::npos);
  EXPECT_NE(String(model_.document).find(R"("base_directory":)"),
            std::string::npos);
  EXPECT_FALSE(model_.start_drained);
}

TEST_P(CardConfigurationTest, DirectCardAcceptsEverySupportedAbi) {
  const auto& service = GetParam();
  for (int version = service.first; version <= service.current; ++version) {
    SCOPED_TRACE(version);
    IREE_ASSERT_OK(Load(Card(service.kind, version)));
    ASSERT_NE(model_.sources.card, nullptr);
    EXPECT_EQ(loom_model_card_selection(model_.sources.card)->version, version);
  }
}

TEST_P(CardConfigurationTest, DirectCardRejectsUnsupportedAbiBeforeProgramIo) {
  const auto& service = GetParam();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        Load(Card(service.kind, service.current + 1)));
  if (service.first > 1) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                          Load(Card(service.kind, service.first - 1)));
  }
  EXPECT_EQ(model_.sources.card, nullptr);
  EXPECT_EQ(model_.name.data, nullptr);
}

INSTANTIATE_TEST_SUITE_P(NativeServices, CardConfigurationTest,
                         ::testing::Values(ServiceVersions{"text", 1, 2},
                                           ServiceVersions{"sequence", 1, 2},
                                           ServiceVersions{"image", 1, 1},
                                           ServiceVersions{"embedding", 1, 1},
                                           ServiceVersions{"decision", 1, 1},
                                           ServiceVersions{"speech", 1, 2},
                                           ServiceVersions{"recognition", 1, 1},
                                           ServiceVersions{"activity", 1, 1}));

TEST_F(ConfigurationTest,
       DirectCardSelectsNamedPresetAndPreservesDecodedIdentity) {
  IREE_ASSERT_OK(
      Load(Card("text", 2, R"(publisher/a\\b)"), IREE_SV("interactive")));
  EXPECT_EQ(String(model_.name), R"(publisher/a\b)");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND,
                        Load(Card("text", 2), IREE_SV("absent")));
  EXPECT_EQ(model_.name.data, nullptr);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Load(Card("text", 2, "invalid alias")));
  EXPECT_EQ(model_.sources.card, nullptr);
}

TEST_F(ConfigurationTest, DeploymentOwnsItsPresetSelection) {
  IREE_ASSERT_OK(Load(Text()));
  EXPECT_EQ(String(model_.name), "scout");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Load(Text(), IREE_SV("interactive")));
  EXPECT_EQ(model_.name.data, nullptr);
}

TEST_F(ConfigurationTest, LoadsUtf8FilesWithAByteOrderMark) {
  IREE_ASSERT_OK(Load("\xEF\xBB\xBF\r\n" + Card("text", 2)));
  EXPECT_EQ(String(model_.name), "publisher/model");

  const std::string with_comment = "\xEF\xBB\xBF// local settings\r\n";
  IREE_ASSERT_OK(Load(with_comment + Text()));
  EXPECT_EQ(String(model_.name), "scout");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Load(with_comment + Card("text", 2)));
}

TEST_F(ConfigurationTest, DirectCardRetainsLazyImageContractAndDefaults) {
  auto json = Card("text", 2);
  json.insert(json.find("\"version\":"),
              R"("components":{"image":{"version":1,"options":["patches"]}},)");
  json.insert(
      json.find("\"execution\""),
      R"("components":{"image":{"options":{"patches":4},"execution":{"specialization_cache":{"capacity":3}}}},)");
  IREE_ASSERT_OK(Load(json));
  ASSERT_NE(model_.text.image.contract, nullptr);
  EXPECT_EQ(String(model_.text.image.contract->export_prefix), "text_image");
  EXPECT_EQ(String(model_.text.image.options), R"({"patches":4})");
  EXPECT_EQ(model_.text.image.specialization_cache.capacity, 3u);
  EXPECT_EQ(model_.text.image.prepare.size, 0u);
  EXPECT_EQ(model_.text.image.assets.size, 0u);
}

TEST_F(ConfigurationTest, UnsupportedComponentsFailBeforeProgramIo) {
  for (const char* declaration :
       {R"({"audio":{"version":1}})", R"({"image":{"version":2}})"}) {
    auto json = Card("text", 2);
    json.insert(json.find("\"version\":"),
                std::string("\"components\":") + declaration + ",");
    IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Load(json));
    EXPECT_EQ(model_.sources.card, nullptr);
  }
  auto json = Card("speech", 1);
  json.insert(json.find("\"version\":"), R"("components":{"image":{}},)");
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED, Load(json));
}

TEST_F(ConfigurationTest, OwnsAuthoredPathsAndBaseSeparately) {
  auto json =
      Document("embedding", R"(,"assets":".","options":{"batch_units":64})");
  IREE_ASSERT_OK(Parse(json));
  json.assign(json.size(), 'x');
  EXPECT_EQ(String(model_.name), "scout");
  EXPECT_FALSE(model_.start_drained);
  EXPECT_EQ(model_.pending_requests, 32u);
  EXPECT_EQ(String(model_.sources.base_directory), "models/local");
  EXPECT_EQ(String(model_.sources.prepare), "boot.loombc");
  EXPECT_EQ(String(model_.sources.control), "run.loom");
  ASSERT_EQ(model_.sources.count, 2u);
  EXPECT_EQ(String(model_.sources.values[1]), "kernel.loombc");
  EXPECT_EQ(String(model_.assets), ".");
  EXPECT_EQ(String(model_.options), R"({"batch_units":64})");
  loom_serve_model_configuration_deinitialize(&model_);
  EXPECT_EQ(model_.name.data, nullptr);
  EXPECT_EQ(model_.sources.values, nullptr);
}

TEST_F(ConfigurationTest, SpeechOwnsAssetsAndSourceOptions) {
  IREE_ASSERT_OK(Parse(Document(
      "speech",
      R"(,"assets":"voices","pending_requests":4,"options":{"voice":"alba"})")));
  EXPECT_EQ(model_.kind, LOOM_SERVICE_KIND_SPEECH);
  EXPECT_EQ(String(model_.assets), "voices");
  EXPECT_EQ(model_.pending_requests, 4u);
  EXPECT_EQ(model_.variant_capacity, 0u);
  EXPECT_EQ(String(model_.options), R"({"voice":"alba"})");
  for (const char* field :
       {R"(,"assets":"")", R"(,"assets":null)",
        R"(,"assets":".","weights":"model.gguf")",
        R"(,"assets":".","width":384)", R"(,"assets":".","rows":1)",
        R"(,"assets":".","variant_capacity":16)"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Parse(Document("speech", field)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Document("speech")));
}

TEST_F(ConfigurationTest, SequenceRequiresWeightsButNoTokenizerOrSampler) {
  IREE_ASSERT_OK(Parse(Document(
      "sequence",
      R"(,"weights":"model.irpa","rows":4,"context_capacity":96,"prefill_capacity":32,"checkpoint_capacity":4,"session_cache_capacity":1)")));
  EXPECT_EQ(model_.kind, LOOM_SERVICE_KIND_SEQUENCE);
  EXPECT_EQ(String(model_.text.weights), "model.irpa");
  EXPECT_EQ(model_.text.tokenizer.size, 0u);
  EXPECT_EQ(model_.text.max_tokens, 0u);
  EXPECT_EQ(model_.text.rows, 4u);
  EXPECT_EQ(model_.text.max_sessions, 0u);
  EXPECT_EQ(model_.text.session_cache_capacity, 1u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Document("sequence")));
  for (const char* field :
       {R"(,"tokenizer":"tokenizer.json")", R"(,"max_tokens":1)",
        R"(,"draft_depth":0)", R"(,"continuation_epochs":1)",
        R"(,"prefix_cache_capacity":1)",
        R"(,"image":{"prepare":"vision.loom","control":"vision.loom"})"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document("sequence",
                       std::string(R"(,"weights":"model.irpa")") + field)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
}

TEST_F(ConfigurationTest, CardReferenceOwnsItsPartitionSelection) {
  std::string json = R"({"name":"part","model":{"path":"model.json",
    "variant":"small","partition":"node-1"},"definition":{"kind":"text"}})";
  IREE_ASSERT_OK(Parse(json));
  json.assign(json.size(), 'x');
  EXPECT_EQ(String(model_.sources.reference.selector.partition), "node-1");
}

TEST_F(ConfigurationTest, ImageCardRejectsDeploymentAssetAndAdapterPaths) {
  const std::string prefix =
      R"({"name":"pixels","model":{"path":"model.json"},
        "definition":{"kind":"image")";
  IREE_ASSERT_OK(Parse(prefix + "}}"));
  EXPECT_EQ(model_.image.checkpoint.size, 0u);
  EXPECT_EQ(model_.image.adapter.size, 0u);
  for (const char* field :
       {R"(,"checkpoint":"weights")", R"(,"adapter":"adapter.safetensors")"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Parse(prefix + field + "}}"));
  }
}

TEST_F(ConfigurationTest, ContinuingRecognitionOwnsAssetsAndSourceOptions) {
  for (const char* kind : {"recognition", "activity"}) {
    SCOPED_TRACE(kind);
    IREE_ASSERT_OK(Parse(Document(
        kind,
        R"(,"assets":"checkpoint","pending_requests":4,"options":{"context_frames":4096})")));
    EXPECT_EQ(model_.kind, std::string(kind) == "recognition"
                               ? LOOM_SERVICE_KIND_RECOGNITION
                               : LOOM_SERVICE_KIND_ACTIVITY);
    EXPECT_EQ(String(model_.assets), "checkpoint");
    EXPECT_EQ(model_.pending_requests, 4u);
    EXPECT_EQ(model_.variant_capacity, 0u);
    EXPECT_EQ(String(model_.options), R"({"context_frames":4096})");
    for (const char* field : {R"(,"assets":"")", R"(,"assets":null)",
                              R"(,"assets":".","weights":"model.gguf")",
                              R"(,"assets":".","rows":1)",
                              R"(,"assets":".","variant_capacity":16)"}) {
      SCOPED_TRACE(field);
      IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                            Parse(Document(kind, field)));
      EXPECT_EQ(model_.name.data, nullptr);
    }
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(Document(kind)));
  }
}

TEST_F(ConfigurationTest, AdmissionIsAnIndependentRegistrationSetting) {
  for (const char* field :
       {R"(,"admission":"open")", R"(,"admission":"drained")"}) {
    IREE_ASSERT_OK(
        Parse(Document("decision", R"(,"assets":"weights")", field)));
    EXPECT_EQ(model_.start_drained,
              std::string(field).find("drained") != std::string::npos);
  }
  for (const char* field : {R"(,"admission":"paused")", R"(,"admission":true)",
                            R"(,"admission":"open","admission":"drained")"}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document("embedding", R"(,"assets":".")", field)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
}

class SpillConfigurationTest : public ConfigurationTest {
 protected:
  void SetUp() override {
    directory_ = std::filesystem::path(::testing::TempDir()) /
                 "spill_configuration_test";
    std::filesystem::remove_all(directory_);
    std::filesystem::create_directories(directory_);
  }

  void TearDown() override {
    ConfigurationTest::TearDown();
    std::filesystem::remove_all(directory_);
  }

  std::string Fields(const std::string& extra = "") const {
    return R"(,"spill_directory":")" + directory_.generic_string() + R"(")" +
           extra;
  }

  iree_status_t Resolve(uint64_t host_memory_bytes,
                        loom_runtime_snapshot_store_options_t* options) {
    return loom_serve_text_configuration_resolve_spill(
        &model_.text, model_.name, 3, host_memory_bytes, 99, options);
  }

  std::filesystem::path directory_;
};

TEST_F(SpillConfigurationTest,
       RamPercentDefaultsToTwentyFiveWithOnlyADirectory) {
  IREE_ASSERT_OK(Parse(Text(Fields())));
  EXPECT_EQ(model_.text.spill_ram_percent, 25u);
  EXPECT_FALSE(model_.text.spill_ram_bytes_set);
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Resolve(4000000, &options));
  EXPECT_EQ(options.ram_budget_bytes, 1000000u);
  EXPECT_EQ(options.host_memory_bytes, 4000000u);
  EXPECT_EQ(options.shard, 3u);
  EXPECT_EQ(options.identity, 99u);
  EXPECT_EQ(String(options.prefix), "scout");
  EXPECT_EQ(String(options.directory), directory_.generic_string());
  EXPECT_EQ(model_.text.spill_disk_percent, 50u);
  uint64_t filesystem = 0;
  IREE_ASSERT_OK(loom_runtime_spill_filesystem_query(
      iree_make_cstring_view(directory_.generic_string().c_str()),
      &filesystem));
  EXPECT_EQ(options.disk_budget_bytes, filesystem / 2);
}

TEST_F(SpillConfigurationTest, DiskBudgetAndFilePrefixAreAuthored) {
  IREE_ASSERT_OK(Parse(Text(Fields(
      R"(,"spill_disk_bytes":4096,"spill_disk_percent":10,"spill_file_prefix":"tp-a")"))));
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Resolve(1000, &options));
  EXPECT_EQ(options.disk_budget_bytes, 4096u);
  EXPECT_EQ(String(options.prefix), "tp-a");
  IREE_ASSERT_OK(Parse(Text(Fields(R"(,"spill_disk_percent":100)"))));
  IREE_ASSERT_OK(Resolve(1000, &options));
  EXPECT_GT(options.disk_budget_bytes, 4096u);
}

TEST_F(SpillConfigurationTest, InvalidDiskBudgetsAndPrefixesAreRejected) {
  for (const char* field :
       {R"(,"spill_disk_percent":101)", R"(,"spill_disk_percent":-1)",
        R"(,"spill_disk_bytes":-5)", R"(,"spill_file_prefix":"")",
        R"(,"spill_file_prefix":"..")", R"(,"spill_file_prefix":"a/b")",
        R"(,"spill_file_prefix":"a b")", R"(,"spill_file_prefix":7)"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Parse(Text(Fields(field))));
  }
  IREE_ASSERT_OK(Parse(Text(Fields(R"(,"spill_disk_bytes":0)"))));
  loom_runtime_snapshot_store_options_t options;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Resolve(1000, &options));
}

TEST_F(SpillConfigurationTest, AuthoredPercentScalesInjectedHostMemory) {
  IREE_ASSERT_OK(Parse(Text(Fields(R"(,"spill_ram_percent":50)"))));
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Resolve(1000, &options));
  EXPECT_EQ(options.ram_budget_bytes, 500u);
}

TEST_F(SpillConfigurationTest, ZeroAndHundredPercentAreAccepted) {
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Parse(Text(Fields(R"(,"spill_ram_percent":0)"))));
  IREE_ASSERT_OK(Resolve(1000, &options));
  EXPECT_EQ(options.ram_budget_bytes, 0u);
  IREE_ASSERT_OK(Parse(Text(Fields(R"(,"spill_ram_percent":100)"))));
  IREE_ASSERT_OK(Resolve(1000, &options));
  EXPECT_EQ(options.ram_budget_bytes, 1000u);
}

TEST_F(SpillConfigurationTest, ByteBudgetOverridesPercent) {
  IREE_ASSERT_OK(
      Parse(Text(Fields(R"(,"spill_ram_percent":50,"spill_ram_bytes":777)"))));
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Resolve(1000, &options));
  EXPECT_EQ(options.ram_budget_bytes, 777u);
  EXPECT_EQ(options.host_memory_bytes, 0u);
}

TEST_F(SpillConfigurationTest, ByteBudgetNeedsNoHostMemory) {
  IREE_ASSERT_OK(Parse(Text(Fields(R"(,"spill_ram_bytes":0)"))));
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Resolve(0, &options));
  EXPECT_EQ(options.ram_budget_bytes, 0u);
}

TEST_F(SpillConfigurationTest, PercentAboveOneHundredIsRejected) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Text(Fields(R"(,"spill_ram_percent":101)"))));
}

TEST_F(SpillConfigurationTest, RamBudgetWithoutDirectoryNamesBothKeys) {
  for (const char* field :
       {R"(,"spill_ram_percent":10)", R"(,"spill_ram_bytes":1024)",
        R"(,"spill_disk_percent":10)", R"(,"spill_disk_bytes":1024)",
        R"(,"spill_file_prefix":"p")"}) {
    const iree::Status status = iree::Status(Parse(Text(field)));
    EXPECT_EQ(status.code(), iree::StatusCode::kInvalidArgument);
    const std::string message = status.ToString();
    EXPECT_NE(message.find("spill_ram_percent"), std::string::npos);
    EXPECT_NE(message.find("spill_ram_bytes"), std::string::npos);
    EXPECT_NE(message.find("spill_directory"), std::string::npos);
  }
}

TEST_F(SpillConfigurationTest, RetiredEvictionKeysAreUnknownFields) {
  for (const char* field :
       {R"(,"spill_min_residency_ms":500)", R"(,"spill_recency_weight":8)",
        R"(,"spill_estimate_alpha_percent":50)",
        R"(,"spill_ram_bytes_per_second":2000)",
        R"(,"spill_disk_bytes_per_second":300)",
        R"(,"spill_prefill_tokens_per_second":40)"}) {
    const iree::Status status = iree::Status(Parse(Text(Fields(field))));
    EXPECT_EQ(status.code(), iree::StatusCode::kInvalidArgument);
    EXPECT_NE(status.ToString().find("unknown model field"), std::string::npos)
        << status.ToString();
  }
}

TEST_F(SpillConfigurationTest, WithoutDirectoryNothingIsResolvedOrChecked) {
  IREE_ASSERT_OK(Parse(Text()));
  loom_runtime_snapshot_store_options_t options;
  IREE_ASSERT_OK(Resolve(0, &options));
  EXPECT_EQ(options.directory.size, 0u);
  EXPECT_EQ(options.ram_budget_bytes, 0u);
}

TEST_F(SpillConfigurationTest, MissingDirectoryIsRejectedAtRegistration) {
  std::filesystem::remove_all(directory_);
  IREE_ASSERT_OK(Parse(Text(Fields())));
  loom_runtime_snapshot_store_options_t options;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_NOT_FOUND, Resolve(1000, &options));
}

TEST_F(SpillConfigurationTest, UnknownHostMemoryRequiresAByteBudget) {
  IREE_ASSERT_OK(Parse(Text(Fields())));
  loom_runtime_snapshot_store_options_t options;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION, Resolve(0, &options));
}

TEST_F(SpillConfigurationTest, SettingsApplyOnlyToRetainedKinds) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(Image(Fields())));
}

TEST_F(ConfigurationTest, OptionalImageOwnsItsRootsAndOptions) {
  IREE_ASSERT_OK(Parse(Text()));
  EXPECT_EQ(model_.text.image.prepare.data, nullptr);
  std::string json = Text(
      R"(,"image":{"prepare":"vision/prepare.loombc","control":"vision/control.loom","assets":"vision","options":{"patch_size":14}})");
  IREE_ASSERT_OK(Parse(json));
  json.assign(json.size(), 'x');
  EXPECT_EQ(String(model_.text.image.prepare), "vision/prepare.loombc");
  EXPECT_EQ(String(model_.text.image.control), "vision/control.loom");
  EXPECT_EQ(String(model_.text.image.assets), "vision");
  EXPECT_EQ(String(model_.text.image.options), R"({"patch_size":14})");
  EXPECT_EQ(String(model_.options), "{}");
  EXPECT_EQ(String(model_.sources.base_directory), "models/local");
  ASSERT_EQ(model_.sources.count, 2u);
  IREE_ASSERT_OK(
      Parse(Text(R"(,"image":{"prepare":"p","control":"c","assets":"."})")));
  EXPECT_EQ(String(model_.text.image.options), "{}");
}

TEST_F(ConfigurationTest,
       OptionalImageRejectsIncompleteOrIndependentDeployment) {
  for (const char* image : {
           R"(null)",
           R"([])",
           R"({})",
           R"({"control":"c","assets":"."})",
           R"({"prepare":"p","assets":"."})",
           R"({"prepare":"p","control":"c"})",
           R"({"prepare":"","control":"c","assets":"."})",
           R"({"prepare":"p","control":0,"assets":"."})",
           R"({"prepare":"p","control":"c","assets":"\u0000"})",
           R"({"prepare":"p","control":"c","assets":".","options":[]})",
           R"({"prepare":"p","control":"c","assets":".","prepare":"q"})",
           R"({"prepare":"p","control":"c","assets":".","sources":["k"]})",
           R"({"prepare":"p","control":"c","assets":".","device":0})",
           R"({"prepare":"p","control":"c","assets":".","base_directory":"/"})",
       }) {
    SCOPED_TRACE(image);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Parse(Text(std::string(",\"image\":") + image)));
    EXPECT_EQ(model_.text.image.prepare.data, nullptr);
    EXPECT_EQ(model_.sources.values, nullptr);
  }
  for (const char* kind :
       {"image", "embedding", "decision", "speech", "recognition"}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document(
            kind, R"(,"image":{"prepare":"p","control":"c","assets":"."})")));
  }
}

TEST_F(ConfigurationTest, OptionalImageUsesTheEnclosingPackageAndPathBase) {
  const loom_runtime_package_file_t file = {
      IREE_SV("model/vision/prepare.loombc"),
      iree_make_const_byte_span("image", 5)};
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model/model.json"), 1,
                                             &file, iree_allocator_system(),
                                             &package));
  IREE_ASSERT_OK(Parse(
      Document(
          "text",
          R"(,"weights":"//files/text.gguf","tokenizer":"tokenizer.json","image":{"prepare":"vision/prepare.loombc","control":"vision/control.loom","assets":"vision"})"),
      {}, package));
  loom_runtime_package_release(package);
  loomc_source_t* source = nullptr;
  IREE_ASSERT_OK(loom_runtime_sources_open(&model_.sources,
                                           model_.text.image.prepare,
                                           iree_allocator_system(), &source));
  loom_serve_model_configuration_deinitialize(&model_);
  const auto bytes = loomc_source_contents(source);
  EXPECT_EQ(
      std::string(reinterpret_cast<const char*>(bytes.data), bytes.data_length),
      "image");
  loomc_source_release(source);

  const std::string prefix =
      R"({"name":"text","definition":{"kind":"text","prepare":"//files/p","control":"//files/c","sources":["//files/k"],"weights":"//files/w","tokenizer":"//files/t","image":)";
  const std::string component =
      R"({"prepare":"//files/vision/p","control":"//files/vision/c","assets":"//files/vision"})";
  IREE_ASSERT_OK(Parse(prefix + component + "}}", {}));
  for (const char* path :
       {"//files/vision/p", "//files/vision/c", "//files/vision"}) {
    auto relative = component;
    const auto quoted = std::string("\"") + path + "\"";
    relative.replace(relative.find(quoted), quoted.size(), "\"relative\"");
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Parse(prefix + relative + "}}", {}));
  }
}

TEST_F(ConfigurationTest, UploadedSourcesSurviveTheirRegistrationRequest) {
  const loom_runtime_package_file_t file = {
      IREE_SV("model/boot.loombc"), iree_make_const_byte_span("bytes", 5)};
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(IREE_SV("model/model.json"), 1,
                                             &file, iree_allocator_system(),
                                             &package));
  IREE_ASSERT_OK(Parse(
      Document("embedding", R"(,"assets":".")", R"(,"admission":"drained")"),
      {}, package));
  loom_runtime_package_release(package);
  EXPECT_TRUE(model_.start_drained);
  EXPECT_EQ(model_.sources.base_directory.size, 0u);
  loomc_source_t* source = nullptr;
  IREE_ASSERT_OK(loom_runtime_sources_open(&model_.sources,
                                           model_.sources.prepare,
                                           iree_allocator_system(), &source));
  loom_serve_model_configuration_deinitialize(&model_);
  const auto bytes = loomc_source_contents(source);
  EXPECT_EQ(
      std::string(reinterpret_cast<const char*>(bytes.data), bytes.data_length),
      "bytes");
  loomc_source_release(source);
}

TEST_F(ConfigurationTest, PackagesDoNotSupplyAFileBaseForCheckpoints) {
  loom_runtime_package_t* package = nullptr;
  IREE_ASSERT_OK(loom_runtime_package_create(
      IREE_SV("model.json"), 0, nullptr, iree_allocator_system(), &package));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Text(), {}, package));
  EXPECT_EQ(model_.sources.package, nullptr);
  IREE_ASSERT_OK(Parse(
      Document(
          "text",
          R"(,"weights":"//files/model.gguf","tokenizer":"tokenizer.json")"),
      {}, package));
  IREE_ASSERT_OK(Parse(Image(), {}, package));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(Image(R"(,"adapter":"adapter.gguf")"), {}, package));
  IREE_ASSERT_OK(Parse(Text(), IREE_SV("//files/model"), package));
  loom_runtime_package_release(package);
}

TEST_F(ConfigurationTest, OmittedDeviceRequiresExactlyOneGroupMember) {
  IREE_ASSERT_OK(Parse(Document("embedding", R"(,"assets":".")")));
  EXPECT_EQ(model_.device_index, IREE_HOST_SIZE_MAX);
  iree_host_size_t index = 17;
  const iree_string_view_t names[] = {IREE_SV("gpu"), IREE_SV("npu")};
  for (iree_host_size_t count : {0u, 2u}) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_model_configuration_resolve_device(
                              &model_, {count, names}, &index));
    EXPECT_EQ(index, 17u);
  }
  IREE_ASSERT_OK(loom_serve_model_configuration_resolve_device(
      &model_, {1, names}, &index));
  EXPECT_EQ(index, 0u);
  EXPECT_EQ(model_.device_index, IREE_HOST_SIZE_MAX);
}

TEST_F(ConfigurationTest, ExplicitDeviceResolvesAtGroupAdmission) {
  const iree_string_view_t names[] = {IREE_SV("gpu"), IREE_SV("npu")};
  for (iree_host_size_t index : {0u, 1u}) {
    IREE_ASSERT_OK(
        Parse(Document("embedding", R"(,"assets":".")",
                       ",\"device\":\"" + String(names[index]) + "\"")));
    EXPECT_EQ(String(model_.device), String(names[index]));
    iree_host_size_t resolved = IREE_HOST_SIZE_MAX;
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_model_configuration_resolve_device(
                              &model_, {index, names}, &resolved));
    EXPECT_EQ(resolved, IREE_HOST_SIZE_MAX);
    IREE_ASSERT_OK(loom_serve_model_configuration_resolve_device(
        &model_, {index + 1, names}, &resolved));
    EXPECT_EQ(resolved, index);
  }
}

TEST_F(ConfigurationTest, InvalidDeviceNamesRejectBeforeIo) {
  for (const char* field :
       {R"(,"device":-1)", R"(,"device":1.5)", R"(,"device":0)",
        R"(,"device":"")", R"(,"device":null)", R"(,"device":false)",
        R"(,"device":18446744073709551615)",
        R"(,"device":"gpu","device":"npu")"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document("embedding", R"(,"assets":".")", field)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Document("embedding", R"(,"assets":".")",
                                       R"(,"device":18446744073709551616)")));
  EXPECT_EQ(model_.name.data, nullptr);
}

TEST_F(ConfigurationTest, PoolSelectionIsIndependentOfExecutionPlacement) {
  const loom_runtime_pool_binding_t pools[] = {
      {IREE_SV("shared"), 3},
      {IREE_SV("foreground"), 1},
      {IREE_SV("background"), 1},
  };
  IREE_ASSERT_OK(Parse(Document("embedding", R"(,"assets":".")")));
  EXPECT_EQ(model_.pool_index, IREE_HOST_SIZE_MAX);
  iree_host_size_t resolved = 17;
  for (iree_host_size_t count : {0u, 3u}) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          loom_serve_model_configuration_resolve_pool(
                              &model_, count, pools, 0, &resolved));
    EXPECT_EQ(resolved, 17u);
  }
  IREE_ASSERT_OK(loom_serve_model_configuration_resolve_pool(&model_, 1, pools,
                                                             1, &resolved));
  EXPECT_EQ(resolved, 0u);
  EXPECT_EQ(model_.pool_index, IREE_HOST_SIZE_MAX);

  for (iree_host_size_t index = 0; index < IREE_ARRAYSIZE(pools); ++index) {
    IREE_ASSERT_OK(
        Parse(Document("embedding", R"(,"assets":".")",
                       ",\"pool\":\"" + String(pools[index].name) + "\"")));
    IREE_ASSERT_OK(loom_serve_model_configuration_resolve_pool(
        &model_, IREE_ARRAYSIZE(pools), pools, 0, &resolved));
    EXPECT_EQ(resolved, index);
    EXPECT_EQ(String(model_.pool), String(pools[index].name));
    if (index) {
      resolved = 17;
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          loom_serve_model_configuration_resolve_pool(
              &model_, IREE_ARRAYSIZE(pools), pools, 1, &resolved));
      EXPECT_EQ(resolved, 17u);
    }
  }
  IREE_ASSERT_OK(
      Parse(Document("embedding", R"(,"assets":".")", R"(,"pool":"absent")")));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_model_configuration_resolve_pool(
          &model_, IREE_ARRAYSIZE(pools), pools, 0, &resolved));
  EXPECT_EQ(resolved, 17u);
}

TEST_F(ConfigurationTest, TextStateLivesInItsOwnFixedRegion) {
  const loom_runtime_pool_binding_t pools[] = {
      {IREE_SV("store"), 1},
      {IREE_SV("state"), 1, true},
      {IREE_SV("other"), 2, true},
  };
  iree_host_size_t pool = 17;
  iree_host_size_t state = 17;
  IREE_ASSERT_OK(Parse(Text("")));
  IREE_ASSERT_OK(
      loom_serve_model_configuration_resolve_pool(&model_, 3, pools, 0, &pool));
  EXPECT_EQ(pool, 0u);
  IREE_ASSERT_OK(loom_serve_model_configuration_resolve_state_pool(
      &model_, 3, pools, 0, &state));
  EXPECT_EQ(state, 1u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_model_configuration_resolve_state_pool(
                            &model_, 1, pools, 0, &state));

  IREE_ASSERT_OK(Parse(Text("", R"(,"pool":"store","state_pool":"other")")));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_model_configuration_resolve_state_pool(
                            &model_, 3, pools, 0, &state));
  IREE_ASSERT_OK(loom_serve_model_configuration_resolve_state_pool(
      &model_, 3, pools, 1, &state));
  EXPECT_EQ(state, 2u);

  IREE_ASSERT_OK(Parse(Text("", R"(,"state_pool":"store")")));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_model_configuration_resolve_state_pool(
                            &model_, 3, pools, 0, &state));
  IREE_ASSERT_OK(Parse(Text("", R"(,"pool":"state")")));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_model_configuration_resolve_pool(&model_, 3, pools, 0, &pool));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(Text("", R"(,"pool":"store","state_pool":"store")")));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Document("embedding", R"(,"assets":".")",
                                       R"(,"state_pool":"state")")));
  IREE_ASSERT_OK(Parse(Document("embedding", R"(,"assets":".")")));
  IREE_ASSERT_OK(loom_serve_model_configuration_resolve_state_pool(
      &model_, 3, pools, 0, &state));
  EXPECT_EQ(state, IREE_HOST_SIZE_MAX);
}

TEST_F(ConfigurationTest, InvalidPoolNamesRejectBeforeIo) {
  for (const char* field :
       {R"(,"pool":0)", R"(,"pool":"")", R"(,"pool":null)", R"(,"pool":false)",
        R"(,"pool":[])", R"(,"pool":{})", R"(,"pool":"a","pool":"b")"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document("embedding", R"(,"assets":".")", field)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
}

// A whole-model deployment reaches prepare with exactly the options it
// authored, which is what keeps every single-card deployment unchanged.
TEST_F(ConfigurationTest, WholeModelDeploymentsCarryNoShardIdentity) {
  for (const char* envelope :
       {"", R"(,"shards":1)", R"(,"shards":1,"shard":0)"}) {
    SCOPED_TRACE(envelope);
    IREE_ASSERT_OK(Parse(Text("", envelope)));
    EXPECT_EQ(model_.shard_index, 0u);
    EXPECT_EQ(String(model_.options), "{}");
    IREE_ASSERT_OK(
        Parse(Text(R"(,"options":{"draft_weights":"draft.gguf"})", envelope)));
    EXPECT_EQ(String(model_.options), R"({"draft_weights":"draft.gguf"})");
  }
  IREE_ASSERT_OK(Parse(Text("")));
  EXPECT_EQ(model_.shard_count, 0u);
}

// The identity is a deployment fact the source prepare program reads from its
// own options object, so it is published there rather than anywhere native.
TEST_F(ConfigurationTest, ShardIdentityReachesPrepareThroughSourceOptions) {
  IREE_ASSERT_OK(Parse(Text("", R"(,"shards":2,"shard":1)")));
  EXPECT_EQ(model_.shard_count, 2u);
  EXPECT_EQ(model_.shard_index, 1u);
  EXPECT_EQ(String(model_.options), R"({"loom.shards":2,"loom.shard":1})");
  // An uneven split is a model property; four cards parse like any other count.
  IREE_ASSERT_OK(Parse(Text(R"(,"options":{"draft_weights":"draft.gguf"})",
                            R"(,"shards":4,"shard":3)")));
  EXPECT_EQ(model_.shard_count, 4u);
  EXPECT_EQ(model_.shard_index, 3u);
  EXPECT_EQ(String(model_.options),
            R"({"loom.shards":4,"loom.shard":3,"draft_weights":"draft.gguf"})");
}

// Slicing the output head is only correct for sampling that survives the
// split, so the assertion is published when a deployment makes it and is
// absent - not zero - otherwise.
TEST_F(ConfigurationTest, DecomposableSamplingIsPublishedOnlyWhenAsserted) {
  IREE_ASSERT_OK(
      Parse(Text("", R"(,"shards":2,"shard":0,"sampling_decomposable":1)")));
  EXPECT_TRUE(model_.sampling_decomposable);
  EXPECT_EQ(String(model_.options), R"({"loom.shards":2,"loom.shard":0,)"
                                    R"("loom.sampling_decomposable":1})");
  // Declining it reads exactly like omitting it, on the wire and in the record.
  for (const char* envelope :
       {R"(,"shards":2,"shard":0)", R"(,"shards":2,"shard":0,)"
                                    R"("sampling_decomposable":0)"}) {
    SCOPED_TRACE(envelope);
    IREE_ASSERT_OK(Parse(Text("", envelope)));
    EXPECT_FALSE(model_.sampling_decomposable);
    EXPECT_EQ(String(model_.options), R"({"loom.shards":2,"loom.shard":0})");
  }
  // A whole-model deployment has no head to slice, and the service owns the
  // member, so neither a bare assertion nor an authored member is accepted.
  for (const char* envelope : {R"(,"sampling_decomposable":1)",
                               R"(,"shards":2,"sampling_decomposable":2)",
                               R"(,"shards":2,"sampling_decomposable":true)"}) {
    SCOPED_TRACE(envelope);
    EXPECT_FALSE(iree_status_is_ok(Parse(Text("", envelope))));
    EXPECT_EQ(model_.name.data, nullptr);
  }
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(Text(R"(,"options":{"loom.sampling_decomposable":1})",
                 R"(,"shards":2,"shard":0)")));
}

TEST_F(ConfigurationTest, InvalidShardIdentitiesRejectBeforeIo) {
  for (const char* envelope :
       {R"(,"shard":0)", R"(,"shards":0)", R"(,"shards":2,"shard":2)",
        R"(,"shards":65)", R"(,"shards":"2")", R"(,"shards":2,"shards":2)",
        R"(,"shards":2,"shard":-1)"}) {
    SCOPED_TRACE(envelope);
    EXPECT_FALSE(iree_status_is_ok(Parse(Text("", envelope))));
    EXPECT_EQ(model_.name.data, nullptr);
  }
  // Both spellings of one fact would reach prepare, so the authored one loses
  // before any program runs. The envelope is varied deliberately. The service
  // owns these keys because it owns the ring, not because a deployment asked
  // for one, and the dangerous spelling is the deployment that OMITS 'shards'
  // and authors 'loom.shards' in its options instead: the service then sees
  // a whole-model deployment and builds no ring, reserves no ordering words
  // and no partial regions, while the model program reads shards from its
  // options and enables its reduce points. Nothing fails. Registration reports
  // ready, and the first dispatch waits forever on a counter nothing advances.
  // A scan that ran only for a declared ring left exactly that door open.
  for (const char* key :
       {"loom.shards", "loom.shard", "loom.sampling_decomposable"}) {
    for (const char* envelope : {R"(,"shards":2,"shard":0)", ""}) {
      SCOPED_TRACE(key);
      SCOPED_TRACE(envelope);
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Parse(Text(R"(,"options":{")" + std::string(key) + R"(":2})",
                     envelope)));
      EXPECT_EQ(model_.name.data, nullptr);
    }
  }
  // A reserved key nested inside an authored member is a different fact and
  // stays the deployment's own, so the scan is a member scan and not a search.
  IREE_ASSERT_OK(Parse(Text(R"(,"options":{"notes":{"loom.shards":2}})")));
  EXPECT_EQ(String(model_.options), R"({"notes":{"loom.shards":2}})");
}

// A ring's exchange regions may name their own storage, so a deployment's bulk
// does not have to be peer-visible to publish a partial. The field is resolved
// like 'pool' and means nothing without a ring.
TEST_F(ConfigurationTest, RingPoolIsAnOptionalSecondShardSet) {
  IREE_ASSERT_OK(Parse(Text("", R"(,"shards":2,"shard":1,"pool":"gpu1.bulk")"
                                R"(,"ring_pool":"ring.1")")));
  EXPECT_EQ(String(model_.pool), "gpu1.bulk");
  EXPECT_EQ(String(model_.ring_pool), "ring.1");
  // Omission is the whole compatibility contract: the ring then holds its
  // exchange regions in the storage owner, exactly as before the field.
  IREE_ASSERT_OK(Parse(Text("", R"(,"shards":2,"shard":1,"pool":"shard.1")")));
  EXPECT_EQ(String(model_.pool), "shard.1");
  EXPECT_EQ(model_.ring_pool.size, 0u);
  EXPECT_EQ(model_.ring_pool.data, nullptr);
  // Nothing reserves from an exchange set a whole-model deployment declares,
  // so declaring one reads as a working configuration and is not one.
  for (const char* envelope :
       {R"(,"ring_pool":"ring.0")", R"(,"shards":1,"ring_pool":"ring.0")",
        R"(,"shards":2,"shard":0,"ring_pool":"")",
        R"(,"shards":2,"shard":0,"ring_pool":0)",
        R"(,"shards":2,"shard":0,"ring_pool":"a","ring_pool":"b")"}) {
    SCOPED_TRACE(envelope);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          Parse(Text("", envelope)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
}

TEST_F(ConfigurationTest, RingRejectsAdaptiveSchedulingQuantum) {
  IREE_ASSERT_OK(Parse(Text(R"(,"scheduling_quantum_ms":4000)")));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Text(R"(,"scheduling_quantum_ms":4000)",
                                   R"(,"shards":2,"shard":0)")));
  EXPECT_EQ(model_.name.data, nullptr);
  IREE_ASSERT_OK(
      Parse(Text(R"(,"scheduling_quantum_ms":0)", R"(,"shards":2,"shard":0)")));
}

TEST_F(ConfigurationTest, HttpRelativePathsRequireAnExplicitBase) {
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Document("embedding", R"(,"assets":".")"), {}));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Document("embedding", R"(,"assets":".")",
                                       R"(,"base_directory":"relative")"),
                              {}));
}

TEST_F(ConfigurationTest, RelativeBaseUsesTheContainingDocumentDirectory) {
  IREE_ASSERT_OK(Parse(Document("embedding", R"(,"assets":".")",
                                R"(,"base_directory":"program/model")")));
  EXPECT_EQ(String(model_.sources.base_directory),
            "models/local/program/model");
  EXPECT_EQ(String(model_.sources.prepare), "boot.loombc");
  EXPECT_EQ(String(model_.assets), ".");
}

TEST_F(ConfigurationTest,
       ExplicitBaseOverridesDocumentAndHttpHasNoImplicitBase) {
  const std::string json =
      Document("embedding", R"(,"assets":".")",
               R"(,"base_directory":"//files/models/vectors")");
  for (auto directory : {IREE_SV("ignored"), iree_string_view_empty()}) {
    IREE_ASSERT_OK(Parse(json, directory));
    EXPECT_EQ(String(model_.sources.base_directory), "//files/models/vectors");
    EXPECT_EQ(String(model_.sources.prepare), "boot.loombc");
    EXPECT_EQ(String(model_.assets), ".");
  }
}

TEST_F(ConfigurationTest, AbsoluteHttpReferencesNeedNoBase) {
  IREE_ASSERT_OK(Parse(
      R"({"name":"vectors","definition":{"kind":"embedding",
          "prepare":"//files/models/boot.loombc",
          "control":"//files/models/run.loom",
          "sources":["//files/models/embed.loombc"],
          "assets":"//files/weights"}})",
      {}));
  EXPECT_EQ(model_.sources.base_directory.size, 0u);
  EXPECT_EQ(String(model_.sources.values[0]), "//files/models/embed.loombc");
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(R"({"name":"vectors","definition":{"kind":"embedding",
               "prepare":"//files/models/boot.loombc",
               "control":"//files/models/run.loom",
               "sources":["relative.loombc"],"assets":"//files/weights"}})",
            {}));
}

TEST_F(ConfigurationTest, RequiredProgramsAndPublicNamesRejectBeforeIo) {
  for (
      const char* definition :
      {R"({"kind":"embedding","assets":".","control":"c","sources":["s"]})",
       R"({"kind":"embedding","assets":".","prepare":"p","sources":["s"]})",
       R"({"kind":"embedding","assets":".","prepare":"p","control":"c"})",
       R"({"kind":"embedding","assets":".","prepare":"","control":"c","sources":["s"]})"}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(std::string(R"({"name":"x","definition":)") + definition + "}"));
    EXPECT_EQ(model_.sources.values, nullptr);
  }
  for (const char* name :
       {"", "has space", R"(a\u0000b)", R"(a\nb)", R"(\u03bb)"}) {
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(std::string(R"({"name":")") + name +
              R"(","definition":{"kind":"embedding","assets":".",
                   "prepare":"p","control":"c","sources":["s"]}})"));
  }
}

TEST_F(ConfigurationTest, MissingDefinitionNamesTheRequiredObject) {
  for (
      const char* json : {
          R"({"name":"speaker"})",
          R"({"name":"speaker","model":{"path":"unread.json","preset":"streaming"}})",
      }) {
    iree::Status status(Parse(json));
    EXPECT_EQ(status.code(), iree::StatusCode::kInvalidArgument);
    EXPECT_NE(status.ToString().find("model requires 'definition' object"),
              std::string::npos)
        << status.ToString();
    EXPECT_EQ(model_.name.data, nullptr);
    EXPECT_EQ(model_.sources.values, nullptr);
  }
}

TEST_F(ConfigurationTest,
       TextDefaultsAndSpecializationsRemainModelIndependent) {
  IREE_ASSERT_OK(Parse(Text()));
  EXPECT_EQ(model_.kind, LOOM_SERVICE_KIND_TEXT);
  EXPECT_EQ(model_.text.rows, 4u);
  EXPECT_EQ(model_.text.max_sessions, 0u);
  EXPECT_EQ(model_.variant_capacity, 16u);
  EXPECT_EQ(model_.text.admission_overtakes, 4u);
  EXPECT_EQ(model_.text.context_capacity, 16384u);
  EXPECT_EQ(model_.text.prefill_capacity, 512u);
  EXPECT_EQ(model_.text.max_tokens, 512u);
  EXPECT_EQ(model_.text.draft_depth, 0u);
  EXPECT_EQ(model_.text.continuation_epochs, 1u);
  EXPECT_EQ(model_.scheduling_quantum, 0);
  EXPECT_EQ(model_.text.session_cache_capacity, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(model_.text.prefix_cache_capacity, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(model_.text.cache_target_bytes, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(String(model_.options), "{}");
  IREE_ASSERT_OK(Parse(Text(
      R"(,"rows":8,"context_capacity":262144,"prefill_capacity":128,"draft_depth":3,"continuation_epochs":2,"scheduling_quantum_ms":4000,"checkpoint_capacity":2,"session_cache_capacity":24,"prefix_cache_capacity":4,"pending_requests":17,"max_tokens":128,"admission_overtakes":0,"options":{"draft_weights":"draft.gguf"})")));
  EXPECT_EQ(model_.text.rows, 8u);
  EXPECT_EQ(model_.text.admission_overtakes, 0u);
  EXPECT_EQ(model_.text.context_capacity, 262144u);
  EXPECT_EQ(model_.text.prefill_capacity, 128u);
  EXPECT_EQ(model_.text.checkpoint_capacity, 2u);
  EXPECT_EQ(model_.text.session_cache_capacity, 24u);
  EXPECT_EQ(model_.text.prefix_cache_capacity, 4u);
  EXPECT_EQ(model_.pending_requests, 17u);
  EXPECT_EQ(model_.text.max_tokens, 128u);
  EXPECT_EQ(model_.scheduling_quantum, iree_make_duration_ms(4000));
  EXPECT_EQ(String(model_.options), R"({"draft_weights":"draft.gguf"})");
}

TEST_F(ConfigurationTest, SchedulingQuantumUsesFiniteIntegerMilliseconds) {
  IREE_ASSERT_OK(Parse(Text(R"(,"scheduling_quantum_ms":0)")));
  EXPECT_EQ(model_.scheduling_quantum, 0);
  IREE_ASSERT_OK(Parse(Text(R"(,"scheduling_quantum_ms":9223372036854)")));
  EXPECT_EQ(model_.scheduling_quantum, iree_make_duration_ms(9223372036854ll));
  for (const char* value : {"-1", "1.5", "9223372036855", "\"4000\"", "null",
                            "4000,\"scheduling_quantum_ms\":1"}) {
    SCOPED_TRACE(value);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Text(std::string(",\"scheduling_quantum_ms\":") + value)));
    EXPECT_EQ(model_.name.data, nullptr);
  }
}

TEST_F(ConfigurationTest, SchedulingQuantumIsGenerativeTextOnly) {
  const std::pair<const char*, const char*> definitions[] = {
      {"sequence", R"(,"weights":"model.irpa")"},
      {"image", R"(,"checkpoint":"assets")"},
      {"embedding", R"(,"assets":"weights")"},
      {"decision", R"(,"assets":"weights")"},
      {"speech", R"(,"assets":"weights")"},
      {"recognition", R"(,"assets":"weights")"},
      {"activity", R"(,"assets":"weights")"},
  };
  for (const auto& [kind, fields] : definitions) {
    SCOPED_TRACE(kind);
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document(kind,
                       std::string(fields) + R"(,"scheduling_quantum_ms":0)")));
    EXPECT_EQ(model_.name.data, nullptr);
  }
}

TEST_F(ConfigurationTest, ContextCapacityHasNoModelLocalPoolQuota) {
  IREE_ASSERT_OK(Parse(Text(R"(,"context_capacity":131072)")));
  EXPECT_EQ(model_.text.context_capacity, 131072u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(Text(R"(,"context_capacity":131072,"pool_capacity":32768)")));
}

TEST_F(ConfigurationTest, CacheOmissionAndExplicitZeroRemainDistinct) {
  IREE_ASSERT_OK(Parse(Text(R"(,"cache_target_bytes":0)")));
  EXPECT_EQ(model_.text.cache_target_bytes, 0u);
  EXPECT_EQ(model_.text.session_cache_capacity, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(model_.text.prefix_cache_capacity, IREE_HOST_SIZE_MAX);
  IREE_ASSERT_OK(
      Parse(Text(R"(,"cache_target_bytes":65536,"session_cache_capacity":0)")));
  EXPECT_EQ(model_.text.cache_target_bytes, 65536u);
  EXPECT_EQ(model_.text.session_cache_capacity, 0u);
  EXPECT_EQ(model_.text.prefix_cache_capacity, IREE_HOST_SIZE_MAX);
  IREE_ASSERT_OK(Parse(Text(R"(,"prefix_cache_capacity":0)")));
  EXPECT_EQ(model_.text.session_cache_capacity, IREE_HOST_SIZE_MAX);
  EXPECT_EQ(model_.text.prefix_cache_capacity, 0u);
  IREE_ASSERT_OK(
      Parse(Text(R"(,"session_cache_capacity":0,"prefix_cache_capacity":0)")));
  EXPECT_EQ(model_.text.session_cache_capacity, 0u);
  EXPECT_EQ(model_.text.prefix_cache_capacity, 0u);
  for (const char* field :
       {R"(,"cache_target_bytes":-1)", R"(,"cache_target_bytes":1.5)",
        R"(,"cache_target_bytes":"auto")"}) {
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(Text(field)));
  }
  IREE_ASSERT_OK(Parse(Document("sequence", R"(,"weights":"model.irpa")")));
  EXPECT_EQ(model_.text.session_cache_capacity, 0u);
  EXPECT_EQ(model_.text.prefix_cache_capacity, 0u);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      Parse(Document("sequence",
                     R"(,"weights":"model.irpa","cache_target_bytes":0)")));
}

TEST_F(ConfigurationTest, TokenCapacitiesUseSignedCoordinates) {
  for (const char* kind : {"text", "sequence"}) {
    const std::string inputs =
        std::string(R"(,"weights":"model.irpa")") +
        (std::string(kind) == "text" ? R"(,"tokenizer":"tokenizer.json")" : "");
    for (const char* field :
         {"context_capacity", "prefill_capacity", "max_tokens"}) {
      if (std::string(kind) == "sequence" &&
          std::string(field) == "max_tokens") {
        continue;
      }
      SCOPED_TRACE(kind);
      SCOPED_TRACE(field);
      const std::string prefix = inputs + ",\"" + field + "\":";
      for (uint32_t capacity :
           {16385u, 262145u, 1048576u, uint32_t{INT32_MAX}}) {
        SCOPED_TRACE(capacity);
        IREE_ASSERT_OK(
            Parse(Document(kind, prefix + std::to_string(capacity))));
        const auto actual = std::string(field) == "context_capacity"
                                ? model_.text.context_capacity
                            : std::string(field) == "prefill_capacity"
                                ? model_.text.prefill_capacity
                                : model_.text.max_tokens;
        EXPECT_EQ(actual, capacity);
      }
      for (const char* value : {"0", "-1", "2147483648", "4294967296", "1.5"}) {
        SCOPED_TRACE(value);
        IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                              Parse(Document(kind, prefix + value)));
      }
    }
  }
}

TEST_F(ConfigurationTest, CardTokenCapacitiesUseTheDeploymentContract) {
  for (uint32_t capacity : {1048576u, uint32_t{INT32_MAX}}) {
    auto json = Card("text", 2);
    const std::string count = std::to_string(capacity);
    json.insert(json.find("\"pending_requests\""),
                "\"context_capacity\":" + count + ",\"prefill_capacity\":" +
                    count + ",\"max_tokens\":" + count + ",");
    IREE_ASSERT_OK(Load(json));
    EXPECT_EQ(model_.text.context_capacity, capacity);
    EXPECT_EQ(model_.text.prefill_capacity, capacity);
    EXPECT_EQ(model_.text.max_tokens, capacity);
  }
}

TEST_F(ConfigurationTest, SessionMaximumBoundsInitialCapacity) {
  for (const char* kind : {"text", "sequence"}) {
    const std::string inputs =
        std::string(R"(,"weights":"model.irpa")") +
        (std::string(kind) == "text" ? R"(,"tokenizer":"tokenizer.json")" : "");
    for (const unsigned maximum : {1u, 4u, 6u, 100u}) {
      SCOPED_TRACE(kind);
      SCOPED_TRACE(maximum);
      const std::string field = ",\"max_sessions\":" + std::to_string(maximum);
      IREE_ASSERT_OK(Parse(Document(kind, inputs + field)));
      EXPECT_EQ(model_.text.max_sessions, maximum);
      EXPECT_EQ(model_.text.rows, std::min(4u, maximum));
      EXPECT_EQ(model_.text.admission_overtakes, model_.text.rows);
      EXPECT_EQ(model_.text.prefill_capacity, 512u);
      IREE_ASSERT_OK(Parse(Document(kind, inputs + field + R"(,"rows":128)")));
      EXPECT_EQ(model_.text.rows, maximum);
    }
    for (const char* value : {"0", "-1", "2147483648", "1.5", "\"4\""}) {
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Parse(Document(kind, inputs + ",\"max_sessions\":" + value)));
    }
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Image(R"(,"max_sessions":4)")));
}

TEST_F(ConfigurationTest, CardPresetMayBoundSessionsWithoutInitialRows) {
  auto json = Card("text", 2);
  json.insert(json.find("\"pending_requests\""), R"("max_sessions":1,)");
  IREE_ASSERT_OK(Load(json));
  EXPECT_EQ(model_.text.max_sessions, 1u);
  EXPECT_EQ(model_.text.rows, 1u);
}

TEST_F(ConfigurationTest, ImageDefaultsAndSpecializations) {
  IREE_ASSERT_OK(Parse(Image()));
  EXPECT_EQ(model_.kind, LOOM_SERVICE_KIND_IMAGE);
  EXPECT_EQ(model_.image.width, 384u);
  EXPECT_EQ(model_.image.height, 384u);
  EXPECT_EQ(model_.image.text_tokens, 512u);
  EXPECT_EQ(model_.image.command_quantum, 0u);
  EXPECT_EQ(model_.image.adapter.size, 0u);
  IREE_ASSERT_OK(Parse(Image(
      R"(,"adapter":"style\u002esafetensors","width":768,"height":512,"text_tokens":1024,"command_quantum":64,"pending_requests":3)")));
  EXPECT_EQ(String(model_.image.adapter), "style.safetensors");
  EXPECT_EQ(model_.image.width, 768u);
  EXPECT_EQ(model_.image.height, 512u);
  EXPECT_EQ(model_.image.text_tokens, 1024u);
  EXPECT_EQ(model_.image.command_quantum, 64u);
  EXPECT_EQ(model_.pending_requests, 3u);
}

TEST_F(ConfigurationTest, VariantCapacityAppliesToEveryService) {
  for (unsigned capacity : {0u, 1u, 8u}) {
    const auto field = ",\"variant_capacity\":" + std::to_string(capacity);
    IREE_ASSERT_OK(Parse(Text(field)));
    EXPECT_EQ(model_.variant_capacity, capacity);
    IREE_ASSERT_OK(Parse(Image(field)));
    EXPECT_EQ(model_.variant_capacity, capacity);
    for (const char* kind : {"embedding", "decision"}) {
      IREE_ASSERT_OK(Parse(Document(kind, R"(,"assets":".")" + field)));
      EXPECT_EQ(model_.variant_capacity, capacity);
    }
  }
}

TEST_F(ConfigurationTest, SpecializationCacheBoundsReuseNotRequestGeometry) {
  IREE_ASSERT_OK(Parse(Image("")));
  EXPECT_EQ(model_.specialization_cache.capacity, 16u);
  EXPECT_EQ(model_.specialization_cache.max_bytes, 16u * 1024 * 1024);
  IREE_ASSERT_OK(Parse(
      Image(R"(,"specialization_cache":{"capacity":2,"max_bytes":1048576})")));
  EXPECT_EQ(model_.specialization_cache.capacity, 2u);
  EXPECT_EQ(model_.specialization_cache.max_bytes, 1048576u);
  for (const char* kind : {"embedding", "decision"}) {
    IREE_ASSERT_OK(Parse(Document(kind, R"(,"assets":".")")));
    EXPECT_EQ(model_.specialization_cache.capacity, 16u);
    EXPECT_EQ(model_.specialization_cache.max_bytes, 16u * 1024 * 1024);
    IREE_ASSERT_OK(Parse(Document(
        kind,
        R"(,"assets":".","specialization_cache":{"capacity":2,"max_bytes":1048576})")));
    EXPECT_EQ(model_.specialization_cache.capacity, 2u);
    EXPECT_EQ(model_.specialization_cache.max_bytes, 1048576u);
  }
  IREE_ASSERT_OK(
      Parse(Text(R"(,"image":{"prepare":"p","control":"c","assets":"."})")));
  EXPECT_EQ(model_.text.image.specialization_cache.capacity, 16u);
  EXPECT_EQ(model_.text.image.specialization_cache.max_bytes,
            16u * 1024 * 1024);
  IREE_ASSERT_OK(Parse(Text(
      R"(,"image":{"prepare":"p","control":"c","assets":".","specialization_cache":{"capacity":0,"max_bytes":0}})")));
  EXPECT_EQ(model_.text.image.specialization_cache.capacity, 0u);
  EXPECT_EQ(model_.text.image.specialization_cache.max_bytes, 0u);
}

TEST_F(ConfigurationTest, SpecializationCacheRejectsInvalidPolicy) {
  for (const char* value :
       {"null", "[]", R"({"capacity":-1})", R"({"capacity":2147483648})",
        R"({"capacity":1,"capacity":2})", R"({"max_bytes":-1})",
        R"({"max_bytes":"1"})", R"({"other":1})"}) {
    const std::string field = std::string(",\"specialization_cache\":") + value;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Document("embedding", R"(,"assets":".")" + field)));
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(Image(field)));
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        Parse(Text(R"(,"image":{"prepare":"p","control":"c","assets":".")" +
                   field + "}")));
  }
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        Parse(Text(R"(,"specialization_cache":{})")));
}

TEST_F(ConfigurationTest, NativeCapacitiesAreNotOneModelShape) {
  for (unsigned rows : {17u, 32u, 64u, 100u, 129u, 257u, 2147483647u}) {
    IREE_ASSERT_OK(
        Parse(Text(std::string(R"(,"rows":)") + std::to_string(rows))));
    EXPECT_EQ(model_.text.rows, rows);
  }
  for (unsigned depth = 0; depth < 16; ++depth) {
    IREE_ASSERT_OK(
        Parse(Text(std::string(R"(,"draft_depth":)") + std::to_string(depth) +
                   R"(,"prefill_capacity":)" + std::to_string(depth + 1) +
                   R"(,"continuation_epochs":)" + (depth ? "2" : "1"))));
    EXPECT_EQ(model_.text.draft_depth, depth);
  }
  for (unsigned capacity : {513u, 1024u, 4097u, 262144u}) {
    IREE_ASSERT_OK(Parse(
        Text(std::string(R"(,"context_capacity":96,"prefill_capacity":)") +
             std::to_string(capacity))));
    EXPECT_EQ(model_.text.prefill_capacity, capacity);
  }
}

TEST_F(ConfigurationTest, RejectsInvalidAndWrongModalityFields) {
  for (const char* field :
       {R"(,"rows":0)",
        R"(,"rows":2147483648)",
        R"(,"variant_capacity":-1)",
        R"(,"variant_capacity":2147483648)",
        R"(,"rows":2,"rows":4)",
        R"(,"draft_depth":16)",
        R"(,"continuation_epochs":2)",
        R"(,"prefill_capacity":2,"draft_depth":3)",
        R"(,"prefill_capacity":2147483648)",
        R"(,"pool_capacity":256)",
        R"(,"pending_requests":-1)",
        R"(,"max_tokens":1.5)",
        R"(,"typo":true)",
        R"(,"width":384)",
        R"(,"command_quantum":1)",
        R"(,"options":[])",
        R"(,"admission_overtakes":-1)",
        R"(,"admission_overtakes":1.5)",
        R"(,"admission_overtakes":2147483648)",
        R"(,"session_cache_capacity":-1)",
        R"(,"session_cache_capacity":2147483647)",
        R"(,"checkpoint_capacity":2147483647,"session_cache_capacity":1)",
        R"(,"prefix_cache_capacity":-1)",
        R"(,"prefix_cache_capacity":2147483648)",
        R"(,"prefix_cache_capacity":2147483647,"checkpoint_capacity":1)",
        R"(,"prefix_cache_capacity":2147483647,"session_cache_capacity":1)",
        R"(,"checkpoint_capacity":18446744073709551615)"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(Text(field)));
    EXPECT_EQ(model_.sources.values, nullptr);
  }
  for (const char* field :
       {R"(,"options":[])", R"(,"weights":"file.gguf")", R"(,"rows":1)",
        R"(,"width":0)", R"(,"width":384,"width":384)", R"(,"height":-1)",
        R"(,"height":4294967296)", R"(,"text_tokens":0)",
        R"(,"text_tokens":1.5)", R"(,"command_quantum":-1)",
        R"(,"command_quantum":1.5)", R"(,"command_quantum":4294967296)",
        R"(,"adapter":"")", R"(,"adapter":"style\u0000file")"}) {
    SCOPED_TRACE(field);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Parse(Image(field)));
  }
  for (const char* kind : {"embedding", "decision"}) {
    IREE_ASSERT_OK(Parse(Document(kind, R"(,"assets":"weights")")));
    for (const char* field : {R"(,"rows":8)", R"(,"width":32)",
                              R"(,"weights":"x")", R"(,"options":[])"}) {
      IREE_EXPECT_STATUS_IS(
          IREE_STATUS_INVALID_ARGUMENT,
          Parse(Document(kind, std::string(R"(,"assets":"weights")") + field)));
    }
  }
}

TEST_F(ConfigurationTest,
       RejectsMalformedDocumentsAndReleasesPartialOwnership) {
  for (const auto& json :
       {std::string("{}"), std::string(R"({"models":[]})"),
        std::string(R"({"name":"x","definition":null})"),
        std::string(R"({"name":"x","definition":{}})"), Document("audio"),
        Document("text"), Document("image"), Document("embedding"),
        Text() + " trailing", Text(R"(,"prepare":"extra.loom")"),
        Text(R"(,"admission":"open")"),
        Document("embedding", R"(,"assets":".")", R"(,"name":"x")")}) {
    SCOPED_TRACE(json);
    iree::Status status(Parse(json));
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(model_.name.data, nullptr);
    EXPECT_EQ(model_.sources.values, nullptr);
  }
  for (const char* value : {"[]", "[null]", "[1]", R"(["a", "bad\u0000path"])",
                            R"(["a", ""])", R"(["a", {}])"}) {
    const std::string json =
        R"({"name":"x","definition":{"kind":"embedding","assets":".","prepare":"p","control":"c","sources":)" +
        std::string(value) + "}}";
    iree::Status status(Parse(json));
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(model_.sources.values, nullptr);
  }
}

}  // namespace
