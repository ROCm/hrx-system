// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/configuration.h"

#include <string>

#include "iree/io/file_contents.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "iree/testing/temp_file.h"

namespace {

class ConfigurationTest : public ::testing::Test {
 protected:
  void TearDown() override {
    loom_router_configuration_deinitialize(&configuration_);
  }

  iree_status_t Initialize(const std::string& json) {
    loom_router_configuration_deinitialize(&configuration_);
    return loom_router_configuration_initialize(
        iree_make_string_view(json.data(), json.size()),
        iree_allocator_system(), &configuration_);
  }

  void ExpectFailure(const std::string& json, const char* diagnostic) {
    const iree::Status status(Initialize(json));
    EXPECT_EQ(status.code(), iree::StatusCode::kInvalidArgument)
        << status.ToString();
    EXPECT_NE(status.ToString().find(diagnostic), std::string::npos)
        << status.ToString();
    EXPECT_EQ(configuration_.instances, nullptr);
    EXPECT_EQ(configuration_.strings, nullptr);
  }

  static std::string String(iree_string_view_t value) {
    return std::string(value.data, value.size);
  }

  static std::string Document(const std::string& fields,
                              const std::string& instance =
                                  "{\"name\":\"a\",\"address\":\"127.0.0.1:"
                                  "8001\"}") {
    return "{\"listen\":\"127.0.0.1:8000\"," + fields +
           (fields.empty() ? "" : ",") + "\"instances\":[" + instance + "]}";
  }

  loom_router_configuration_t configuration_ = {};
};

TEST_F(ConfigurationTest, DecodesDeployment) {
  IREE_ASSERT_OK(Initialize(R"({
    "listen": "0.0.0.0:8000",
    "max_skew": 3,
    "reprefill_tokens": 2048,
    "affinity_capacity": 500,
    "timeout_ms": 30000,
    "cooloff_ms": 2500,
    "probe_interval_ms": 250,
    "token_scale": 4096.5,
    "connections": 16,
    "instances": [
      {"name": "a", "address": "127.0.0.1:8001", "models": ["tp0", "xy"]},
      {"name": "b", "address": "[::1]:8002", "weight": 2.5}
    ]
  })"));
  EXPECT_EQ(String(configuration_.listen), "0.0.0.0:8000");
  EXPECT_EQ(configuration_.policy.max_skew, 3);
  EXPECT_EQ(configuration_.policy.reprefill_tokens, 2048);
  EXPECT_EQ(configuration_.policy.token_scale, 4096.5);
  EXPECT_EQ(configuration_.affinity_capacity, 500u);
  EXPECT_EQ(configuration_.timeout, 30000ll * 1000000);
  EXPECT_EQ(configuration_.cooloff, 2500ll * 1000000);
  EXPECT_EQ(configuration_.probe_interval, 250ll * 1000000);
  EXPECT_EQ(configuration_.connections, 16u);
  ASSERT_EQ(configuration_.instance_count, 2u);
  const auto& a = configuration_.instances[0];
  EXPECT_EQ(String(a.name), "a");
  EXPECT_EQ(String(a.address_text), "127.0.0.1:8001");
  EXPECT_GT(a.address.length, 0u);
  ASSERT_EQ(a.models.count, 2u);
  EXPECT_EQ(String(a.models.values[0]), "tp0");
  EXPECT_EQ(String(a.models.values[1]), "xy");
  EXPECT_EQ(a.weight, 1.0);
  const auto& b = configuration_.instances[1];
  EXPECT_EQ(String(b.name), "b");
  EXPECT_EQ(b.models.count, 0u);
  EXPECT_EQ(b.weight, 2.5);
}

TEST_F(ConfigurationTest, DefaultsMatchTheDocumentedPolicy) {
  IREE_ASSERT_OK(Initialize(Document("")));
  EXPECT_EQ(configuration_.policy.max_skew, 2);
  EXPECT_EQ(configuration_.policy.reprefill_tokens, 4096);
  EXPECT_EQ(configuration_.policy.token_scale, 8192.0);
  EXPECT_EQ(configuration_.affinity_capacity, 10000u);
  EXPECT_EQ(configuration_.timeout, 600ll * 1000000000);
  EXPECT_EQ(configuration_.cooloff, 10ll * 1000000000);
  EXPECT_EQ(configuration_.probe_interval, 1000ll * 1000000);
  EXPECT_EQ(configuration_.connections, 64u);
}

TEST_F(ConfigurationTest, LoadsFromFile) {
  iree::testing::TempFilePath path("loom-router-config", ".json");
  const std::string json = Document("\"max_skew\":5");
  IREE_ASSERT_OK(iree_io_file_contents_write(
      path.path_view(), iree_make_const_byte_span(json.data(), json.size()),
      iree_allocator_system()));
  IREE_ASSERT_OK(loom_router_configuration_load(
      path.path_view(), iree_allocator_system(), &configuration_));
  EXPECT_TRUE(path.Remove());
  EXPECT_EQ(configuration_.policy.max_skew, 5);
  loom_router_configuration_deinitialize(&configuration_);
  const iree::Status status(
      loom_router_configuration_load(IREE_SV("/nonexistent/router.json"),
                                     iree_allocator_system(), &configuration_));
  EXPECT_FALSE(status.ok());
  EXPECT_NE(status.ToString().find("/nonexistent/router.json"),
            std::string::npos);
}

TEST_F(ConfigurationTest, RejectsMalformedRootsByName) {
  ExpectFailure("[]", "");
  ExpectFailure(Document("") + "{}", "trailing router configuration JSON");
  ExpectFailure(Document("\"backend\":\"x\""),
                "unknown router configuration field 'backend'");
  ExpectFailure(Document("\"max_skew\":\"2\""),
                "wrongly typed router configuration field 'max_skew'");
  ExpectFailure(Document("\"max_skew\":1,\"max_skew\":2"),
                "duplicate or wrongly typed router configuration field "
                "'max_skew'");
  ExpectFailure(Document("\"max_skew\":-1"),
                "router configuration field 'max_skew' must be an integer");
  ExpectFailure(Document("\"timeout_ms\":1.5"),
                "router configuration field 'timeout_ms' must be an integer");
  ExpectFailure(Document("\"probe_interval_ms\":0"),
                "'probe_interval_ms' must be an integer");
  ExpectFailure(Document("\"connections\":0"),
                "'connections' must be an integer");
  ExpectFailure(Document("\"affinity_capacity\":0"),
                "'affinity_capacity' must be an integer");
  ExpectFailure(Document("\"token_scale\":0"),
                "router configuration field 'token_scale'");
  ExpectFailure("{\"instances\":[{\"name\":\"a\",\"address\":\"1.2.3.4:5\"}]}",
                "requires 'listen'");
  ExpectFailure(
      "{\"listen\":\"localhost\",\"instances\":[{\"name\":\"a\","
      "\"address\":\"1.2.3.4:5\"}]}",
      "router configuration field 'listen'");
  ExpectFailure("{\"listen\":\"127.0.0.1:8000\"}",
                "'instances' must list at least one instance");
  ExpectFailure("{\"listen\":\"127.0.0.1:8000\",\"instances\":[]}",
                "'instances' must list at least one instance");
}

TEST_F(ConfigurationTest, RejectsMalformedInstancesByName) {
  ExpectFailure(Document("", "\"a\""), "instances[0] must be an object");
  ExpectFailure(Document("", "{\"name\":\"a\"}"),
                "instances[0]: missing field 'address'");
  ExpectFailure(Document("", "{\"address\":\"127.0.0.1:1\"}"),
                "instances[0]: missing field 'name'");
  ExpectFailure(
      Document("", "{\"name\":\"a\",\"address\":\"127.0.0.1:1\",\"port\":1}"),
      "instances[0]: unknown field 'port'");
  ExpectFailure(Document("", "{\"name\":\"\",\"address\":\"127.0.0.1:1\"}"),
                "instances[0] field 'name'");
  ExpectFailure(Document("", "{\"name\":\"a\",\"address\":\"localhost:8001\"}"),
                "instances[0] field 'address'");
  ExpectFailure(Document("",
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:1\"},"
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:2\"}"),
                "instances[1] field 'name': duplicate instance name 'a'");
  ExpectFailure(
      Document("", "{\"name\":\"a\",\"address\":\"127.0.0.1:1\",\"weight\":0}"),
      "instances[0] field 'weight'");
  ExpectFailure(Document("",
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:1\","
                         "\"weight\":\"2\"}"),
                "instances[0]: duplicate or wrongly typed field 'weight'");
  ExpectFailure(Document("",
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:1\","
                         "\"models\":\"tp0\"}"),
                "instances[0]: duplicate or wrongly typed field 'models'");
  ExpectFailure(Document("",
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:1\","
                         "\"models\":[]}"),
                "instances[0] field 'models' must name at least one model");
  ExpectFailure(Document("",
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:1\","
                         "\"models\":[\"tp0\",3]}"),
                "instances[0] field 'models'[1]");
  ExpectFailure(Document("",
                         "{\"name\":\"a\",\"address\":\"127.0.0.1:1\","
                         "\"models\":[\"tp0\",\"tp0\"]}"),
                "instances[0] field 'models'[1]");
}

}  // namespace
