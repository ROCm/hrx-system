// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/policy.h"

#include <string>
#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/tools/loom-router/affinity.h"

namespace {

constexpr loom_router_policy_t kPolicy = {
    /*max_skew=*/2, /*reprefill_tokens=*/100, /*token_scale=*/1000};
constexpr iree_host_size_t kNoHome = LOOM_ROUTER_NO_HOME;

struct Views {
  std::vector<loom_router_instance_view_t> values;

  Views(std::initializer_list<iree_host_size_t> pending,
        std::initializer_list<iree_host_size_t> down = {},
        std::initializer_list<int64_t> tokens = {}) {
    for (iree_host_size_t value : pending) {
      values.push_back({value, 0, 1.0, true, true});
    }
    for (iree_host_size_t index : down) {
      values[index].healthy = false;
    }
    iree_host_size_t i = 0;
    for (int64_t value : tokens) {
      values[i++].tokens = value;
    }
  }
};

struct PlacementCase {
  const char* name;
  iree_host_size_t home;
  int64_t tokens;
  Views views;
  iree_host_size_t index;
  loom_router_placement_reason_t reason;
};

TEST(PlacementPolicyTest, Cases) {
  const PlacementCase cases[] = {
      {"new key takes the idle instance", kNoHome, 50, Views({3, 1}), 1,
       LOOM_ROUTER_PLACEMENT_NEW},
      {"new key counts in-flight tokens as load", kNoHome, 50,
       Views({1, 1}, {}, {5000, 0}), 1, LOOM_ROUTER_PLACEMENT_NEW},
      {"new key tie goes to the first instance", kNoHome, 50, Views({2, 2}), 0,
       LOOM_ROUTER_PLACEMENT_NEW},
      {"new key skips an unhealthy instance", kNoHome, 50, Views({5, 0}, {1}),
       0, LOOM_ROUTER_PLACEMENT_NEW},
      {"new key with every instance down still gets one", kNoHome, 50,
       Views({4, 1}, {0, 1}), 1, LOOM_ROUTER_PLACEMENT_NEW},
      {"returning key stays when loads are equal", 0, 50, Views({2, 2}), 0,
       LOOM_ROUTER_PLACEMENT_AFFINITY},
      {"returning key stays at skew equal to the limit", 0, 50, Views({4, 2}),
       0, LOOM_ROUTER_PLACEMENT_AFFINITY},
      {"small returning key moves past the skew limit", 0, 50, Views({5, 2}), 1,
       LOOM_ROUTER_PLACEMENT_SKEW_MOVE},
      {"large returning key stays past the skew limit", 0, 100, Views({9, 0}),
       0, LOOM_ROUTER_PLACEMENT_AFFINITY},
      {"key just under the token limit moves", 0, 99, Views({9, 0}), 1,
       LOOM_ROUTER_PLACEMENT_SKEW_MOVE},
      {"returning key stays when its home is the lighter one", 1, 10,
       Views({9, 0}), 1, LOOM_ROUTER_PLACEMENT_AFFINITY},
      {"returning key leaves an unhealthy home", 0, 5000, Views({0, 9}, {0}), 1,
       LOOM_ROUTER_PLACEMENT_HOME_DOWN},
      {"returning key stays when the other instance is down", 0, 10,
       Views({9, 0}, {1}), 0, LOOM_ROUTER_PLACEMENT_AFFINITY},
      {"returning key with every instance down is placed by load", 0, 10,
       Views({9, 0}, {0, 1}), 1, LOOM_ROUTER_PLACEMENT_SKEW_MOVE},
  };
  for (const PlacementCase& test : cases) {
    SCOPED_TRACE(test.name);
    const loom_router_placement_t placement =
        loom_router_place(&kPolicy, test.views.values.data(),
                          test.views.values.size(), test.home, test.tokens,
                          /*movable=*/true);
    EXPECT_EQ(placement.index, test.index);
    EXPECT_EQ(placement.reason, test.reason);
  }
}

TEST(PlacementPolicyTest, WeightDividesLoadAndSkew) {
  Views views({3, 1});
  views.values[0].weight = 4;
  auto placement = loom_router_place(&kPolicy, views.values.data(), 2, kNoHome,
                                     0, /*movable=*/true);
  EXPECT_EQ(placement.index, 0u);
  views.values[0].pending = 12;
  placement = loom_router_place(&kPolicy, views.values.data(), 2, 0, 0,
                                /*movable=*/true);
  EXPECT_EQ(placement.reason, LOOM_ROUTER_PLACEMENT_AFFINITY);
  views.values[0].pending = 13;
  placement = loom_router_place(&kPolicy, views.values.data(), 2, 0, 0,
                                /*movable=*/true);
  EXPECT_EQ(placement.reason, LOOM_ROUTER_PLACEMENT_SKEW_MOVE);
}

TEST(PlacementPolicyTest, ImmovableHomeIgnoresSkew) {
  Views views({9, 0});
  const auto placement = loom_router_place(&kPolicy, views.values.data(), 2, 0,
                                           0, /*movable=*/false);
  EXPECT_EQ(placement.index, 0u);
  EXPECT_EQ(placement.reason, LOOM_ROUTER_PLACEMENT_AFFINITY);
}

TEST(PlacementPolicyTest, IneligibleInstancesAreNeverCandidates) {
  Views views({9, 0, 5});
  views.values[1].eligible = false;
  auto placement = loom_router_place(&kPolicy, views.values.data(), 3, kNoHome,
                                     0, /*movable=*/true);
  EXPECT_EQ(placement.index, 2u);
  placement = loom_router_place(&kPolicy, views.values.data(), 3, 1, 0,
                                /*movable=*/true);
  EXPECT_EQ(placement.index, 2u);
  EXPECT_EQ(placement.reason, LOOM_ROUTER_PLACEMENT_HOME_DOWN);
  iree_host_size_t order[3];
  ASSERT_EQ(
      loom_router_fallback_order(&kPolicy, views.values.data(), 3, 2, order),
      2u);
  EXPECT_EQ(order[1], 0u);
}

TEST(PlacementPolicyTest, FallbackOrderPrefersHealthyThenLight) {
  Views views({0, 3, 1}, {0});
  iree_host_size_t order[3];
  ASSERT_EQ(
      loom_router_fallback_order(&kPolicy, views.values.data(), 3, 1, order),
      3u);
  EXPECT_EQ(order[0], 1u);
  EXPECT_EQ(order[1], 2u);
  EXPECT_EQ(order[2], 0u);
}

std::string Message(const char* role, const std::string& content) {
  return std::string("{\"role\":\"") + role + "\",\"content\":" + content + "}";
}

std::string Chat(const std::string& system, const std::string& user,
                 const std::vector<std::string>& history = {}) {
  std::string body = "{\"model\":\"m\",\"messages\":[" +
                     Message("system", "\"" + system + "\"") + "," +
                     Message("user", "\"" + user + "\"");
  for (const std::string& message : history) {
    body += "," + message;
  }
  return body + "]}";
}

std::string Padding(int tokens) {
  return Message("assistant", "\"" + std::string(tokens * 4, 'x') + "\"");
}

class ConversationKeyTest : public ::testing::Test {
 protected:
  void SetUp() override {
    iree_string_builder_initialize(iree_allocator_system(), &key_);
  }
  void TearDown() override { iree_string_builder_deinitialize(&key_); }

  std::string Key(const std::string& body, const char* session = "") {
    int64_t tokens = 0;
    IREE_EXPECT_OK(loom_router_chat_identity(
        iree_make_string_view(body.data(), body.size()),
        iree_make_cstring_view(session), &key_, &tokens));
    return std::string(iree_string_builder_buffer(&key_),
                       iree_string_builder_size(&key_));
  }

  int64_t Tokens(const std::string& body) {
    int64_t tokens = 0;
    IREE_EXPECT_OK(loom_router_chat_identity(
        iree_make_string_view(body.data(), body.size()),
        iree_string_view_empty(), &key_, &tokens));
    return tokens;
  }

  iree_string_builder_t key_;
};

TEST_F(ConversationKeyTest, HistoryGrowthKeepsKey) {
  const std::string key = Key(Chat("s", "u"));
  EXPECT_EQ(key.rfind("h:", 0), 0u);
  EXPECT_EQ(key.size(), 66u);
  EXPECT_EQ(key, Key(Chat("s", "u", {Padding(10)})));
}

TEST_F(ConversationKeyTest, FirstUserMessageDistinguishes) {
  EXPECT_NE(Key(Chat("s", "a")), Key(Chat("s", "b")));
  EXPECT_NE(Key(Chat("s1", "a")), Key(Chat("s2", "a")));
}

TEST_F(ConversationKeyTest, SessionHeaderWins) {
  EXPECT_EQ(Key(Chat("s", "a"), "x"), "sid:x");
  EXPECT_EQ(Key(Chat("s", "a"), "x"), Key(Chat("s", "b", {Padding(5)}), "x"));
}

TEST_F(ConversationKeyTest, KeyMatchesTheDocumentedDigest) {
  // SHA-256 of ["s","u"].
  EXPECT_EQ(
      Key(Chat("s", "u")),
      "h:bdf41f1785ee1de7bfe1ac41c981aad8b73717d693aee877062b1a32d8d740ed");
  // SHA-256 of [null,"u"].
  EXPECT_EQ(
      Key("{\"messages\":[" + Message("user", "\"u\"") + "]}"),
      "h:6f32dddafe2013c203092ba15ffbe5957ad93da66657f4cf407e9450a3cfac02");
}

TEST_F(ConversationKeyTest, NonStringContentIsCanonical) {
  const std::string lhs =
      "{\"messages\":[" +
      Message("user", "[{\"type\":\"text\",\"text\":\"hi\"}]") + "]}";
  const std::string rhs =
      "{\"messages\":[" +
      Message("user", "[ {\"text\" : \"\\u0068i\", \"type\":\"text\"} ]") +
      "]}";
  EXPECT_EQ(Key(lhs), Key(rhs));
  EXPECT_NE(Key(lhs),
            Key("{\"messages\":[" + Message("user", "\"hi\"") + "]}"));
}

TEST_F(ConversationKeyTest, TokenEstimateIsCharactersOverFour) {
  EXPECT_EQ(Tokens("{\"messages\":[" +
                   Message("user", "\"" + std::string(400, 'x') + "\"") + "]}"),
            100);
  EXPECT_EQ(
      Tokens("{\"messages\":[" +
             Message("user", "\"\xC3\xA9\xC3\xA9\xC3\xA9\xC3\xA9\"") + "]}"),
      1);
}

TEST_F(ConversationKeyTest, BodiesWithoutMessagesHaveNoKey) {
  EXPECT_EQ(Key("not json"), "");
  EXPECT_EQ(Key("[1,2]"), "");
  EXPECT_EQ(Key("{\"messages\":\"text\"}", "x"), "");
  EXPECT_EQ(Tokens("{\"prompt\":\"" + std::string(400, 'x') + "\"}"), 0);
}

TEST(BodyModelTest, ReadsTopLevelModel) {
  iree_string_builder_t model;
  iree_string_builder_initialize(iree_allocator_system(), &model);
  IREE_ASSERT_OK(loom_router_body_model(
      IREE_SV("{\"messages\":[],\"model\":\"t\\u0070\"}"), &model));
  EXPECT_EQ(std::string(iree_string_builder_buffer(&model),
                        iree_string_builder_size(&model)),
            "tp");
  IREE_ASSERT_OK(loom_router_body_model(IREE_SV("{\"model\":3}"), &model));
  EXPECT_EQ(iree_string_builder_size(&model), 0u);
  IREE_ASSERT_OK(loom_router_body_model(IREE_SV("multipart"), &model));
  EXPECT_EQ(iree_string_builder_size(&model), 0u);
  iree_string_builder_deinitialize(&model);
}

TEST(StatusReportTest, SumsRequestsAndReadiness) {
  loom_router_status_report_t report;
  IREE_ASSERT_OK(loom_router_status_report_initialize(
      IREE_SV("{\"object\":\"list\",\"data\":["
              "{\"id\":\"tp0\",\"loom\":{\"registration\":\"ready\"},"
              "\"status\":{\"queued_requests\":2,\"active_requests\":3,"
              "\"held_requests\":1,\"admission\":\"open\"}},"
              "{\"id\":\"drained\",\"status\":{\"admission\":\"drained\"}},"
              "{\"id\":\"preparing\",\"loom\":{\"registration\":"
              "\"preparing\"},\"status\":{\"held_requests\":4}}],"
              "\"server\":{}}"),
      iree_allocator_system(), &report));
  EXPECT_EQ(report.pending, 10u);
  ASSERT_EQ(report.model_count, 3u);
  EXPECT_TRUE(iree_string_view_equal(report.models[0].id, IREE_SV("tp0")));
  EXPECT_TRUE(report.models[0].ready);
  EXPECT_FALSE(report.models[1].ready);
  EXPECT_FALSE(report.models[2].ready);
  loom_router_status_report_deinitialize(&report);
}

TEST(StatusReportTest, RejectsDocumentsWithoutData) {
  loom_router_status_report_t report;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_router_status_report_initialize(IREE_SV("{\"status\":\"ready\"}"),
                                           iree_allocator_system(), &report));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_router_status_report_initialize(
                            IREE_SV("{\"data\":[{\"status\":{}}]}"),
                            iree_allocator_system(), &report));
  EXPECT_EQ(report.models, nullptr);
}

TEST(AffinityTest, EvictsLeastRecentlyInserted) {
  loom_router_affinity_t* affinity = nullptr;
  IREE_ASSERT_OK(
      loom_router_affinity_allocate(2, iree_allocator_system(), &affinity));
  iree_host_size_t index = 9;
  IREE_ASSERT_OK(loom_router_affinity_insert(affinity, IREE_SV("a"), 0));
  IREE_ASSERT_OK(loom_router_affinity_insert(affinity, IREE_SV("b"), 1));
  EXPECT_TRUE(loom_router_affinity_lookup(affinity, IREE_SV("a"), &index));
  IREE_ASSERT_OK(loom_router_affinity_insert(affinity, IREE_SV("c"), 0));
  IREE_ASSERT_OK(loom_router_affinity_insert(affinity, IREE_SV("a"), 0));
  EXPECT_FALSE(loom_router_affinity_lookup(affinity, IREE_SV("b"), &index));
  EXPECT_TRUE(loom_router_affinity_lookup(affinity, IREE_SV("a"), &index));
  EXPECT_EQ(index, 0u);
  EXPECT_EQ(loom_router_affinity_size(affinity), 2u);
  loom_router_affinity_free(affinity);
}

TEST(AffinityTest, ReplacesAndRemovesKeys) {
  loom_router_affinity_t* affinity = nullptr;
  IREE_ASSERT_OK(
      loom_router_affinity_allocate(64, iree_allocator_system(), &affinity));
  for (int i = 0; i < 200; ++i) {
    const std::string key = "k" + std::to_string(i);
    IREE_ASSERT_OK(loom_router_affinity_insert(
        affinity, iree_make_string_view(key.data(), key.size()), i % 3));
  }
  EXPECT_EQ(loom_router_affinity_size(affinity), 64u);
  iree_host_size_t index = 0;
  EXPECT_FALSE(loom_router_affinity_lookup(affinity, IREE_SV("k135"), &index));
  ASSERT_TRUE(loom_router_affinity_lookup(affinity, IREE_SV("k199"), &index));
  EXPECT_EQ(index, 1u);
  IREE_ASSERT_OK(loom_router_affinity_insert(affinity, IREE_SV("k199"), 2));
  ASSERT_TRUE(loom_router_affinity_lookup(affinity, IREE_SV("k199"), &index));
  EXPECT_EQ(index, 2u);
  loom_router_affinity_remove(affinity, IREE_SV("k199"));
  EXPECT_FALSE(loom_router_affinity_lookup(affinity, IREE_SV("k199"), &index));
  EXPECT_EQ(loom_router_affinity_size(affinity), 63u);
  loom_router_affinity_free(affinity);
}

}  // namespace
