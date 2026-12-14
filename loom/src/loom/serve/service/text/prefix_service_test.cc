// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/service_test_fixture.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;
using loom_serve::testing::text::StalledClient;

class PrefixServiceTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = SourceTextServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 2;
    return options;
  }

  void ExpectResponse(const std::string& response, const std::string& prompt,
                      size_t limit, size_t cached) {
    EXPECT_EQ(Content(response), Oracle::Complete(prompt, limit));
    EXPECT_NE(
        response.find("\"cached_tokens\":" + std::to_string(cached) + "}"),
        std::string::npos)
        << response;
    EXPECT_NE(response.find(
                  "\"prompt_tokens\":" + std::to_string(prompt.size()) + ","),
              std::string::npos)
        << response;
  }
};

class RegisteredPrefixServiceTest : public PrefixServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }
};

class SinglePrefixServiceTest : public PrefixServiceTest {
 protected:
  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.prefix_cache_capacity = 1;
    return options;
  }
};

class PrefixCaptureRetirementTest
    : public PrefixServiceTest,
      public ::testing::WithParamInterface<iree_host_size_t> {};

TEST_F(PrefixServiceTest, SharesActiveSourceWithIndependentDivergentRequests) {
  Start(4);
  StalledClient source;
  ASSERT_NO_FATAL_FAILURE(
      source.Send(server_, Request(Message("user", "abxabbxa"), 25)));
  const std::string held =
      R"("phase":"idle","queued_requests":0,"active_requests":1)";
  WaitModelState("fixture-text", held);

  // A real carrier-held source remains active with an outstanding completion
  // reservation. The cached first page is already usable by unrelated peers.
  for (const auto& [prompt, cached] :
       std::vector<std::pair<std::string, size_t>>{
           {"abxaxbb", 4}, {"abxa", 0}, {"abxax", 4}, {"axb", 0}}) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 3))), prompt, 3,
                   cached);
    WaitModelState("fixture-text", held);
  }

  // Cancelling the original row does not cancel an independently retained
  // immutable endpoint or change the tokens selected from another branch.
  ASSERT_NO_FATAL_FAILURE(source.Close());
  WaitModelState("fixture-text",
                 R"("phase":"idle","queued_requests":0,"active_requests":0)");
  ExpectResponse(Read(Send(Request(Message("user", "abxabx"), 3))), "abxabx", 3,
                 4);
  const auto log =
      Read(Send("", "X-Loom-Model: fixture-text\r\n", "/logz", "GET"));
  EXPECT_NE(log.find(R"("event":"prefix_capture")"), std::string::npos) << log;
}

TEST_F(PrefixServiceTest, PreservesNamedCompletedHistoryAfterAutomaticReuse) {
  Start(4);
  ExpectResponse(Read(Send(Request(Message("user", "abxabb"), 2))), "abxabb", 2,
                 0);
  const std::string prompt = "abxaxa";
  const auto first = Read(
      Send(Request(Message("user", prompt), 3), "X-Loom-Session: branch\r\n"));
  ExpectResponse(first, prompt, 3, 4);
  const std::string output = Content(first);
  const auto next = Read(Send(
      Request(Message("user", prompt) + "," + Message("assistant", output) +
                  "," + Message("user", "b"),
              3),
      "X-Loom-Session: branch\r\n"));
  ExpectResponse(next, prompt + output + "#b", 3, prompt.size() + 2);
}

TEST_F(PrefixServiceTest, LruEvictionKeepsRecentlyUsedAncestor) {
  Start(4);
  auto run = [&](const std::string& prompt, size_t cached) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  };
  run("abxabb", 0);
  run("baxaxx", 0);
  run("abxaxx", 4);
  run("xabaax", 0);
  run("abxaab", 4);
  run("baxaxb", 0);
}

TEST_F(PrefixServiceTest, SpareEndpointRetainsSharedAndLateFrontiers) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);
  // The natural four-token frontier serves an earlier divergent request,
  // while the twelve-token frontier skips replay on the longer branch.
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  const std::string long_branch = "abxabbxaxabbxx";
  ExpectResponse(Read(Send(Request(Message("user", long_branch), 2))),
                 long_branch, 2, 12);
}

TEST_F(PrefixServiceTest,
       FullCacheAdvancesLateFrontierWithoutDroppingEarlierBranch) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);

  // The first request fills both records with four- and twelve-token
  // checkpoints. A later continuation advances the twelve-token checkpoint
  // while the four-token checkpoint remains available to an earlier fork.
  const std::string extended = initial + "bbxabbax";
  ExpectResponse(Read(Send(Request(Message("user", extended), 2))), extended, 2,
                 12);
  const std::string early_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", early_branch), 2))),
                 early_branch, 2, 4);
  const std::string retry = extended.substr(0, 20) + "bxa";
  ExpectResponse(Read(Send(Request(Message("user", retry), 2))), retry, 2, 20);
}

TEST_F(PrefixServiceTest, FullCacheFollowsBranchFromRestoredSharedRoot) {
  Start(4);
  const std::string initial = "abxabbxaxabbax";
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 0);

  // Each sibling restores the shared four-token root. Its late frontier
  // replaces the prior leaf, while the root remains available to the next
  // branch. Consecutive branches diverge immediately after the root.
  for (size_t ordinal = 0; ordinal < 12; ++ordinal) {
    std::string sibling = "abxa";
    sibling.push_back("xba"[ordinal % 3]);
    size_t value = ordinal;
    for (size_t position = 0; position < 9; ++position) {
      sibling.push_back("abx"[value % 3]);
      value /= 3;
    }
    ExpectResponse(Read(Send(Request(Message("user", sibling), 2))), sibling, 2,
                   4);
    ExpectResponse(Read(Send(Request(Message("user", sibling), 2))), sibling, 2,
                   12);
  }
  const std::string short_branch = "abxaxbb";
  ExpectResponse(Read(Send(Request(Message("user", short_branch), 2))),
                 short_branch, 2, 4);
  ExpectResponse(Read(Send(Request(Message("user", initial), 2))), initial, 2,
                 4);
}

TEST_F(PrefixServiceTest, DescendantsDoNotEvictCoveredBranches) {
  Start(4);
  // Each cold request advances the frontier it created without evicting the
  // other branch's late endpoint.
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"baxaxabbxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"baxaxabbxabbxx", 12},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(SinglePrefixServiceTest, AdvancesUnsharedFrontierWithoutSpareCapacity) {
  Start(4);
  // The cold request owns the only endpoint until it is reused, so its useful
  // late frontier can replace its earlier capture. An earlier divergence no
  // longer matches once that unshared frontier advances.
  const std::pair<std::string, size_t> cases[] = {
      {"abxabbxaxabbax", 0},
      {"abxabbxaxabbxx", 12},
      {"abxaxbb", 0},
  };
  for (const auto& [prompt, cached] : cases) {
    ExpectResponse(Read(Send(Request(Message("user", prompt), 2))), prompt, 2,
                   cached);
  }
}

TEST_F(PrefixServiceTest, PressureReplaysWhenSelectedPrefixCannotFit) {
  IREE_ASSERT_OK(loom_serve_text_model_free(model_));
  model_ = nullptr;
  auto options = ModelOptions();
  options.pool_capacity = 16;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  // A partial two-page endpoint consumes six tokens. Restoring a full-pool
  // request would need its shared partial tail plus a private replacement.
  // Dropping the optional prefix makes all sixteen positions available.
  Start(3);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabb"), 1))),
                 "abxabxabb", 1, 0);
  ExpectResponse(Read(Send(Request(Message("user", "abxabxabab"), 7))),
                 "abxabxabab", 7, 0);
}

TEST_F(RegisteredPrefixServiceTest,
       DynamicDeclarationReservesIndependentEndpointQuotas) {
  StartManaged();
  std::string declaration =
      Declaration("fixture-text", directory_, "open",
                  R"(,"prefix_cache_capacity":2,"session_cache_capacity":2)");
  ASSERT_EQ(
      Read(Send(declaration, "", "/v1/models/register")).find("HTTP/1.1 202"),
      0u);
  const std::string prefix(32, 'a');
  ExpectResponse(Read(Send(Request(Message("user", prefix + "bb"), 2),
                           "X-Loom-Session: first\r\n")),
                 prefix + "bb", 2, 0);
  ExpectResponse(Read(Send(Request(Message("user", prefix + "xx"), 2),
                           "X-Loom-Session: second\r\n")),
                 prefix + "xx", 2, 32);
  for (const auto& name : {"first", "second"}) {
    const auto pinned =
        Read(Send("", "X-Loom-Session: " + std::string(name) + "\r\n",
                  "/v1/checkpoints/" + std::string(name)));
    EXPECT_EQ(pinned.find("HTTP/1.1 201"), 0u) << pinned;
  }
}

TEST_P(PrefixCaptureRetirementTest,
       StopRetiresAcceptedCaptureBeforeReleasingOwners) {
  auto options = ServiceOptions();
  options.chunk_size = 4;
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(model_, &options, nullptr,
                                                  host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);
  const int client = Send(Request(Message("user", "abxabbxaxa"), 12));
  loom_serve_http_claim_t* connection = nullptr;
  ASSERT_NO_FATAL_FAILURE(Accept(client, interface, &connection));
  const auto capture_accepted = [&] {
    return std::string(interface.snapshot(interface.runtime.self).phase) ==
               "prefix_capture" &&
           interface.telemetry.counters->input_tokens == GetParam();
  };
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, capture_accepted));
  EXPECT_TRUE(interface.runtime.vtable->is_pending(interface.runtime.self));
  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(
      interface,
      [&] {
        return !interface.runtime.vtable->is_pending(interface.runtime.self) &&
               !interface.runtime.vtable->is_active(interface.runtime.self);
      },
      LOOM_RUNTIME_SERVICE_FLAG_STOPPING));
  EXPECT_EQ(interface.telemetry.counters->cancelled, 1u);
  EXPECT_EQ(interface.telemetry.counters->input_tokens, GetParam());
  EXPECT_EQ(interface.telemetry.counters->output_tokens, 0u);
  EXPECT_EQ(loom_serve_text_model_pool_usage(model_).pending, 0u);
  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
  Read(client, /*allow_empty=*/true);
  for (iree_host_size_t i = 0; i < options.row_count; ++i) {
    loom_serve_text_row_reset_retired(loom_serve_text_model_row(model_, i));
  }
  const auto pool = loom_serve_text_model_pool_usage(model_);
  EXPECT_EQ(pool.available, pool.capacity);
}

INSTANTIATE_TEST_SUITE_P(NaturalFrontiers, PrefixCaptureRetirementTest,
                         ::testing::Values(4, 8));

class PromptEndPrefixServiceTest : public PrefixServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void AllocateControlWithChatEnd(const std::string& chat_end_literal,
                                  iree_host_size_t draft_depth = 0) {
    control_path_ =
        iree::testing::MakeTempFilePath("control_chat_end", ".loom");
    ASSERT_NO_FATAL_FAILURE(EditNativeProvider(
        directory_ + "/control.loom", control_path_,
        "func.def public @chat_end(%state: i64) -> (buffer, i64) {\n"
        "  %empty = buffer.constant utf8(\"\") : buffer\n"
        "  func.return %empty, %state : buffer, i64\n"
        "}",
        "func.def public @chat_end(%state: i64) -> (buffer, i64) {\n"
        "  %header = buffer.constant utf8(\"" +
            chat_end_literal +
            "\") : buffer\n"
            "  func.return %header, %state : buffer, i64\n"
            "}"));
    auto options = ModelOptions();
    options.sources.control = iree_make_cstring_view(control_path_.c_str());
    options.draft_depth = draft_depth;
    IREE_ASSERT_OK(loom_serve_text_model_allocate(
        device_, storage_owner_, &options, host_allocator_, &model_));
  }

  void StartWithOptions(iree_host_size_t chunk_size,
                        iree_host_size_t prefix_capacity,
                        iree_host_size_t continuation_epochs = 1) {
    chunk_size_ = chunk_size;
    prefix_capacity_ = prefix_capacity;
    continuation_epochs_ = continuation_epochs;
    Start(chunk_size);
  }

  loom_serve_text_service_options_t ServiceOptions() const override {
    auto options = PrefixServiceTest::ServiceOptions();
    options.chunk_size = chunk_size_;
    options.prefix_cache_capacity = prefix_capacity_;
    options.continuation_epochs = continuation_epochs_;
    return options;
  }

  std::string control_path_;
  iree_host_size_t chunk_size_ = 8;
  iree_host_size_t prefix_capacity_ = 2;
  iree_host_size_t continuation_epochs_ = 1;
};

TEST_F(PromptEndPrefixServiceTest,
       CapturesPreGenerationBoundaryAcrossTurnsWithStrippedReasoning) {
  // "#x" models a volatile generation header (such as an assistant thinking
  // opener) omitted when later turns replay committed history.
  ASSERT_NO_FATAL_FAILURE(AllocateControlWithChatEnd("#x"));
  StartWithOptions(/*chunk_size=*/8, /*prefix_capacity=*/2);

  // Turn 1 is shorter than chunk_size (7 < 8), so no natural chunk boundary
  // occurs. Prefill pauses before "#x" (position 5) and captures it.
  const std::string turn1_msgs = Message("user", "abxab");
  ExpectResponse(Read(Send(Request(turn1_msgs, 2))), "abxab#x", 2, 0);

  // Turn 2 replaces the generation header at position 5 with the assistant
  // reply (omitting reasoning), yet still reuses all 5 committed history
  // tokens and captures its own pre-chat_end frontier at position 10.
  const std::string turn2_msgs = turn1_msgs + "," + Message("assistant", "a") +
                                 "," + Message("user", "bxa");
  ExpectResponse(Read(Send(Request(turn2_msgs, 2))), "abxaba#bxa#x", 2, 5);

  // Turn 3 reuses position 10 and advances the late slot in place to 15 while
  // keeping the Turn-1 root at position 5.
  const std::string turn3_msgs = turn2_msgs + "," + Message("assistant", "b") +
                                 "," + Message("user", "xba");
  ExpectResponse(Read(Send(Request(turn3_msgs, 2))), "abxaba#bxab#xba#x", 2,
                 10);

  // A sibling branching from Turn 1 still hits the preserved root at 5.
  const std::string sibling_msgs =
      turn1_msgs + "," + Message("assistant", "b") + "," + Message("user", "a");
  ExpectResponse(Read(Send(Request(sibling_msgs, 2))), "abxabb#a#x", 2, 5);
}

TEST_F(PromptEndPrefixServiceTest,
       PromptEndPauseRespectsContinuationEpochsAndDrafting) {
  ASSERT_NO_FATAL_FAILURE(AllocateControlWithChatEnd("#x", /*draft_depth=*/3));
  // chunk_size=4 with continuation_epochs=2 yields an 8-token prefill window.
  // A 6-token history + 2-token chat_end stops the continuation cleanly at 6
  // without consuming "#x" or emitting a premature selection.
  StartWithOptions(/*chunk_size=*/4, /*prefix_capacity=*/2,
                   /*continuation_epochs=*/2);

  const std::string turn1_msgs = Message("user", "abxabb");
  ExpectResponse(Read(Send(Request(turn1_msgs, 3))), "abxabb#x", 3, 0);

  const std::string turn2_msgs = turn1_msgs + "," + Message("assistant", "a") +
                                 "," + Message("user", "xb");
  ExpectResponse(Read(Send(Request(turn2_msgs, 3))), "abxabba#xb#x", 3, 6);

  const std::string turn3_msgs = turn2_msgs + "," + Message("assistant", "b") +
                                 "," + Message("user", "ax");
  ExpectResponse(Read(Send(Request(turn3_msgs, 3))), "abxabba#xbb#ax#x", 3, 10);
}

TEST_F(PromptEndPrefixServiceTest,
       SkipsSubBlockDeltasAndPreservesSoleSingleSlotRoot) {
  ASSERT_NO_FATAL_FAILURE(AllocateControlWithChatEnd("#x"));
  StartWithOptions(/*chunk_size=*/8, /*prefix_capacity=*/2);

  // Turn 1 captures position 5 (block_size = 4).
  const std::string turn1_msgs = Message("user", "abxab");
  ExpectResponse(Read(Send(Request(turn1_msgs, 2))), "abxab#x", 2, 0);

  // Turn 2 adds only 2 committed history tokens (< block_size = 4), so it
  // skips pausing and does not capture position 7.
  const std::string turn2_msgs = turn1_msgs + "," + Message("assistant", "a");
  ExpectResponse(Read(Send(Request(turn2_msgs, 2))), "abxaba##x", 2, 5);

  // Turn 3 adds 2 more (total delta 4 >= block_size from 5), so it still
  // restores 5, then pauses and captures 9.
  const std::string turn3_msgs = turn2_msgs + "," + Message("user", "xb");
  ExpectResponse(Read(Send(Request(turn3_msgs, 2))), "abxaba#xb#x", 2, 5);

  // Turn 4 restores the newly captured position 9.
  const std::string turn4_msgs =
      turn3_msgs + "," + Message("assistant", "b") + "," + Message("user", "a");
  ExpectResponse(Read(Send(Request(turn4_msgs, 2))), "abxaba#xbb#a#x", 2, 9);
}

TEST_F(PromptEndPrefixServiceTest, SingleSlotPreservesRestoredPromptEndRoot) {
  ASSERT_NO_FATAL_FAILURE(AllocateControlWithChatEnd("#x"));
  StartWithOptions(/*chunk_size=*/8, /*prefix_capacity=*/1);

  const std::string turn1_msgs = Message("user", "abxab");
  ExpectResponse(Read(Send(Request(turn1_msgs, 2))), "abxab#x", 2, 0);

  // In a single-slot cache, Turn 2 restores the sole root at 5 and preserves
  // it instead of evicting it for position 10.
  const std::string turn2_msgs = turn1_msgs + "," + Message("assistant", "a") +
                                 "," + Message("user", "bxa");
  ExpectResponse(Read(Send(Request(turn2_msgs, 2))), "abxaba#bxa#x", 2, 5);

  const std::string turn3_msgs =
      turn2_msgs + "," + Message("assistant", "b") + "," + Message("user", "a");
  ExpectResponse(Read(Send(Request(turn3_msgs, 2))), "abxaba#bxab#a#x", 2, 5);
}

}  // namespace
