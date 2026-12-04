// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/ring_control.h"

#include <vector>

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/service/telemetry/record.h"

namespace {

struct Opened {
  loom_serve_text_checkpoint_control_t* control;
  loom_serve_text_checkpoint_consumer_t consumer;
  loom_serve_text_receipt_t receipt;
  loom_serve_text_checkpoint_action_t action;
  bool settled;
};

struct Client {
  bool left;
  int ended;
  int aborted;
  bool has_result;
  loom_serve_text_checkpoint_result_t result;
  iree_status_code_t failure;
};

bool ClientIsOpen(void* self) {
  return !static_cast<Client*>(self)->left;
}

iree_status_t ClientEnd(void* self,
                        const loom_serve_text_checkpoint_request_t* request,
                        const loom_serve_text_checkpoint_result_t* result,
                        const iree_status_t failure,
                        loom_serve_text_telemetry_t* telemetry,
                        const loom_serve_text_receipt_t* receipt,
                        iree_string_builder_t* scratch) {
  auto* client = static_cast<Client*>(self);
  ++client->ended;
  client->has_result = result != nullptr;
  if (result) {
    client->result = *result;
  }
  client->failure = iree_status_code(failure);
  return iree_ok_status();
}

void ClientAbort(void* self, loom_service_telemetry_outcome_t outcome,
                 const iree_status_t status,
                 loom_serve_text_telemetry_t* telemetry,
                 const loom_serve_text_receipt_t* receipt) {
  ++static_cast<Client*>(self)->aborted;
}

class TextRingControlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    IREE_ASSERT_OK(
        loom_serve_text_telemetry_initialize(nullptr, allocator_, &telemetry_));
    iree_string_builder_initialize(allocator_, &scratch_);
  }

  void TearDown() override {
    loom_serve_text_ring_control_abort(&control_, &telemetry_);
    for (auto& shard : opened_) {
      for (auto& open : shard) {
        if (!open.settled) {
          open.consumer.abort(open.consumer.self,
                              LOOM_SERVICE_TELEMETRY_CANCELLED,
                              iree_status_from_code(IREE_STATUS_CANCELLED),
                              &telemetry_, &open.receipt);
        }
      }
    }
    iree_string_builder_deinitialize(&scratch_);
    loom_serve_text_telemetry_deinitialize(&telemetry_);
  }

  void Ring(size_t count) {
    opened_.assign(count, {});
    busy_.assign(count, false);
    shard_ = {this, &vtable_, 0, count};
  }

  static iree_status_t OpenCheckpoint(
      void* self, iree_host_size_t shard_index,
      const loom_serve_text_checkpoint_request_t* request,
      loom_serve_text_checkpoint_control_t** out_control) {
    auto* test = static_cast<TextRingControlTest*>(self);
    *out_control = nullptr;
    if (test->busy_[shard_index]) {
      return iree_ok_status();
    }
    Opened open = {};
    IREE_RETURN_IF_ERROR(loom_serve_text_checkpoint_control_allocate(
        request, test->allocator_, &open.control, &open.consumer));
    open.receipt = loom_serve_text_telemetry_begin(&test->telemetry_);
    open.action = request->action;
    test->opened_[shard_index].push_back(open);
    *out_control = open.control;
    return iree_ok_status();
  }

  iree_status_t Open(loom_serve_text_checkpoint_action_t action) {
    request_ = {action, IREE_SV("retained"),
                action == LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN
                    ? IREE_SV("conversation")
                    : iree_string_view_empty()};
    return loom_serve_text_ring_control_open(
        &shard_, &request_,
        {&client_, ClientIsOpen, ClientEnd, ClientAbort}, {}, allocator_,
        &control_);
  }

  void Succeed(size_t shard, size_t position, size_t host_bytes = 0) {
    Opened& open = opened_[shard].back();
    const loom_serve_text_checkpoint_request_t* request =
        loom_serve_text_checkpoint_control_request(open.control);
    const loom_serve_text_checkpoint_result_t result = {position, host_bytes};
    open.settled = true;
    IREE_ASSERT_OK(open.consumer.end(open.consumer.self, request, &result,
                                     iree_ok_status(), &telemetry_,
                                     &open.receipt, &scratch_));
  }

  void Refuse(size_t shard, iree_status_code_t code) {
    Opened& open = opened_[shard].back();
    const loom_serve_text_checkpoint_request_t* request =
        loom_serve_text_checkpoint_control_request(open.control);
    iree_status_t failure = iree_make_status(code, "refused");
    open.settled = true;
    IREE_ASSERT_OK(open.consumer.end(open.consumer.self, request, nullptr,
                                     failure, &telemetry_, &open.receipt,
                                     &scratch_));
    iree_status_free(failure);
  }

  void Advance() {
    IREE_ASSERT_OK(loom_serve_text_ring_control_advance(&control_, &telemetry_,
                                                        &scratch_));
  }

  size_t Count(size_t shard, loom_serve_text_checkpoint_action_t action) {
    size_t count = 0;
    for (const auto& open : opened_[shard]) {
      count += open.action == action;
    }
    return count;
  }

  const iree_allocator_t allocator_ = iree_allocator_system();
  const loom_serve_text_shard_vtable_t vtable_ = {
      .open_checkpoint = OpenCheckpoint};
  loom_serve_text_shard_t shard_ = {};
  loom_serve_text_telemetry_t telemetry_ = {};
  iree_string_builder_t scratch_ = {};
  std::vector<std::vector<Opened>> opened_;
  std::vector<bool> busy_;
  loom_serve_text_checkpoint_request_t request_ = {};
  Client client_ = {};
  loom_serve_text_ring_control_t* control_ = nullptr;
};

TEST_F(TextRingControlTest, AnswersOnlyOnceEveryShardHasCompleted) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  ASSERT_NE(control_, nullptr);
  Succeed(0, 7);
  Advance();
  EXPECT_EQ(client_.ended, 0);
  Succeed(1, 7);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  ASSERT_TRUE(client_.has_result);
  EXPECT_EQ(client_.result.position, 7u);
  EXPECT_EQ(control_, nullptr);
}

TEST_F(TextRingControlTest, SumsHostBytesAcrossShards) {
  Ring(3);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND));
  Succeed(0, 9, 10);
  Succeed(1, 9, 20);
  Succeed(2, 9, 30);
  Advance();
  ASSERT_TRUE(client_.has_result);
  EXPECT_EQ(client_.result.position, 9u);
  EXPECT_EQ(client_.result.host_bytes, 60u);
}

TEST_F(TextRingControlTest, BusyShardOpensNothing) {
  Ring(3);
  busy_[2] = true;
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  EXPECT_EQ(control_, nullptr);
  for (size_t shard = 0; shard < 2; ++shard) {
    ASSERT_EQ(opened_[shard].size(), 1u);
    EXPECT_FALSE(
        opened_[shard][0].consumer.is_open(opened_[shard][0].consumer.self));
  }
  EXPECT_EQ(client_.ended + client_.aborted, 0);
}

TEST_F(TextRingControlTest, PinRefusedByOneShardIsWithdrawnFromTheOthers) {
  Ring(3);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  Succeed(0, 7);
  Refuse(1, IREE_STATUS_RESOURCE_EXHAUSTED);
  Succeed(2, 7);
  Advance();
  EXPECT_EQ(client_.ended, 0);
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 1u);
  EXPECT_EQ(Count(1, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 0u);
  EXPECT_EQ(Count(2, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 1u);
  Advance();
  EXPECT_EQ(client_.ended, 0);
  Succeed(0, 7);
  Advance();
  EXPECT_EQ(client_.ended, 0);
  Succeed(2, 7);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_FALSE(client_.has_result);
  EXPECT_EQ(client_.failure, IREE_STATUS_RESOURCE_EXHAUSTED);
  EXPECT_EQ(control_, nullptr);
}

TEST_F(TextRingControlTest, WithdrawalWaitsForABusyControlSlot) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  Succeed(0, 7);
  Refuse(1, IREE_STATUS_NOT_FOUND);
  busy_[0] = true;
  Advance();
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 0u);
  EXPECT_EQ(client_.ended, 0);
  busy_[0] = false;
  Advance();
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 1u);
  Succeed(0, 7);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_EQ(client_.failure, IREE_STATUS_NOT_FOUND);
}

TEST_F(TextRingControlTest, PinRefusedAsNotReadyByALaggingShardIsRetried) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  Succeed(0, 7);
  Refuse(1, IREE_STATUS_FAILED_PRECONDITION);
  Advance();
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 1u);
  Succeed(0, 7);
  Advance();
  EXPECT_EQ(client_.ended, 0);
  for (size_t shard = 0; shard < 2; ++shard) {
    EXPECT_EQ(Count(shard, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN), 2u);
  }
  Succeed(0, 7);
  Succeed(1, 7);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  ASSERT_TRUE(client_.has_result);
  EXPECT_EQ(client_.result.position, 7u);
}

TEST_F(TextRingControlTest, PinRefusedAsNotReadyByEveryShardIsReported) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  Refuse(0, IREE_STATUS_FAILED_PRECONDITION);
  Refuse(1, IREE_STATUS_FAILED_PRECONDITION);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_EQ(client_.failure, IREE_STATUS_FAILED_PRECONDITION);
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN), 1u);
}

TEST_F(TextRingControlTest, RetryEndsWhenTheCallerLeaves) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  Succeed(0, 7);
  client_.left = true;
  Refuse(1, IREE_STATUS_FAILED_PRECONDITION);
  Advance();
  Succeed(0, 7);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_EQ(client_.failure, IREE_STATUS_FAILED_PRECONDITION);
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN), 1u);
}

TEST_F(TextRingControlTest, ShardsThatDisagreeOnPositionFailAndWithdraw) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  Succeed(0, 7);
  Succeed(1, 8);
  Advance();
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 1u);
  EXPECT_EQ(Count(1, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 1u);
  Succeed(0, 7);
  Succeed(1, 8);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_EQ(client_.failure, IREE_STATUS_INTERNAL);
}

TEST_F(TextRingControlTest, FailedSuspensionIsReportedWithoutWithdrawal) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_SUSPEND));
  Succeed(0, 7, 10);
  Refuse(1, IREE_STATUS_FAILED_PRECONDITION);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_EQ(client_.failure, IREE_STATUS_FAILED_PRECONDITION);
  EXPECT_EQ(Count(0, LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE), 0u);
}

TEST_F(TextRingControlTest, FailedReleaseIsReportedWithoutWithdrawal) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_RELEASE));
  Refuse(0, IREE_STATUS_NOT_FOUND);
  Succeed(1, 7);
  Advance();
  EXPECT_EQ(client_.ended, 1);
  EXPECT_EQ(client_.failure, IREE_STATUS_NOT_FOUND);
  EXPECT_EQ(opened_[1].size(), 1u);
}

TEST_F(TextRingControlTest, AbortAnswersTheClientAndClosesEveryShard) {
  Ring(2);
  IREE_ASSERT_OK(Open(LOOM_SERVE_TEXT_CHECKPOINT_ACTION_PIN));
  loom_serve_text_ring_control_abort(&control_, &telemetry_);
  EXPECT_EQ(control_, nullptr);
  EXPECT_EQ(client_.aborted, 1);
  for (const auto& shard : opened_) {
    EXPECT_FALSE(shard[0].consumer.is_open(shard[0].consumer.self));
  }
}

}  // namespace
