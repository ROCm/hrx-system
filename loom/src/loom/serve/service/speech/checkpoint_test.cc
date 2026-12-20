// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/speech/checkpoint.h"

#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "loom/serve/service/speech/service_test.h"

namespace {

class SpeechCheckpointTest : public ::testing::Test {
 protected:
  void SetUp() override {
    loom_runtime_host_t* host = nullptr;
    loom_runtime_device_group_t* group = nullptr;
    cache_.host_allocator = iree_allocator_system();
    IREE_ASSERT_OK(loom_serve::testing::AcquireApplication(
        cache_.host_allocator, &host, &group));
    auto* storage = loom_runtime_device_group_pool_at(group, 0);
    cache_.pool = loom_runtime_pool_memory(storage);
    if (cache_.pool) {
      const auto geometry = loom_runtime_pool_state_geometry(storage);
      bytes_ = geometry.mapping_size;
      IREE_ASSERT_OK(loom_runtime_memory_arena_allocate(
          cache_.pool, geometry, 2 * bytes_, &cache_.arena));
    }
  }

  void TearDown() override {
    loom_runtime_memory_operation_await(cache_.operation);
    if (cache_.arena) {
      IREE_ASSERT_OK(loom_runtime_memory_arena_detach(cache_.arena));
      IREE_ASSERT_OK(loom_serve_speech_checkpoint_clear(&cache_));
      loom_runtime_memory_arena_free(cache_.arena);
    }
  }

  loom_serve_speech_checkpoint_t* Acquire(
      loom_serve_speech_checkpoint_t** registration,
      loom_serve_speech_checkpoint_access_t expected) {
    loom_serve_speech_checkpoint_t* lease = nullptr;
    loom_serve_speech_checkpoint_access_t access;
    IREE_EXPECT_OK(loom_serve_speech_checkpoint_acquire(
        &cache_, bytes_, registration, &lease, &access));
    EXPECT_EQ(access, expected);
    return lease;
  }

  void Drain() {
    while (loom_serve_speech_checkpoint_is_pending(&cache_)) {
      bool progress = false;
      IREE_ASSERT_OK(loom_serve_speech_checkpoint_advance(&cache_, &progress));
      loom_runtime_memory_operation_await(cache_.operation);
    }
  }

  void Publish(loom_serve_speech_checkpoint_t** registration) {
    auto* writer = Acquire(registration, LOOM_SERVE_SPEECH_CHECKPOINT_SAVE);
    ASSERT_NE(writer, nullptr);
    IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(
        loom_serve_speech_checkpoint_buffer(writer), 0, bytes_));
    loom_serve_speech_checkpoint_release(&cache_, writer, true);
  }

  // The real model owns the cache and each registration owns its weak entry.
  loom_serve_speech_checkpoint_cache_t cache_ = {};
  // A single mapping per checkpoint makes reuse observable with two addresses.
  iree_device_size_t bytes_ = 1;
  // Original speaker's registration.
  loom_serve_speech_checkpoint_t* first_ = nullptr;
  // The independently reclaimable speaker.
  loom_serve_speech_checkpoint_t* second_ = nullptr;
  // New recording published under the first speaker's name.
  loom_serve_speech_checkpoint_t* replacement_ = nullptr;
};

TEST_F(SpeechCheckpointTest, ActiveReadersSurviveReplacementAndPressure) {
  if (!cache_.arena) {
    EXPECT_EQ(Acquire(&first_, LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED), nullptr);
    return;
  }
  auto* writer = Acquire(&first_, LOOM_SERVE_SPEECH_CHECKPOINT_SAVE);
  ASSERT_NE(writer, nullptr);
  EXPECT_EQ(Acquire(&first_, LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED), nullptr);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(
      loom_serve_speech_checkpoint_buffer(writer), 0, bytes_));
  loom_serve_speech_checkpoint_release(&cache_, writer, true);
  auto* reader = Acquire(&first_, LOOM_SERVE_SPEECH_CHECKPOINT_RESTORE);
  ASSERT_EQ(reader, writer);

  auto* peer = Acquire(&second_, LOOM_SERVE_SPEECH_CHECKPOINT_SAVE);
  ASSERT_NE(peer, nullptr);
  const uint64_t peer_offset = loom_serve_speech_checkpoint_offset(peer);
  IREE_ASSERT_OK(loom_runtime_virtual_buffer_commit(
      loom_serve_speech_checkpoint_buffer(peer), 0, bytes_));
  loom_serve_speech_checkpoint_release(&cache_, peer, true);
  auto reclaimer = loom_serve_speech_checkpoint_reclaimer(&cache_);
  loom_runtime_residency_projection_t projection;
  IREE_ASSERT_OK(reclaimer.forecast(reclaimer.self, nullptr, &projection));
  EXPECT_EQ(projection.resident_bytes, bytes_);
  EXPECT_TRUE(reclaimer.request(reclaimer.self));
  EXPECT_EQ(second_, nullptr);
  EXPECT_EQ(first_, reader);

  loom_serve_speech_checkpoint_forget(&cache_, first_);
  EXPECT_EQ(first_, nullptr);
  EXPECT_EQ(Acquire(&replacement_, LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED),
            nullptr);
  ASSERT_NO_FATAL_FAILURE(Drain());
  EXPECT_TRUE(loom_runtime_virtual_buffer_is_backed(
      loom_serve_speech_checkpoint_buffer(reader), 0, bytes_));
  auto* replacement = Acquire(&replacement_, LOOM_SERVE_SPEECH_CHECKPOINT_SAVE);
  ASSERT_NE(replacement, nullptr);
  EXPECT_EQ(loom_serve_speech_checkpoint_offset(replacement), peer_offset);
  // A cancelled writer never makes a partially written checkpoint readable.
  loom_serve_speech_checkpoint_release(&cache_, replacement, false);
  EXPECT_EQ(replacement_, nullptr);
  loom_serve_speech_checkpoint_release(&cache_, reader, true);
  ASSERT_NO_FATAL_FAILURE(Drain());
  EXPECT_EQ(cache_.oldest, nullptr);
}

TEST_F(SpeechCheckpointTest, FullArenaRetiresOnlyTheLeastRecentIdleSpeaker) {
  if (!cache_.arena) {
    GTEST_SKIP() << "checkpoints require elastic storage";
  }
  ASSERT_NO_FATAL_FAILURE(Publish(&first_));
  ASSERT_NO_FATAL_FAILURE(Publish(&second_));
  auto* reader = Acquire(&first_, LOOM_SERVE_SPEECH_CHECKPOINT_RESTORE);
  ASSERT_NE(reader, nullptr);
  // Cancellation of a reader doesn't invalidate a completed checkpoint.
  loom_serve_speech_checkpoint_release(&cache_, reader, false);
  ASSERT_EQ(first_, reader);
  EXPECT_EQ(Acquire(&replacement_, LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED),
            nullptr);
  EXPECT_EQ(second_, nullptr);
  EXPECT_TRUE(loom_serve_speech_checkpoint_is_pending(&cache_));
  EXPECT_EQ(Acquire(&second_, LOOM_SERVE_SPEECH_CHECKPOINT_UNCACHED), nullptr);
  EXPECT_EQ(first_, reader);
  ASSERT_NO_FATAL_FAILURE(Drain());
  ASSERT_NO_FATAL_FAILURE(Publish(&replacement_));
  ASSERT_EQ(first_, reader);
  EXPECT_NE(replacement_, nullptr);
}

}  // namespace
