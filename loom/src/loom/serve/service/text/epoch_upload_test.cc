// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/epoch_upload.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <string>
#include <vector>

#include "loom/serve/service/text/epoch.h"
#include "loom/serve/service/text/model_instance.h"
#include "loom/serve/service/text/service_test_fixture.h"
#include "loom/serve/service/text/stream.h"

namespace {

using loom_serve::testing::text::Oracle;
using loom_serve::testing::text::SourceTextServiceTest;

class SourceEpochUploadTest : public SourceTextServiceTest {
 protected:
  loom_serve_text_options_t ModelOptions() const override {
    auto options = SourceTextServiceTest::ModelOptions();
    options.prefill_capacity = 4097;
    options.context_capacity = 8192;
    options.pool_capacity = 8192;
    return options;
  }

  // Distinct sentinels reveal uploads of unwritten host capacity.
  const uint8_t host_canary_ = 0x31;
  // Borrowed fill pattern remains alive through failed submission retirement.
  const uint8_t device_canary_ = 0xA7;
  // Download payloads outlive terminal queue cleanup in the fixture teardown.
  std::array<std::vector<uint8_t>, 2> downloaded_;
};

TEST_F(SourceEpochUploadTest, LivePacketsPreserveUnusedHostAndDeviceCapacity) {
  // Inspect native packet storage without introducing a serving observation
  // hook. All encoding, uploads, numerical execution, and publication below
  // use the real model path, shared by CPU and native GPU suites.
  const std::array<iree_byte_span_t, 2> host = {
      model_->control.host.bytes[TEXT_HOST_METADATA],
      model_->control.host.bytes[TEXT_HOST_TOKENS],
  };
  const std::array<iree_hal_buffer_t*, 2> device = {
      model_->state.epoch.buffers[1], model_->state.epoch.buffers[4]};
  std::array<Oracle, 4> reference;
  for (auto [span_count, tokens_per_span] :
       {std::array{4u, 1024u}, {1u, 1u}, {3u, 341u}, {1u, 7u}}) {
    SCOPED_TRACE(::testing::Message()
                 << "spans=" << span_count << " tokens=" << tokens_per_span);
    uint64_t completion = 0;
    for (size_t slot = 0; slot < host.size(); ++slot) {
      std::memset(host[slot].data, host_canary_, host[slot].data_length);
      const iree_hal_fill_region_t fill_region = {
          .row_length = host[slot].data_length,
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t fill = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
          .fill =
              {
                  .target_buffer = device[slot],
                  .region = &fill_region,
                  .pattern = &device_canary_,
                  .pattern_length = sizeof(device_canary_),
              },
      };
      IREE_ASSERT_OK(loom_runtime_execution_transfer(model_->execution, 1,
                                                     &fill, &completion));
    }
    std::array<std::vector<int32_t>, 4> inputs;
    std::array<loom_serve_text_span_t, 4> spans;
    for (size_t row = 0; row < span_count; ++row) {
      inputs[row].resize(tokens_per_span);
      for (size_t i = 0; i < tokens_per_span; ++i) {
        inputs[row][i] = (i + row) % 3;
        reference[row].Consume(inputs[row][i]);
      }
      spans[row] = {row, tokens_per_span, inputs[row].data(),
                    LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT};
    }
    IREE_ASSERT_OK(
        loom_serve_text_model_epoch(model_, span_count, spans.data()));
    EXPECT_EQ(iree_unaligned_load_le_u32(host[0].data + 8),
              span_count * tokens_per_span);
    EXPECT_EQ(iree_unaligned_load_le_u32(host[0].data + 12), 0u);
    EXPECT_EQ(iree_unaligned_load_le_u32(host[0].data + 16), 0u);
    EXPECT_EQ(iree_unaligned_load_le_u32(host[0].data + 20), 0u);
    const size_t stop_offset = 24 + span_count * 36;
    for (size_t i = 0; i < span_count * 5; ++i) {
      EXPECT_EQ(iree_unaligned_load_le_u32(host[0].data + stop_offset +
                                           i * sizeof(uint32_t)),
                0u);
    }
    const std::array<size_t, 2> live_lengths = {
        stop_offset + span_count * 5 * sizeof(uint32_t),
        span_count * tokens_per_span * sizeof(int32_t)};
    for (size_t row = 0; row < span_count; ++row) {
      EXPECT_EQ(
          loom_serve_text_row_token(loom_serve_text_model_row(model_, row)),
          reference[row].Predict());
    }
    for (size_t slot = 0; slot < host.size(); ++slot) {
      downloaded_[slot].resize(host[slot].data_length);
      const iree_hal_transfer_region_t download_region = {
          .row_length = downloaded_[slot].size(),
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t download = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download =
              {
                  .source_buffer = device[slot],
                  .target = downloaded_[slot].data(),
                  .region = &download_region,
              },
      };
      IREE_ASSERT_OK(loom_runtime_execution_transfer(model_->execution, 1,
                                                     &download, &completion));
    }
    IREE_ASSERT_OK(loom_runtime_execution_wait(model_->execution, completion));
    for (size_t slot = 0; slot < host.size(); ++slot) {
      EXPECT_EQ(std::memcmp(downloaded_[slot].data(), host[slot].data,
                            live_lengths[slot]),
                0);
      for (size_t i = live_lengths[slot]; i < host[slot].data_length; ++i) {
        ASSERT_EQ(host[slot].data[i], host_canary_)
            << "host slot=" << slot << " byte=" << i;
        ASSERT_EQ(downloaded_[slot][i], device_canary_)
            << "device slot=" << slot << " byte=" << i;
      }
    }
  }
}

class EpochUploadTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(SourceTextServiceTest::SetUp());
    IREE_ASSERT_OK(loom_runtime_device_create_execution(device_, storage_owner_,
                                                        &execution_));
    IREE_ASSERT_OK(
        loom_runtime_execution_reserve_workspace(execution_, kCapacity, 256));
    uint64_t completion = 0;
    for (size_t slot = 0; slot < host_.size(); ++slot) {
      host_[slot].resize(kCapacity, static_cast<uint8_t>(0x31 + slot));
      packets_[slot] =
          iree_make_const_byte_span(host_[slot].data(), host_[slot].size());
    }
    for (size_t slot = 0; slot < targets_.size(); ++slot) {
      result_[slot].resize(kCapacity);
      const auto request =
          iree_hal_make_pool_reservation_request(kCapacity, 256);
      IREE_ASSERT_OK(loom_runtime_execution_alloca(execution_, 1, &request,
                                                   &targets_[slot]));
      const iree_hal_fill_region_t fill_region = {
          .row_length = kCapacity,
          .row_count = 1,
          .slice_count = 1,
      };
      const iree_hal_transfer_operation_t fill = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_FILL,
          .fill =
              {
                  .target_buffer = targets_[slot],
                  .region = &fill_region,
                  .pattern = &canary_,
                  .pattern_length = sizeof(canary_),
              },
      };
      IREE_ASSERT_OK(
          loom_runtime_execution_transfer(execution_, 1, &fill, &completion));
    }
    IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, completion));
  }

  void TearDown() override {
    if (gate_) {
      IREE_EXPECT_OK(iree_hal_semaphore_signal(gate_, 2, nullptr));
    }
    for (auto* target : targets_) {
      iree_hal_buffer_release(target);
    }
    if (execution_) {
      IREE_EXPECT_OK(loom_runtime_execution_drain(execution_));
    }
    loom_runtime_execution_release(execution_);
    iree_hal_semaphore_release(gate_);
    SourceTextServiceTest::TearDown();
  }

  void Range(uint64_t source, uint64_t source_offset, uint64_t target,
             uint64_t target_offset, uint64_t length) {
    const size_t begin = plan_.size();
    plan_.resize(begin + 40);
    iree_unaligned_store_le_u64(plan_.data() + begin, source);
    iree_unaligned_store_le_u64(plan_.data() + begin + 8, source_offset);
    iree_unaligned_store_le_u64(plan_.data() + begin + 16, target);
    iree_unaligned_store_le_u64(plan_.data() + begin + 24, target_offset);
    iree_unaligned_store_le_u64(plan_.data() + begin + 32, length);
  }

  void Range(uint64_t slot, uint64_t offset, uint64_t length) {
    Range(slot, offset, slot, offset, length);
  }

  iree_status_t Submit() {
    return loom_serve_text_epoch_upload(
        execution_, iree_make_const_byte_span(plan_.data(), plan_.size()),
        packets_.data(), targets_.data());
  }

  void Download() {
    iree_hal_transfer_operation_t operations[2];
    iree_hal_transfer_region_t operations_regions[IREE_ARRAYSIZE(operations)];
    for (size_t slot = 0; slot < targets_.size(); ++slot) {
      operations_regions[slot] = iree_hal_transfer_region_t{
          .row_length = result_[slot].size(),
          .row_count = 1,
          .slice_count = 1,
      };
      operations[slot] = {
          .type = IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD,
          .download =
              {
                  .source_buffer = targets_[slot],
                  .target = result_[slot].data(),
                  .region = &operations_regions[slot],
              },
      };
    }
    uint64_t completion = 0;
    IREE_ASSERT_OK(loom_runtime_execution_transfer(
        execution_, IREE_ARRAYSIZE(operations), operations, &completion));
    IREE_ASSERT_OK(loom_runtime_execution_wait(execution_, completion));
  }

  // Capacity includes a discontiguous payload and untouched trailing storage.
  static constexpr size_t kCapacity = 256 * 1024;
  // Borrowed fill pattern survives asynchronous initialization.
  uint8_t canary_ = 0xA7;
  // Host payloads remain alive through every accepted queue access.
  std::array<std::vector<uint8_t>, LOOM_SERVE_TEXT_UPLOAD_SOURCE_COUNT> host_;
  // Stable packet descriptors point into the retained host payloads.
  std::array<iree_const_byte_span_t, LOOM_SERVE_TEXT_UPLOAD_SOURCE_COUNT>
      packets_;
  // Actual downloaded contents, including holes and inactive capacity.
  std::array<std::vector<uint8_t>, LOOM_SERVE_TEXT_UPLOAD_TARGET_COUNT> result_;
  // Independent device packet capacity reused across submissions.
  std::array<iree_hal_buffer_t*, LOOM_SERVE_TEXT_UPLOAD_TARGET_COUNT> targets_ =
      {};
  // Source plan storage need not survive the submission call.
  std::vector<uint8_t> plan_;
  // Real command/transfer timeline, with no mock submission layer.
  loom_runtime_execution_t* execution_ = nullptr;
  // Explicitly controlled queue readiness for borrowed lifetime coverage.
  iree_hal_semaphore_t* gate_ = nullptr;
};

TEST_F(EpochUploadTest, SparseRangesPreserveHolesAndReuseCapacity) {
  std::array<std::vector<uint8_t>, 2> expected;
  for (auto& bytes : expected) {
    bytes.resize(kCapacity, canary_);
  }
  uint8_t generation = 0x41;
  for (size_t rows : {4u, 1u, 3u, 1u}) {
    plan_.clear();
    for (size_t slot = 0; slot < targets_.size(); ++slot) {
      const size_t begin = slot ? 65536 : 0;
      const size_t length = slot ? rows * 40976 : 12 + rows * 20;
      std::fill(host_[slot].begin(), host_[slot].end(), generation++);
      std::copy_n(host_[slot].begin() + begin, length,
                  expected[slot].begin() + begin);
      Range(slot, begin, length);
    }
    IREE_ASSERT_OK(Submit());
    ASSERT_NO_FATAL_FAILURE(Download());
    for (size_t slot = 0; slot < result_.size(); ++slot) {
      // Changing every host byte catches accidental uploads beyond the current
      // live extent, including storage used by a larger previous invocation.
      for (size_t i = 0; i < kCapacity; ++i) {
        ASSERT_EQ(result_[slot][i], expected[slot][i])
            << "slot=" << slot << "byte=" << i << "rows=" << rows;
      }
    }
  }
}

TEST_F(EpochUploadTest, ValidatesWholePlanBeforePublishingAnyRange) {
  const std::array<std::array<uint64_t, 5>, 7> invalid = {{
      {3, 0, 1, 0, 1},
      {0, 0, 2, 0, 1},
      {0, kCapacity + 1, 1, 0, 0},
      {1, 0, 1, kCapacity, 1},
      {1, 1, 1, 0, UINT64_MAX},
      {0, 0, 0, 64, 1},
      {0, 0, 0, 0, 1},
  }};
  const std::array<iree_status_code_t, 7> expected = {
      IREE_STATUS_INVALID_ARGUMENT, IREE_STATUS_INVALID_ARGUMENT,
      IREE_STATUS_OUT_OF_RANGE,     IREE_STATUS_OUT_OF_RANGE,
      IREE_STATUS_OUT_OF_RANGE,     IREE_STATUS_INVALID_ARGUMENT,
      IREE_STATUS_INVALID_ARGUMENT,
  };
  for (size_t index = 0; index < invalid.size(); ++index) {
    const auto& range = invalid[index];
    plan_.clear();
    for (size_t i = 0; i < 65; ++i) {
      Range(0, i, 1);
    }
    Range(range[0], range[1], range[2], range[3], range[4]);
    const auto before = loom_runtime_execution_frontier(execution_);
    IREE_EXPECT_STATUS_IS(expected[index], Submit());
    const auto after = loom_runtime_execution_frontier(execution_);
    EXPECT_EQ(before.values[0], after.values[0]);
  }
  plan_.assign(39, 0);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, Submit());
  ASSERT_NO_FATAL_FAILURE(Download());
  for (const auto& bytes : result_) {
    for (uint8_t value : bytes) {
      ASSERT_EQ(value, canary_);
    }
  }
}

TEST_F(EpochUploadTest, EmptyRangesDoNotSubmitWork) {
  const auto before = loom_runtime_execution_frontier(execution_);
  IREE_ASSERT_OK(Submit());
  Range(0, kCapacity, 0);
  Range(1, 0, 0);
  IREE_ASSERT_OK(Submit());
  const auto after = loom_runtime_execution_frontier(execution_);
  EXPECT_EQ(before.values[0], after.values[0]);
  ASSERT_NO_FATAL_FAILURE(Download());
  for (const auto& bytes : result_) {
    for (uint8_t value : bytes) {
      ASSERT_EQ(value, canary_);
    }
  }
}

TEST_F(EpochUploadTest, HostAndDeviceBoundsAreIndependent) {
  // Both host and device capacity are independently established boundaries.
  packets_[0].data_length = 17;
  Range(0, 16, 2);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Submit());
  plan_.clear();
  host_[1].resize(kCapacity + 16);
  packets_[1] = iree_make_const_byte_span(host_[1].data(), host_[1].size());
  Range(1, kCapacity, 1);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE, Submit());
  ASSERT_NO_FATAL_FAILURE(Download());
  for (const auto& bytes : result_) {
    for (uint8_t value : bytes) {
      ASSERT_EQ(value, canary_);
    }
  }
}

TEST_F(EpochUploadTest, MultipleBatchesBorrowPayloadButNotPlan) {
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      loom_runtime_device_handle(device_), IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
      0, IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &gate_));
  uint64_t value = 1;
  IREE_ASSERT_OK(
      loom_runtime_execution_barrier(execution_, {1, &gate_, &value}));
  for (size_t slot = 0; slot < targets_.size(); ++slot) {
    for (size_t i = slot; i < 130; i += 2) {
      Range(slot, i * 2, 1);
    }
  }
  Range(0, kCapacity, 0);
  IREE_ASSERT_OK(Submit());
  std::fill(plan_.begin(), plan_.end(), 0xFF);
  IREE_ASSERT_OK(iree_hal_semaphore_signal(gate_, value, nullptr));
  ASSERT_NO_FATAL_FAILURE(Download());
  for (size_t slot = 0; slot < result_.size(); ++slot) {
    for (size_t i = 0; i < kCapacity; ++i) {
      const bool written = i < 260 && i % 2 == 0 && (i / 2) % 2 == slot;
      ASSERT_EQ(result_[slot][i], written ? host_[slot][i] : canary_);
    }
  }
}

TEST_F(EpochUploadTest, CompactSourcesScatterAndBroadcastWithoutPacking) {
  std::array<std::vector<uint8_t>, 2> expected;
  for (auto& bytes : expected) {
    bytes.resize(kCapacity, canary_);
  }
  for (size_t slot = 0; slot < host_.size(); ++slot) {
    for (size_t i = 0; i < kCapacity; ++i) {
      host_[slot][i] = static_cast<uint8_t>(i * 17 + (i >> 8) + slot * 31);
    }
  }
  // Source ordinals and offsets need not mirror destination placement. The
  // second copy broadcasts immutable bytes without duplicating the source.
  Range(1, 31, 0, 64, 17);
  Range(1, 31, 0, 192, 17);
  Range(2, 64, 0, 320, 48);
  Range(0, 0, 1, 65536, 40976);
  std::copy_n(host_[1].begin() + 31, 17, expected[0].begin() + 64);
  std::copy_n(host_[1].begin() + 31, 17, expected[0].begin() + 192);
  std::copy_n(host_[2].begin() + 64, 48, expected[0].begin() + 320);
  std::copy_n(host_[0].begin(), 40976, expected[1].begin() + 65536);
  IREE_ASSERT_OK(Submit());
  ASSERT_NO_FATAL_FAILURE(Download());
  EXPECT_EQ(result_, expected);
}

TEST_F(SourceEpochUploadTest,
       MaskedEpochSelectsPermittedTokensAndRejectsEmpty) {
  ASSERT_TRUE(model_->control.source_supports_masks);
  const int32_t vocab_size = loom_serve_text_model_vocab_size(model_);
  ASSERT_EQ(vocab_size, 4);
  const size_t mask_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;
  std::vector<uint32_t> only_1(mask_words, 0u);
  only_1[0] = 1u << 1u;
  const int32_t token0 = 1;
  const int32_t token1 = 1;
  Oracle oracle;
  oracle.Consume(token0);
  const std::array<loom_serve_text_span_t, 2> mixed_spans = {{
      {0, 1, &token0, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
      {1, 1, &token1, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       only_1.data()},
  }};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, mixed_spans.size(),
                                             mixed_spans.data()));
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 0)),
            oracle.Predict());
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 1)), 1);

  // An all-zero mask leaves empty support (-1) and must fail with INTERNAL.
  std::vector<uint32_t> empty_mask(mask_words, 0u);
  const loom_serve_text_span_t empty_span = {
      0, 1,       &token0,          LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
      0, nullptr, empty_mask.data()};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        loom_serve_text_model_epoch(model_, 1, &empty_span));
}

TEST_F(SourceEpochUploadTest, MaskedEpochDeduplicatesPointersAndClearsTail) {
  ASSERT_TRUE(model_->control.source_supports_masks);
  const int32_t vocab_size = loom_serve_text_model_vocab_size(model_);
  ASSERT_EQ(vocab_size, 4);
  const size_t mask_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;

  // Set trailing bits (>= vocab_size=4) alongside bit 1 / bit 2; host staging
  // must clear out-of-vocab bits and deduplicate equal host mask pointers.
  std::vector<uint32_t> mask_a(mask_words, 0u);
  std::vector<uint32_t> mask_b(mask_words, 0u);
  mask_a[0] = (1u << 1u) | 0xFFFF0000u;
  mask_b[0] = (1u << 2u) | 0xFFF00000u;
  const int32_t tokens[4] = {0, 1, 2, 1};
  Oracle oracle;
  oracle.Consume(tokens[3]);
  const std::array<loom_serve_text_span_t, 4> spans = {{
      {0, 1, &tokens[0], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       mask_a.data()},
      {1, 1, &tokens[1], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       mask_b.data()},
      {2, 1, &tokens[2], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       mask_a.data()},
      {3, 1, &tokens[3], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       nullptr},
  }};
  IREE_ASSERT_OK(
      loom_serve_text_model_epoch(model_, spans.size(), spans.data()));
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 0)), 1);
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 1)), 2);
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 2)), 1);
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 3)),
            oracle.Predict());

  // Only out-of-vocab bits set: host trailing-bit clearing leaves 0 valid bits.
  std::vector<uint32_t> tail_only(mask_words, 0xFFFFFFF0u);
  const loom_serve_text_span_t tail_span = {
      0, 1,       &tokens[0],      LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
      0, nullptr, tail_only.data()};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        loom_serve_text_model_epoch(model_, 1, &tail_span));
}

TEST_F(SourceEpochUploadTest, MaskedEpochRejectsProposeAndContinuation) {
  ASSERT_TRUE(model_->control.source_supports_masks);
  const int32_t vocab_size = loom_serve_text_model_vocab_size(model_);
  ASSERT_EQ(vocab_size, 4);
  const size_t mask_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;
  std::vector<uint32_t> only_1(mask_words, 0u);
  only_1[0] = 1u << 1u;
  const int32_t token = 1;
  loom_runtime_execution_frontier_t frontier = {};

  // Prime row 0 with a real prediction so host-supplied verification
  // arguments satisfy all non-mask checks.
  const loom_serve_text_span_t seed_span = {0, 1, &token,
                                            LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &seed_span));
  ASSERT_FALSE(model_->rows[0]->transfer.progress[7]);
  const std::array<int32_t, 2> verify_tokens = {
      loom_serve_text_row_token(loom_serve_text_model_row(model_, 0)), 0};

  const loom_serve_text_state_flags_t saved_flags = model_->state.flags;
  const iree_host_size_t saved_draft = model_->draft_depth;
  model_->state.flags |= LOOM_SERVE_TEXT_STATE_FLAG_DRAFT;
  model_->draft_depth = 1;

  // A masked span cannot also request speculative PROPOSE outputs.
  const loom_serve_text_span_t propose_span = {
      0,
      1,
      &token,
      LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT | LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE,
      0,
      nullptr,
      only_1.data()};
  const uint32_t propose_limit = 2;
  iree_status_t propose_status = loom_serve_text_model_submit_epoch(
      model_, 1, &propose_span, &propose_limit, nullptr, nullptr, &frontier);

  // A masked span also cannot supply host verifier proposals (nonzero
  // output_limits[i] without PROPOSE).
  const loom_serve_text_span_t verify_span = {
      0,
      verify_tokens.size(),
      verify_tokens.data(),
      LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
      0,
      nullptr,
      only_1.data()};
  const uint32_t verify_limit = 2;
  iree_status_t verify_status = loom_serve_text_model_submit_epoch(
      model_, 1, &verify_span, &verify_limit, nullptr, nullptr, &frontier);

  // A continuation cannot attach a speculative proposal to a masked first span.
  const loom_serve_text_span_t first_span = {
      0, 1,       &token,       LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
      0, nullptr, only_1.data()};
  const uint32_t first_limits[1] = {0};
  const loom_serve_text_span_t cont_span = {
      0, 2, nullptr,
      LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT | LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE};
  const uint32_t cont_limits[1] = {3};
  const loom_serve_text_continuation_t continuation = {1, &cont_span,
                                                       cont_limits};
  iree_status_t cont_status = loom_serve_text_model_submit_epoch(
      model_, 1, &first_span, first_limits, &continuation, nullptr, &frontier);
  model_->state.flags = saved_flags;
  model_->draft_depth = saved_draft;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, propose_status);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, verify_status);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT, cont_status);
}

TEST_F(SourceEpochUploadTest,
       MaskedEpochIsolatedAndMatchedEnforceMasksAndSwapSlots) {
  ASSERT_TRUE(model_->control.source_supports_masks);
  const int32_t vocab_size = loom_serve_text_model_vocab_size(model_);
  ASSERT_EQ(vocab_size, 4);
  const size_t mask_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;
  std::vector<uint32_t> only_1(mask_words, 0u);
  std::vector<uint32_t> only_2(mask_words, 0u);
  only_1[0] = 1u << 1u;
  only_2[0] = 1u << 2u;

  for (auto mode : {LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED,
                    LOOM_SERVICE_TEXT_SCHEDULE_MATCHED}) {
    SCOPED_TRACE(mode);
    const loom_serve_text_epoch_options_t options = {
        .context_capacity = 96,
        .chunk_size = 4,
        .continuation_epochs = 1,
        .schedule_mode = mode,
        .token_capacity = 32,
        .span_capacity = 4,
    };
    const int32_t t0 = 0;
    const int32_t t1 = 1;
    const size_t r0 = mode == LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED ? 0u : 2u;
    const size_t r1 = r0 + 1u;
    Oracle oracle0;
    oracle0.Consume(t0);
    const loom_serve_text_epoch_row_t rows[2] = {
        {.input_tokens = &t0, .input_count = 1, .output_count = 1},
        {.input_tokens = &t1, .input_count = 1, .output_count = 1},
    };
    const loom_serve_packed_span_t scheduled[2] = {{r0, 1}, {r1, 1}};
    const loom_serve_packing_plan_t plan = {.span_count = 2, .token_count = 2};
    loom_serve_text_epoch_t epoch;
    IREE_ASSERT_OK(
        loom_serve_text_epoch_initialize(4, iree_allocator_system(), &epoch));
    loom_serve_text_continuation_t continuation;
    loom_serve_text_epoch_prepare(&options, rows, 4, &plan, scheduled, &epoch,
                                  &continuation);
    epoch.spans[1].token_mask = only_1.data();
    do {
      loom_runtime_execution_frontier_t ready;
      IREE_ASSERT_OK(loom_serve_text_epoch_submit(
          model_, mode, &epoch, &continuation, nullptr, &ready));
      IREE_ASSERT_OK(loom_runtime_execution_drain(model_->execution));
      IREE_ASSERT_OK(loom_serve_text_epoch_complete(model_, mode, &epoch));
    } while (epoch.cursor < epoch.count);
    EXPECT_EQ(epoch.results[0].tokens[0], oracle0.Predict());
    EXPECT_EQ(epoch.results[1].tokens[0], 1);
    loom_serve_text_epoch_deinitialize(&epoch);
  }

  // Consecutive packed epochs changing slot assignments cleanly reset slots.
  const int32_t tokens_a[3] = {0, 1, 2};
  const int32_t tokens_b[3] = {1, 2, 0};
  Oracle oracle_mid;
  oracle_mid.Consume(tokens_b[0]);
  oracle_mid.Consume(tokens_b[1]);
  const std::array<loom_serve_text_span_t, 3> epoch1 = {{
      {0, 1, &tokens_a[0], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       only_1.data()},
      {1, 1, &tokens_a[1], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       only_2.data()},
      {2, 1, &tokens_a[2], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       nullptr},
  }};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 3, epoch1.data()));
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 0)), 1);
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 1)), 2);

  const std::array<loom_serve_text_span_t, 3> epoch2 = {{
      {0, 1, &tokens_b[0], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       only_2.data()},
      {1, 1, &tokens_b[1], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       nullptr},
      {2, 1, &tokens_b[2], LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       only_1.data()},
  }};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 3, epoch2.data()));
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 0)), 2);
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 1)),
            oracle_mid.Predict());
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 2)), 1);
}

class LegacySourceEpochUploadTest : public SourceTextServiceTest {
 protected:
  bool NeedsStandaloneModel() const override { return false; }

  static void ReplaceAllOrFail(std::string* text, const std::string& from,
                               const std::string& to) {
    const size_t pos = text->find(from);
    ASSERT_NE(pos, std::string::npos) << from;
    text->replace(pos, from.size(), to);
  }
};

TEST_F(LegacySourceEpochUploadTest,
       Legacy14ArgSourceDisablesMasksAndRejectsMaskSpan) {
  std::ifstream input(directory_ + "/control.loom");
  ASSERT_TRUE(input.good());
  std::string legacy_source((std::istreambuf_iterator<char>(input)), {});
  ASSERT_NO_FATAL_FAILURE(ReplaceAllOrFail(&legacy_source,
                                           "func.def public @model_vocab_size(",
                                           "func.def @model_vocab_size("));
  ASSERT_NO_FATAL_FAILURE(
      ReplaceAllOrFail(&legacy_source, "func.def public @encode_epoch_masked(",
                       "func.def @encode_epoch_masked("));
  const auto legacy_control =
      iree::testing::MakeTempFilePath("legacy_epoch_control", ".loom");
  {
    std::ofstream output(legacy_control);
    output << legacy_source;
    output.close();
    ASSERT_TRUE(output.good());
  }

  auto options = ModelOptions();
  options.sources.control = iree_make_cstring_view(legacy_control.c_str());
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));

  EXPECT_FALSE(model_->control.source_supports_masks);
  EXPECT_EQ(loom_serve_text_model_vocab_size(model_), 0);
  EXPECT_TRUE(iree_vm_function_is_null(model_->control.encode_epoch_masked));
  EXPECT_EQ(model_->control.host.bytes[TEXT_HOST_MASK_SLOTS].data_length, 0u);
  EXPECT_EQ(model_->control.host.bytes[TEXT_HOST_MASKS].data_length, 0u);

  const int32_t token = 1;
  Oracle oracle;
  oracle.Consume(token);
  const loom_serve_text_span_t plain_span = {
      0, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &plain_span));
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 0)),
            oracle.Predict());

  const uint32_t mask_word = 1u;
  const loom_serve_text_span_t masked_span = {
      0, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr, &mask_word};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        loom_serve_text_model_epoch(model_, 1, &masked_span));

  // Non-packed schedule modes also fail closed on legacy packages.
  for (auto mode : {LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED,
                    LOOM_SERVICE_TEXT_SCHEDULE_MATCHED}) {
    loom_serve_text_epoch_t epoch;
    IREE_ASSERT_OK(
        loom_serve_text_epoch_initialize(2, iree_allocator_system(), &epoch));
    epoch.count = 1;
    epoch.cursor = 0;
    epoch.spans[0] = masked_span;
    loom_serve_text_continuation_t empty_cont = {};
    loom_runtime_execution_frontier_t frontier = {};
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_epoch_submit(model_, mode, &epoch, &empty_cont, nullptr,
                                     &frontier));
    loom_serve_text_epoch_deinitialize(&epoch);
  }
}

TEST_F(LegacySourceEpochUploadTest,
       PartialMaskedExportsOrUndersizedVocabFailModelLoad) {
  std::ifstream input(directory_ + "/control.loom");
  ASSERT_TRUE(input.good());
  const std::string base_source((std::istreambuf_iterator<char>(input)), {});

  for (const char* hide_target : {"func.def public @model_vocab_size(",
                                  "func.def public @encode_epoch_masked("}) {
    std::string patched = base_source;
    std::string replacement = hide_target;
    replacement.erase(replacement.find("public "), sizeof("public ") - 1);
    ASSERT_NO_FATAL_FAILURE(
        ReplaceAllOrFail(&patched, hide_target, replacement));
    const auto ctrl_path =
        iree::testing::MakeTempFilePath("partial_masked_control", ".loom");
    {
      std::ofstream out(ctrl_path);
      out << patched;
      out.close();
      ASSERT_TRUE(out.good());
    }
    auto options = ModelOptions();
    options.sources.control = iree_make_cstring_view(ctrl_path.c_str());
    loom_serve_text_model_t* rejected = nullptr;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                       host_allocator_, &rejected));
    EXPECT_EQ(rejected, nullptr);
  }

  // model_vocab_size = 2 while tokenizer.json has 4 entries must fail load.
  std::string small_vocab = base_source;
  ASSERT_NO_FATAL_FAILURE(ReplaceAllOrFail(&small_vocab,
                                           "%vocab = scalar.constant 4 : i32",
                                           "%vocab = scalar.constant 2 : i32"));
  const auto small_path =
      iree::testing::MakeTempFilePath("small_vocab_control", ".loom");
  {
    std::ofstream out(small_path);
    out << small_vocab;
    out.close();
    ASSERT_TRUE(out.good());
  }
  auto options = ModelOptions();
  options.sources.control = iree_make_cstring_view(small_path.c_str());
  loom_serve_text_model_t* rejected = nullptr;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_allocate(device_, storage_owner_, &options,
                                     host_allocator_, &rejected));
  EXPECT_EQ(rejected, nullptr);
}

TEST_F(LegacySourceEpochUploadTest, Int32MaxEmptyMaskSentinelIsolatedPerRow) {
  std::ifstream adv_in(directory_ + "/advance.loom");
  ASSERT_TRUE(adv_in.good());
  std::string adv_source((std::istreambuf_iterator<char>(adv_in)), {});
  ASSERT_NO_FATAL_FAILURE(
      ReplaceAllOrFail(&adv_source, "%none = scalar.constant -1 : i32",
                       "%none = scalar.constant 2147483647 : i32"));
  const auto adv_path =
      iree::testing::MakeTempFilePath("int32max_advance", ".loom");
  {
    std::ofstream out(adv_path);
    out << adv_source;
    out.close();
    ASSERT_TRUE(out.good());
  }
  auto options = ModelOptions();
  std::vector<iree_string_view_t> providers(
      options.sources.values, options.sources.values + options.sources.count);
  bool replaced = false;
  for (auto& p : providers) {
    if (iree_string_view_ends_with(p, IREE_SV("advance.loom"))) {
      p = iree_make_cstring_view(adv_path.c_str());
      replaced = true;
    }
  }
  ASSERT_TRUE(replaced);
  options.sources.values = providers.data();
  options.sources.count = providers.size();

  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));

  const int32_t token = 1;
  const uint32_t zero_mask = 0u;
  const loom_serve_text_span_t empty_span = {
      0, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr, &zero_mask};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        loom_serve_text_model_epoch(model_, 1, &empty_span));

  // When per-row results are requested (service path), only the masked row
  // receives a normalized -1 and no committed prediction; batchmates survive.
  Oracle peer_oracle;
  peer_oracle.Consume(token);
  const std::array<loom_serve_text_span_t, 2> mixed = {{
      {1, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       &zero_mask},
      {2, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
  }};
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(
      loom_serve_text_model_submit_epoch(model_, mixed.size(), mixed.data(),
                                         nullptr, nullptr, nullptr, &frontier));
  IREE_ASSERT_OK(loom_runtime_execution_drain(model_->execution));
  std::array<loom_serve_text_result_t, 2> results = {};
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, results.data()));
  EXPECT_EQ(results[0].tokens[0], -1);
  EXPECT_EQ(results[1].tokens[0], peer_oracle.Predict());
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 2)),
            peer_oracle.Predict());
}

TEST_F(LegacySourceEpochUploadTest,
       MaskedRowRejectsUnpermittedInRangeTokenFromKernel) {
  std::ifstream adv_in(directory_ + "/advance.loom");
  ASSERT_TRUE(adv_in.good());
  std::string adv_source((std::istreambuf_iterator<char>(adv_in)), {});
  ASSERT_NO_FATAL_FAILURE(ReplaceAllOrFail(
      &adv_source,
      "view.store %selected_token, %result[%span] : i32, view<[%spans]xi32>",
      "view.store %prediction, %result[%span] : i32, view<[%spans]xi32>"));
  const auto adv_path =
      iree::testing::MakeTempFilePath("unmasked_select_advance", ".loom");
  {
    std::ofstream out(adv_path);
    out << adv_source;
    out.close();
    ASSERT_TRUE(out.good());
  }
  auto options = ModelOptions();
  std::vector<iree_string_view_t> providers(
      options.sources.values, options.sources.values + options.sources.count);
  bool replaced = false;
  for (auto& p : providers) {
    if (iree_string_view_ends_with(p, IREE_SV("advance.loom"))) {
      p = iree_make_cstring_view(adv_path.c_str());
      replaced = true;
    }
  }
  ASSERT_TRUE(replaced);
  options.sources.values = providers.data();
  options.sources.count = providers.size();

  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));

  const int32_t token = 1;
  Oracle oracle;
  oracle.Consume(token);
  const uint32_t forbidden_pred = static_cast<uint32_t>(oracle.Predict());
  ASSERT_LT(forbidden_pred, 4u);
  const uint32_t disallow_pred_mask = 1u << ((forbidden_pred + 1u) % 4u);

  const loom_serve_text_span_t bad_span = {0,
                                           1,
                                           &token,
                                           LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT,
                                           0,
                                           nullptr,
                                           &disallow_pred_mask};
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        loom_serve_text_model_epoch(model_, 1, &bad_span));

  // Service path isolates the bit-check failure to the violating row.
  Oracle peer_oracle;
  peer_oracle.Consume(token);
  const std::array<loom_serve_text_span_t, 2> mixed = {{
      {1, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       &disallow_pred_mask},
      {2, 1, &token, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
  }};
  loom_runtime_execution_frontier_t frontier = {};
  IREE_ASSERT_OK(
      loom_serve_text_model_submit_epoch(model_, mixed.size(), mixed.data(),
                                         nullptr, nullptr, nullptr, &frontier));
  IREE_ASSERT_OK(loom_runtime_execution_drain(model_->execution));
  std::array<loom_serve_text_result_t, 2> results = {};
  IREE_ASSERT_OK(loom_serve_text_model_complete_epoch(model_, results.data()));
  EXPECT_EQ(results[0].tokens[0], -1);
  EXPECT_FALSE(model_->rows[1]->has_prediction);
  EXPECT_EQ(results[1].tokens[0], peer_oracle.Predict());
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 2)),
            peer_oracle.Predict());
}

TEST_F(LegacySourceEpochUploadTest,
       EmptyMaskSentinelFailsOnlyAffectedStreamInSharedServiceBatch) {
  std::ifstream adv_in(directory_ + "/advance.loom");
  ASSERT_TRUE(adv_in.good());
  std::string adv_source((std::istreambuf_iterator<char>(adv_in)), {});
  ASSERT_NO_FATAL_FAILURE(ReplaceAllOrFail(
      &adv_source,
      "view.store %selected_token, %result[%span] : i32, view<[%spans]xi32>",
      "%neg1_i32 = scalar.constant -1 : i32\n"
      "      %is_row0 = scalar.cmpi eq, %row32, %c0_i32 : i32\n"
      "      %published = scf.select %is_row0, %neg1_i32, %selected_token : "
      "i32\n"
      "      view.store %published, %result[%span] : i32, view<[%spans]xi32>"));
  const auto adv_path = iree::testing::MakeTempFilePath(
      "service_batch_sentinel_advance", ".loom");
  {
    std::ofstream out(adv_path);
    out << adv_source;
    out.close();
    ASSERT_TRUE(out.good());
  }
  auto options = ModelOptions();
  std::vector<iree_string_view_t> providers(
      options.sources.values, options.sources.values + options.sources.count);
  bool replaced = false;
  for (auto& p : providers) {
    if (iree_string_view_ends_with(p, IREE_SV("advance.loom"))) {
      p = iree_make_cstring_view(adv_path.c_str());
      replaced = true;
    }
  }
  ASSERT_TRUE(replaced);
  options.sources.values = providers.data();
  options.sources.count = providers.size();

  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));

  const auto service_options = ServiceOptions();
  loom_serve_text_service_t* service = nullptr;
  IREE_ASSERT_OK(loom_serve_text_service_allocate(
      model_, &service_options, nullptr, host_allocator_, &service));
  const auto interface = loom_serve_text_service_interface(service);
  Observe(interface);

  auto open_stream = [&](loom_serve_text_stream_t** out_stream) {
    loom_serve_text_request_t req = {};
    iree_string_builder_initialize(host_allocator_, &req.body);
    IREE_ASSERT_OK(iree_string_builder_append_cstring(
        &req.body,
        R"({"model":"fixture-text","stream":false,"max_tokens":3,"messages":[{"role":"user","content":"b"}]})"));
    iree_status_t st =
        loom_serve_text_service_try_open(service, &req, out_stream);
    iree_string_builder_deinitialize(&req.body);
    IREE_ASSERT_OK(st);
    ASSERT_NE(*out_stream, nullptr);
  };

  loom_serve_text_stream_t* raw0 = nullptr;
  loom_serve_text_stream_t* raw1 = nullptr;
  ASSERT_NO_FATAL_FAILURE(open_stream(&raw0));
  ASSERT_NO_FATAL_FAILURE(open_stream(&raw1));
  const std::unique_ptr<loom_serve_text_stream_t,
                        decltype(&loom_serve_text_stream_close)>
      stream0(raw0, loom_serve_text_stream_close);
  const std::unique_ptr<loom_serve_text_stream_t,
                        decltype(&loom_serve_text_stream_close)>
      stream1(raw1, loom_serve_text_stream_close);

  ASSERT_NO_FATAL_FAILURE(AdvanceUntil(interface, [&] {
    for (loom_serve_text_stream_t* s : {stream0.get(), stream1.get()}) {
      if (loom_serve_text_stream_peek(s)) {
        loom_serve_text_stream_consume(s);
      }
    }
    return loom_serve_text_stream_is_complete(stream0.get()) &&
           loom_serve_text_stream_is_complete(stream1.get()) &&
           !interface.runtime.vtable->is_pending(interface.runtime.self) &&
           !interface.runtime.vtable->is_active(interface.runtime.self) &&
           !interface.snapshot(interface.runtime.self).queued_requests;
  }));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        loom_serve_text_stream_status(stream0.get()));
  EXPECT_EQ(loom_serve_text_stream_result(stream0.get()), nullptr);

  IREE_ASSERT_OK(loom_serve_text_stream_status(stream1.get()));
  const auto* res1 = loom_serve_text_stream_result(stream1.get());
  ASSERT_NE(res1, nullptr);
  EXPECT_EQ(std::string(res1->content.data, res1->content.size),
            Oracle::Complete("b", 3));

  interface.runtime.vtable->set_observer(interface.runtime.self, {});
  loom_serve_text_service_free(service, IREE_STATUS_OK);
}

TEST_F(LegacySourceEpochUploadTest,
       MixedVerifiedEpochSelectsMaskedCoTenantAndRejectsCombinedStops) {
  auto options = ModelOptions();
  options.draft_depth = 2;
  IREE_ASSERT_OK(loom_serve_text_model_allocate(
      device_, storage_owner_, &options, host_allocator_, &model_));
  ASSERT_TRUE(model_->control.source_supports_masks);
  ASSERT_GT(loom_serve_text_model_verification_stop_capacity(model_), 0u);

  const int32_t vocab_size = loom_serve_text_model_vocab_size(model_);
  ASSERT_EQ(vocab_size, 4);
  const size_t mask_words = (static_cast<size_t>(vocab_size) + 31u) / 32u;

  const int32_t seed_token = Oracle::Id('b');
  const loom_serve_text_span_t seed_span = {0, 1, &seed_token,
                                            LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT};
  IREE_ASSERT_OK(loom_serve_text_model_epoch(model_, 1, &seed_span));
  const int32_t anchor0 =
      loom_serve_text_row_token(loom_serve_text_model_row(model_, 0));
  const size_t pos0_before =
      loom_serve_text_row_position(loom_serve_text_model_row(model_, 0));

  const int32_t row0_tokens[3] = {anchor0, Oracle::Id('a'), Oracle::Id('x')};
  const int32_t row1_input = Oracle::Id('a');
  Oracle row1_oracle;
  row1_oracle.Consume(row1_input);
  const int32_t row1_unmasked = row1_oracle.Predict();
  const int32_t row1_forced = (row1_unmasked + 1) % 3;
  std::vector<uint32_t> only_forced(mask_words, 0u);
  only_forced[0] = 1u << static_cast<uint32_t>(row1_forced);

  const std::array<loom_serve_text_span_t, 2> mixed_spans = {{
      {0, 3, row0_tokens, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT},
      {1, 1, &row1_input, LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT, 0, nullptr,
       only_forced.data()},
  }};
  const std::array<uint32_t, 2> limits = {{3u, 0u}};

  std::array<loom_serve_text_verification_stops_t, 2> stops = {};
  stops[0] = {1, {Oracle::Id('x')}};
  std::array<loom_serve_text_result_t, 2> results = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      loom_serve_text_model_verify_with_verification_stops(
          model_, mixed_spans.size(), mixed_spans.data(), limits.data(),
          stops.data(), nullptr, results.data()));
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 0)),
            pos0_before);
  EXPECT_EQ(loom_serve_text_row_position(loom_serve_text_model_row(model_, 1)),
            0u);

  IREE_ASSERT_OK(loom_serve_text_model_verify(model_, mixed_spans.size(),
                                              mixed_spans.data(), limits.data(),
                                              nullptr, results.data()));
  EXPECT_EQ(results[0].verification_count, 1u);
  EXPECT_GE(results[0].output_count, 1u);
  EXPECT_EQ(results[1].known_count, 1u);
  EXPECT_EQ(results[1].output_count, 1u);
  EXPECT_EQ(results[1].tokens[0], row1_forced);
  EXPECT_EQ(loom_serve_text_row_token(loom_serve_text_model_row(model_, 1)),
            row1_forced);
}

}  // namespace
