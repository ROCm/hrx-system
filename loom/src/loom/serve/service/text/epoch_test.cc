// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/epoch.h"

#include <vector>

#include "iree/testing/gtest.h"

namespace {

constexpr auto kSelect = LOOM_SERVICE_TEXT_SPAN_FLAG_SELECT;
constexpr auto kPropose = LOOM_SERVICE_TEXT_SPAN_FLAG_PROPOSE;

class Epoch : public loom_serve_text_epoch_t {
 public:
  explicit Epoch(iree_host_size_t capacity) {
    IREE_CHECK_OK(loom_serve_text_epoch_initialize(
        capacity, iree_allocator_system(), this));
  }
  ~Epoch() { loom_serve_text_epoch_deinitialize(this); }
  Epoch(const Epoch&) = delete;
  Epoch& operator=(const Epoch&) = delete;
};

TEST(TextEpochTest, KnownInputsAndDecodePreserveRowIdentityAndPhase) {
  const loom_serve_text_epoch_options_t options = {
      .context_capacity = 96,
      .chunk_size = 8,
      .continuation_epochs = 1,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  const int32_t tokens[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
  const loom_serve_text_media_input_t media = {};
  loom_serve_text_epoch_row_t rows[3] = {};
  rows[0] = {
      .input_tokens = tokens,
      .input_count = 10,
      .input_offset = 37,
      .media = &media,
      .output_count = 7,
      .position = 5,
  };
  rows[1] = {.output_count = 1, .position = 94, .token = 42};
  rows[2] = {
      .input_tokens = tokens + 9,
      .input_count = 1,
      .output_count = 2,
      .position = 3,
  };
  const loom_serve_packed_span_t scheduled[] = {{7, 6}, {2, 1}, {11, 1}};
  const loom_serve_packing_plan_t plan = {
      .span_count = 3,
      .token_count = 8,
      .next_row = 8,
      .next_span = 1,
  };
  Epoch epoch(IREE_ARRAYSIZE(scheduled));
  loom_serve_text_continuation_t continuation;
  loom_serve_text_epoch_prepare(&options, rows, 12, &plan, scheduled, &epoch,
                                &continuation);
  EXPECT_EQ(epoch.count, 3);
  EXPECT_EQ(epoch.input_count, 8);
  EXPECT_EQ(epoch.device_epochs, 1);
  EXPECT_EQ(epoch.continuation_token_count, 0);
  EXPECT_EQ(epoch.proposal_count, 0);
  EXPECT_EQ(continuation.span_count, 0);
  EXPECT_EQ(epoch.spans[0].row_index, 7);
  EXPECT_EQ(epoch.spans[0].token_ids, tokens);
  EXPECT_EQ(epoch.spans[0].flags, 0);
  EXPECT_EQ(epoch.spans[0].input_offset, 37u);
  EXPECT_EQ(epoch.spans[0].media, &media);
  EXPECT_EQ(epoch.positions[0], 5);
  EXPECT_TRUE(epoch.prefill[0]);
  EXPECT_EQ(epoch.spans[1].row_index, 2);
  EXPECT_EQ(epoch.spans[1].token_ids, &epoch.decode_tokens[1]);
  EXPECT_EQ(*epoch.spans[1].token_ids, 42);
  EXPECT_EQ(epoch.spans[1].flags, kSelect);
  EXPECT_EQ(epoch.spans[1].input_offset, 0u);
  EXPECT_EQ(epoch.spans[1].media, nullptr);
  EXPECT_FALSE(epoch.prefill[1]);
  EXPECT_EQ(epoch.spans[2].row_index, 11);
  EXPECT_EQ(epoch.spans[2].token_ids, tokens + 9);
  EXPECT_EQ(epoch.spans[2].flags, kSelect);
  EXPECT_TRUE(epoch.prefill[2]);
}

TEST(TextEpochTest, ContinuationMixesPromptTailsAndBoundedVerifiers) {
  loom_serve_text_epoch_options_t options = {
      .context_capacity = 64,
      .chunk_size = 8,
      .continuation_epochs = 2,
      .draft_depth = 3,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  const int32_t tokens[] = {10, 11, 12, 13};
  const loom_serve_text_media_input_t media = {};
  loom_serve_text_epoch_row_t rows[4] = {};
  rows[0] = {
      .input_tokens = tokens,
      .input_count = 4,
      .input_offset = 30,
      .media = &media,
      .output_count = 9,
      .position = 10,
  };
  rows[1] = {.output_count = 9, .position = 8, .token = 20};
  rows[2] = {
      .input_tokens = tokens,
      .input_count = 1,
      .output_count = 3,
      .position = 20,
  };
  rows[3] = {.output_count = 1, .position = 40, .token = 21};
  // Only participant snapshots are present; resident IDs are not array indices.
  const loom_serve_packed_span_t scheduled[] = {
      {5, 2}, {3, 4}, {9, 1}, {12, 1}};
  const loom_serve_packing_plan_t plan = {
      .span_count = 4,
      .token_count = 8,
      .next_row = 6,
      .next_span = 1,
  };
  Epoch epoch(IREE_ARRAYSIZE(scheduled));
  loom_serve_text_continuation_t next;
  loom_serve_text_epoch_prepare(&options, rows, 13, &plan, scheduled, &epoch,
                                &next);
  EXPECT_EQ(epoch.device_epochs, 2);
  EXPECT_EQ(epoch.continuation_token_count, 10);
  EXPECT_EQ(epoch.input_count, 8);
  EXPECT_EQ(epoch.proposal_count, 1);
  EXPECT_EQ(epoch.continued_prefill_count, 2);
  EXPECT_EQ(epoch.output_limits[1], 8);
  EXPECT_EQ(epoch.spans[1].flags, kSelect | kPropose);
  EXPECT_EQ(epoch.spans[2].flags, kSelect);
  EXPECT_EQ(epoch.spans[0].input_offset, 30u);
  EXPECT_EQ(epoch.spans[0].media, &media);
  ASSERT_EQ(next.span_count, 3);
  EXPECT_EQ(next.spans, epoch.planning.spans);
  EXPECT_EQ(next.output_limits, epoch.planning.output_limits);
  EXPECT_EQ(next.spans[0].row_index, 3);
  EXPECT_EQ(next.spans[0].token_ids, nullptr);
  EXPECT_EQ(next.spans[0].token_count, 4);
  EXPECT_EQ(next.spans[0].flags, kSelect | kPropose);
  EXPECT_EQ(next.spans[0].input_offset, 0u);
  EXPECT_EQ(next.spans[0].media, nullptr);
  EXPECT_EQ(next.output_limits[0], 8);
  EXPECT_EQ(next.spans[1].row_index, 9);
  EXPECT_EQ(next.spans[1].token_ids, nullptr);
  EXPECT_EQ(next.spans[1].token_count, 4);
  EXPECT_EQ(next.output_limits[1], 3);
  EXPECT_EQ(next.spans[2].row_index, 5);
  EXPECT_EQ(next.spans[2].token_ids, tokens + 2);
  EXPECT_EQ(next.spans[2].token_count, 2);
  EXPECT_EQ(next.spans[2].flags, kSelect);
  EXPECT_EQ(next.spans[2].input_offset, 32u);
  EXPECT_EQ(next.spans[2].media, &media);
  EXPECT_EQ(next.output_limits[2], 0);

  options.packing_mode = LOOM_SERVICE_TEXT_PACKING_SEPARATE;
  loom_serve_text_epoch_prepare(&options, rows, 13, &plan, scheduled, &epoch,
                                &next);
  ASSERT_EQ(next.span_count, 2);
  EXPECT_EQ(next.spans[0].row_index, 3);
  EXPECT_EQ(next.spans[1].row_index, 9);
  EXPECT_EQ(epoch.continued_prefill_count, 0);
}

TEST(TextEpochTest, NoContinuationReducesCreditToOneVerifier) {
  const loom_serve_text_epoch_options_t options = {
      .context_capacity = 64,
      .chunk_size = 8,
      .continuation_epochs = 2,
      .draft_depth = 3,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  loom_serve_text_epoch_row_t rows[] = {
      {.output_count = 9, .position = 60, .token = 21},
      {.output_count = 1, .position = 10, .token = 22}};
  const loom_serve_packed_span_t scheduled[] = {{4, 4}, {7, 1}};
  const loom_serve_packing_plan_t plan = {
      .span_count = 2,
      .token_count = 5,
      .next_row = 5,
      .next_span = 1,
  };
  Epoch epoch(IREE_ARRAYSIZE(scheduled));
  loom_serve_text_continuation_t continuation;
  loom_serve_text_epoch_prepare(&options, rows, 8, &plan, scheduled, &epoch,
                                &continuation);
  EXPECT_EQ(epoch.device_epochs, 1);
  EXPECT_EQ(epoch.continuation_token_count, 0);
  EXPECT_EQ(epoch.output_limits[0], 4);
  EXPECT_EQ(epoch.output_limits[1], 0);
  EXPECT_EQ(continuation.span_count, 0);
}

TEST(TextEpochTest, PublishesTheFirstTokenWhenOnlyOneRequestIsReady) {
  const int32_t tokens[14] = {};
  const loom_serve_text_epoch_row_t rows[] = {{
      .input_tokens = tokens,
      .input_count = IREE_ARRAYSIZE(tokens),
      .output_count = 9,
  }};
  const loom_serve_ready_span_t ready[] = {{IREE_ARRAYSIZE(tokens), 1}, {4, 4}};
  for (iree_host_size_t residents : {1u, 2u}) {
    for (iree_host_size_t chunk : {8u, 16u}) {
      SCOPED_TRACE(residents);
      SCOPED_TRACE(chunk);
      const loom_serve_text_epoch_options_t options = {
          .context_capacity = 64,
          .chunk_size = chunk,
          .continuation_epochs = 2,
          .draft_depth = 3,
          .token_capacity = 16,
          .span_capacity = 1,
      };
      loom_serve_packed_span_t scheduled[1];
      const auto plan = loom_serve_pack_spans(
          residents, ready, options.token_capacity, 1, chunk, 0, scheduled);
      Epoch epoch(IREE_ARRAYSIZE(scheduled));
      loom_serve_text_continuation_t next;
      loom_serve_text_epoch_prepare(&options, rows, residents, &plan, scheduled,
                                    &epoch, &next);
      const bool finished = chunk >= IREE_ARRAYSIZE(tokens);
      const bool publish_now = finished && residents == 1;
      EXPECT_EQ(epoch.device_epochs, publish_now ? 1 : 2);
      EXPECT_EQ(epoch.continuation_token_count,
                publish_now ? 0u : (finished ? 4u : 6u));
      EXPECT_EQ(next.span_count, publish_now ? 0u : 1u);
    }
  }
}

TEST(TextEpochTest, IsolatedStagesScheduleOnlyTheFirstInput) {
  for (auto mode : {LOOM_SERVICE_TEXT_SCHEDULE_ISOLATED,
                    LOOM_SERVICE_TEXT_SCHEDULE_MATCHED}) {
    const loom_serve_text_epoch_options_t options = {
        .context_capacity = 64,
        .chunk_size = 8,
        .continuation_epochs = 1,
        .schedule_mode = mode,
        .token_capacity = 16,
        .span_capacity = 4,
    };
    const loom_serve_text_epoch_row_t rows[] = {
        {.output_count = 9, .position = 3, .token = 21}};
    const loom_serve_packed_span_t scheduled[] = {{0, 1}};
    const loom_serve_packing_plan_t plan = {.span_count = 1, .token_count = 1};
    Epoch epoch(IREE_ARRAYSIZE(scheduled));
    loom_serve_text_continuation_t next;
    loom_serve_text_epoch_prepare(&options, rows, 1, &plan, scheduled, &epoch,
                                  &next);
    EXPECT_EQ(epoch.device_epochs, 1);
    EXPECT_EQ(epoch.input_count, 1);
    EXPECT_EQ(epoch.continuation_token_count, 0);
  }
}

TEST(TextEpochTest, CohortCapacityIsIndependentOfResidentIdentity) {
  const int32_t tokens[10] = {};
  for (iree_host_size_t depth = 1; depth < LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS;
       ++depth) {
    for (iree_host_size_t count :
         {1u, 2u, 3u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 100u, 129u}) {
      Epoch epoch(count);
      for (iree_host_size_t epochs : {1u, 2u}) {
        SCOPED_TRACE(count);
        SCOPED_TRACE(epochs);
        const loom_serve_text_epoch_options_t options = {
            .context_capacity = 4096,
            .chunk_size = 8,
            .continuation_epochs = epochs,
            .draft_depth = depth,
            .token_capacity = count * LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS,
            .span_capacity = count,
        };
        std::vector<loom_serve_text_epoch_row_t> rows(count);
        std::vector<loom_serve_packed_span_t> scheduled(count);
        loom_serve_packing_plan_t plan = {
            .span_count = count,
            .next_span = count > 1 ? 1u : 0u,
        };
        for (iree_host_size_t i = 0; i < count; ++i) {
          const iree_host_size_t row = 1000000 - i * 13;
          rows[i] = {
              .input_tokens = i % 2 ? nullptr : tokens,
              .input_count = i % 2 ? 0u : 10u,
              .output_count = 3 + i,
              .position = i,
              .token = static_cast<int32_t>(i),
          };
          scheduled[i] = {row, i % 2 ? depth + 1 : 2u};
          plan.token_count += scheduled[i].token_count;
        }
        loom_serve_text_continuation_t next;
        loom_serve_text_epoch_prepare(&options, rows.data(), 1000001, &plan,
                                      scheduled.data(), &epoch, &next);
        EXPECT_EQ(epoch.count, count);
        for (iree_host_size_t i = 0; i < count; ++i) {
          EXPECT_EQ(epoch.spans[i].row_index, scheduled[i].row_index);
          EXPECT_EQ(epoch.positions[i], i);
          EXPECT_EQ(epoch.prefill[i], i % 2 == 0);
          EXPECT_LE(epoch.output_limits[i], rows[i].output_count);
          EXPECT_LE(epoch.output_limits[i],
                    LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
          EXPECT_EQ(epoch.results[i].output_count, 0);
          if (i % 2) {
            EXPECT_EQ(epoch.spans[i].token_ids, &epoch.decode_tokens[i]);
            EXPECT_EQ(*epoch.spans[i].token_ids, i);
          } else {
            EXPECT_EQ(epoch.spans[i].token_ids, tokens);
          }
        }
        iree_host_size_t continued_tokens = 0;
        for (iree_host_size_t i = 0; i < next.span_count; ++i) {
          const auto& span = next.spans[i];
          const iree_host_size_t first = (1000000 - span.row_index) / 13;
          ASSERT_LT(first, count);
          EXPECT_EQ(span.row_index, scheduled[first].row_index);
          EXPECT_LE(next.output_limits[i], rows[first].output_count);
          EXPECT_LE(next.output_limits[i], LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
          continued_tokens += span.token_count;
        }
        EXPECT_LE(continued_tokens, options.token_capacity);
        EXPECT_EQ(epoch.device_epochs, next.span_count ? 2 : 1);
        EXPECT_EQ(epoch.continuation_token_count, continued_tokens);
      }
    }
  }
}

TEST(TextEpochTest, DraftWidthControlsContinuationCreditAndContextFrontier) {
  for (iree_host_size_t depth = 1; depth < LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS;
       ++depth) {
    const iree_host_size_t width = depth + 1;
    const loom_serve_text_epoch_options_t options = {
        .context_capacity = 64,
        .chunk_size = 8,
        .continuation_epochs = 2,
        .draft_depth = depth,
        .token_capacity = 128,
        .span_capacity = 16,
    };
    loom_serve_text_epoch_row_t rows[] = {
        {.output_count = 2 * width, .position = 64 - width - 1, .token = 21}};
    const loom_serve_packed_span_t scheduled[] = {{0, width}};
    const loom_serve_packing_plan_t plan = {
        .span_count = 1,
        .token_count = width,
    };
    Epoch epoch(IREE_ARRAYSIZE(scheduled));
    loom_serve_text_continuation_t next;
    loom_serve_text_epoch_prepare(&options, rows, 1, &plan, scheduled, &epoch,
                                  &next);
    EXPECT_EQ(epoch.spans[0].flags, kSelect | kPropose);
    const auto credit =
        iree_min(2 * width, LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS);
    EXPECT_EQ(epoch.output_limits[0], credit);
    ASSERT_EQ(next.span_count, 1);
    EXPECT_EQ(next.spans[0].token_count, width);
    EXPECT_EQ(next.output_limits[0], credit);
    ++rows[0].position;
    loom_serve_text_epoch_prepare(&options, rows, 1, &plan, scheduled, &epoch,
                                  &next);
    EXPECT_EQ(epoch.output_limits[0], width);
    EXPECT_EQ(next.span_count, 0);
  }
}

TEST(TextEpochTest, ContinuationLeavesFinalOutputToOrdinaryDecode) {
  const int32_t input[] = {20, 21, 22};
  for (iree_host_size_t depth = 1; depth < LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS;
       ++depth) {
    SCOPED_TRACE(depth);
    const iree_host_size_t width = depth + 1;
    const loom_serve_text_epoch_options_t options = {
        .context_capacity = 256,
        .chunk_size = 8,
        .continuation_epochs = 2,
        .draft_depth = depth,
        .token_capacity = 16,
        .span_capacity = 1,
    };
    for (bool known : {false, true}) {
      SCOPED_TRACE(known);
      for (iree_host_size_t credit = 2; credit <= 2 * width; ++credit) {
        SCOPED_TRACE(credit);
        loom_serve_text_epoch_row_t rows[] = {{
            .input_tokens = known ? input : nullptr,
            .input_count = known ? IREE_ARRAYSIZE(input) : 0,
            .output_count = credit,
            .position = 60,
            .token = 21,
        }};
        const loom_serve_packed_span_t scheduled[] = {
            {0, known ? IREE_ARRAYSIZE(input) : width}};
        const loom_serve_packing_plan_t plan = {
            .span_count = 1,
            .token_count = scheduled[0].token_count,
        };
        Epoch epoch(IREE_ARRAYSIZE(scheduled));
        loom_serve_text_continuation_t next;
        loom_serve_text_epoch_prepare(&options, rows, 1, &plan, scheduled,
                                      &epoch, &next);
        const bool continues = !known && credit >= 3;
        EXPECT_EQ(epoch.device_epochs, continues ? 2 : 1);
        ASSERT_EQ(next.span_count, continues ? 1 : 0);
        EXPECT_EQ(
            epoch.output_limits[0],
            known ? 0u : iree_min(credit, LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS));
        if (continues) {
          EXPECT_EQ(next.spans[0].token_count, width);
          EXPECT_EQ(next.output_limits[0],
                    iree_min(LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS,
                             iree_min(credit, known ? width + 1 : 2 * width)));
        }
      }
    }
  }
}

TEST(TextEpochTest, ContinuationPreservesActualExpansionPriority) {
  const loom_serve_text_epoch_options_t options = {
      .context_capacity = 64,
      .chunk_size = 8,
      .continuation_epochs = 2,
      .draft_depth = 3,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  const loom_serve_ready_span_t ready[] = {{4, 4}, {4, 4}, {20, 1}, {20, 1}};
  loom_serve_packed_span_t scheduled[4];
  const auto plan = loom_serve_pack_spans(4, ready, 16, 4, 8, 0, scheduled);
  ASSERT_EQ(plan.span_count, 4);
  EXPECT_EQ(plan.next_row, 3);
  EXPECT_EQ(plan.next_span, 3);
  EXPECT_FALSE(plan.deferred);
  const int32_t tokens[20] = {};
  loom_serve_text_epoch_row_t rows[4] = {};
  for (size_t i = 0; i < plan.span_count; ++i) {
    const bool prefill = scheduled[i].row_index >= 2;
    rows[i] = {
        .input_tokens = prefill ? tokens : nullptr,
        .input_count = prefill ? 20u : 0u,
        .output_count = 16,
    };
  }
  ASSERT_EQ(scheduled[2].token_count, 7);
  ASSERT_EQ(scheduled[3].token_count, 1);
  Epoch epoch(4);
  loom_serve_text_continuation_t next;
  EXPECT_EQ(loom_serve_text_epoch_prepare(&options, rows, 4, &plan, scheduled,
                                          &epoch, &next),
            0);
  ASSERT_EQ(next.span_count, 4);
  size_t second[4] = {};
  for (size_t i = 0; i < next.span_count; ++i) {
    second[next.spans[i].row_index] = next.spans[i].token_count;
  }
  EXPECT_EQ(second[0], 4);
  EXPECT_EQ(second[1], 4);
  EXPECT_EQ(second[2], 1);
  EXPECT_EQ(second[3], 7);
}

TEST(TextEpochTest, CompactContinuationMatchesResidentDomainRotation) {
  // Compare compact continuation planning with the same leased work in the
  // full resident domain. The latter preserves idle gaps without ordinal
  // translation. The layouts cover idle rows, verifiers, finishing prompt
  // tails, and long prompts; some verifiers reach their context boundary.
  Epoch epoch(5);
  const int32_t tokens[64] = {};
  for (size_t width : {2u, 4u, 8u}) {
    for (uint32_t layout = 0; layout < 1024; ++layout) {
      const loom_serve_ready_span_t states[] = {
          {0, 0}, {width, width}, {1, 1}, {64, 1}};
      for (size_t start = 0; start < 5; ++start) {
        for (bool pressured : {false, true}) {
          for (auto mode : {LOOM_SERVICE_TEXT_PACKING_MIXED,
                            LOOM_SERVICE_TEXT_PACKING_SEPARATE}) {
            SCOPED_TRACE(::testing::Message()
                         << width << "/" << layout << "/" << start << "/"
                         << pressured << "/" << mode);
            loom_serve_ready_span_t ready[5];
            for (size_t row = 0; row < 5; ++row) {
              ready[row] = states[(layout >> (row * 2)) & 3];
            }
            auto separate = [](auto* values, size_t cursor) {
              for (size_t i = 0; i < 5; ++i) {
                const auto minimum = values[(cursor + i) % 5].minimum_count;
                if (!minimum) {
                  continue;
                }
                for (size_t row = 0; row < 5; ++row) {
                  if (values[row].minimum_count != minimum) {
                    values[row] = {};
                  }
                }
                break;
              }
            };
            if (mode == LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
              separate(ready, start);
            }
            size_t minima = 0;
            for (auto value : ready) {
              minima += value.minimum_count;
            }
            const size_t token_capacity = pressured ? width + 1 : minima + 4;
            const size_t span_capacity = pressured ? 2u : 5u;
            loom_serve_packed_span_t scheduled[5];
            const auto plan = loom_serve_pack_spans(
                5, ready, token_capacity, span_capacity, 64, start, scheduled);
            if (!plan.span_count) {
              continue;
            }
            // Independent expected rotation from this test's original
            // readiness, not the newly retained producer metadata.
            size_t rotation_row = scheduled[0].row_index;
            for (size_t i = 0; i < plan.span_count; ++i) {
              if (scheduled[i].token_count >
                  ready[scheduled[i].row_index].minimum_count) {
                rotation_row = scheduled[i].row_index;
                break;
              }
            }
            const size_t continuation_start = (rotation_row + 1) % 5;
            loom_serve_text_epoch_row_t rows[5] = {};
            loom_serve_ready_span_t following[5] = {};
            for (size_t i = 0; i < plan.span_count; ++i) {
              const auto span = scheduled[i];
              const auto kind = (layout >> (span.row_index * 2)) & 3;
              const bool prefill = kind >= 2;
              const size_t position =
                  kind == 1 && !(span.row_index % 2) ? 128 - width : 0;
              rows[i] = {
                  .input_tokens = prefill ? tokens : nullptr,
                  .input_count =
                      prefill ? ready[span.row_index].token_count : 0,
                  .output_count = kind == 2 ? 2u : 16u,
                  .position = position,
              };
              if (kind == 3) {
                following[span.row_index] = {64 - span.token_count, 1};
              } else if (kind == 1 && !position) {
                following[span.row_index] = {width, width};
              }
            }
            if (mode == LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
              separate(following, continuation_start);
            }
            loom_serve_packed_span_t expected[5];
            const auto reference = loom_serve_pack_spans(
                5, following, token_capacity, span_capacity, 64,
                continuation_start, expected);
            const loom_serve_text_epoch_options_t options = {
                .context_capacity = 128,
                .chunk_size = 64,
                .continuation_epochs = 2,
                .draft_depth = width - 1,
                .packing_mode = mode,
                .token_capacity = token_capacity,
                .span_capacity = span_capacity,
            };
            loom_serve_text_continuation_t next;
            const auto cursor = loom_serve_text_epoch_prepare(
                &options, rows, 5, &plan, scheduled, &epoch, &next);
            ASSERT_EQ(next.span_count, reference.span_count);
            EXPECT_EQ(cursor, plan.deferred || !reference.span_count
                                  ? plan.next_row
                                  : reference.next_row);
            EXPECT_EQ(epoch.input_count, plan.token_count);
            EXPECT_EQ(epoch.device_epochs, next.span_count ? 2 : 1);
            for (size_t i = 0; i < next.span_count; ++i) {
              EXPECT_EQ(next.spans[i].row_index, expected[i].row_index);
              EXPECT_EQ(next.spans[i].token_count, expected[i].token_count);
              const size_t row = expected[i].row_index;
              const bool proposes = following[row].minimum_count > 1;
              EXPECT_EQ(next.spans[i].flags & kPropose,
                        proposes ? kPropose : 0);
              EXPECT_LE(next.output_limits[i], 16);
            }
          }
        }
      }
    }
  }
}

TEST(TextEpochTest, PublicationAdmissionPreservesWideAndBoundsEveryLimit) {
  constexpr iree_host_size_t kRowCount = 4;
  const int32_t tokens[16] = {};
  Epoch expected_epoch(kRowCount);
  Epoch actual_epoch(kRowCount);
  bool saw_reduced_interval = false;
  bool saw_wide_only_phase_transition = false;
  for (iree_host_size_t width : {2u, 4u}) {
    const loom_serve_ready_span_t states[] = {
        {0, 0}, {width, width}, {1, 1}, {9, 1}};
    for (iree_host_size_t continuation_epochs : {1u, 2u}) {
      for (uint32_t layout = 0; layout < 256; ++layout) {
        for (iree_host_size_t cursor = 0; cursor < kRowCount; ++cursor) {
          for (iree_host_size_t token_capacity : {4u, 8u}) {
            for (iree_host_size_t span_capacity : {2u, 4u}) {
              for (iree_host_size_t chunk_size : {2u, 8u}) {
                for (loom_service_text_packing_mode_t packing_mode :
                     {LOOM_SERVICE_TEXT_PACKING_MIXED,
                      LOOM_SERVICE_TEXT_PACKING_SEPARATE}) {
                  SCOPED_TRACE(::testing::Message()
                               << width << "/" << continuation_epochs << "/"
                               << layout << "/" << cursor << "/"
                               << token_capacity << "/" << span_capacity << "/"
                               << chunk_size << "/" << packing_mode);
                  loom_serve_ready_span_t ready[kRowCount];
                  iree_host_size_t input_counts[kRowCount] = {};
                  for (iree_host_size_t row = 0; row < kRowCount; ++row) {
                    const uint32_t kind = (layout >> (row * 2)) & 3;
                    ready[row] = states[kind];
                    input_counts[row] = kind >= 2 ? ready[row].token_count : 0;
                  }
                  if (packing_mode == LOOM_SERVICE_TEXT_PACKING_SEPARATE) {
                    for (iree_host_size_t i = 0; i < kRowCount; ++i) {
                      const iree_host_size_t row = (cursor + i) % kRowCount;
                      if (!ready[row].token_count) {
                        continue;
                      }
                      const iree_host_size_t minimum = ready[row].minimum_count;
                      for (iree_host_size_t j = 0; j < kRowCount; ++j) {
                        if (ready[j].minimum_count != minimum) {
                          ready[j] = {};
                        }
                      }
                      break;
                    }
                  }

                  loom_serve_packed_span_t admitted_spans[kRowCount];
                  const auto first = loom_serve_admit_spans(
                      kRowCount, ready, token_capacity, span_capacity, cursor,
                      admitted_spans);
                  if (!first.span_count) {
                    continue;
                  }
                  loom_serve_text_epoch_row_t rows[kRowCount] = {};
                  for (iree_host_size_t i = 0; i < first.span_count; ++i) {
                    const iree_host_size_t row = admitted_spans[i].row_index;
                    rows[i] = {
                        .input_tokens = input_counts[row] ? tokens : nullptr,
                        .input_count = input_counts[row],
                        .input_offset = 100 + row * 16,
                        .output_count = 32,
                        .position = 0,
                        .token = static_cast<int32_t>(1000 + row),
                    };
                  }
                  const loom_serve_text_epoch_options_t options = {
                      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
                      .context_capacity = 64,
                      .chunk_size = chunk_size,
                      .continuation_epochs = continuation_epochs,
                      .draft_depth = width - 1,
                      .packing_mode = packing_mode,
                      .token_capacity = token_capacity,
                      .span_capacity = span_capacity,
                  };

                  loom_serve_packed_span_t expected_spans[kRowCount];
                  const auto expected_plan = loom_serve_pack_spans(
                      kRowCount, ready, token_capacity, span_capacity,
                      chunk_size, cursor, expected_spans);
                  loom_serve_text_continuation_t expected_continuation;
                  const iree_host_size_t expected_cursor =
                      loom_serve_text_epoch_prepare(
                          &options, rows, kRowCount, &expected_plan,
                          expected_spans, &expected_epoch,
                          &expected_continuation);

                  const auto publication = loom_serve_text_epoch_admit(
                      &options, rows, kRowCount, &first, admitted_spans,
                      &actual_epoch);
                  EXPECT_LE(publication.minimum_token_count,
                            publication.maximum_token_count);
                  saw_reduced_interval |= publication.minimum_token_count <
                                          publication.maximum_token_count;
                  saw_wide_only_phase_transition |=
                      continuation_epochs == 2 &&
                      publication.minimum_token_count ==
                          publication.maximum_token_count &&
                      first.minimum_token_count <
                          publication.maximum_token_count;
                  EXPECT_EQ(publication.maximum_token_count,
                            expected_epoch.input_count +
                                expected_epoch.continuation_token_count);
                  EXPECT_EQ(publication.device_epoch_count,
                            expected_epoch.device_epochs);
                  loom_serve_text_continuation_t actual_continuation;
                  const iree_host_size_t actual_cursor =
                      loom_serve_text_epoch_prepare_publication(
                          &options, rows, kRowCount, &publication,
                          publication.maximum_token_count, &actual_epoch,
                          &actual_continuation);
                  EXPECT_EQ(actual_cursor, expected_cursor);
                  EXPECT_EQ(actual_epoch.count, expected_epoch.count);
                  EXPECT_EQ(actual_epoch.input_count,
                            expected_epoch.input_count);
                  EXPECT_EQ(actual_epoch.continuation_token_count,
                            expected_epoch.continuation_token_count);
                  EXPECT_EQ(actual_epoch.proposal_count,
                            expected_epoch.proposal_count);
                  EXPECT_EQ(actual_epoch.device_epochs,
                            expected_epoch.device_epochs);
                  EXPECT_EQ(actual_epoch.continued_prefill_count,
                            expected_epoch.continued_prefill_count);
                  EXPECT_EQ(actual_epoch.prefill_token_count,
                            expected_epoch.prefill_token_count);
                  ASSERT_EQ(actual_continuation.span_count,
                            expected_continuation.span_count);
                  for (iree_host_size_t i = 0; i < actual_epoch.count; ++i) {
                    EXPECT_EQ(actual_epoch.spans[i].row_index,
                              expected_epoch.spans[i].row_index);
                    EXPECT_EQ(actual_epoch.spans[i].token_count,
                              expected_epoch.spans[i].token_count);
                    EXPECT_EQ(actual_epoch.spans[i].flags,
                              expected_epoch.spans[i].flags);
                    EXPECT_EQ(actual_epoch.spans[i].input_offset,
                              expected_epoch.spans[i].input_offset);
                    EXPECT_EQ(actual_epoch.spans[i].media,
                              expected_epoch.spans[i].media);
                    if (rows[i].input_count) {
                      EXPECT_EQ(actual_epoch.spans[i].token_ids,
                                expected_epoch.spans[i].token_ids);
                    } else {
                      EXPECT_EQ(*actual_epoch.spans[i].token_ids,
                                *expected_epoch.spans[i].token_ids);
                    }
                    EXPECT_EQ(actual_epoch.output_limits[i],
                              expected_epoch.output_limits[i]);
                    EXPECT_EQ(actual_epoch.positions[i],
                              expected_epoch.positions[i]);
                    EXPECT_EQ(actual_epoch.prefill[i],
                              expected_epoch.prefill[i]);
                  }
                  for (iree_host_size_t i = 0;
                       i < actual_continuation.span_count; ++i) {
                    EXPECT_EQ(actual_continuation.spans[i].row_index,
                              expected_continuation.spans[i].row_index);
                    EXPECT_EQ(actual_continuation.spans[i].token_count,
                              expected_continuation.spans[i].token_count);
                    EXPECT_EQ(actual_continuation.spans[i].flags,
                              expected_continuation.spans[i].flags);
                    EXPECT_EQ(actual_continuation.spans[i].token_ids,
                              expected_continuation.spans[i].token_ids);
                    EXPECT_EQ(actual_continuation.spans[i].input_offset,
                              expected_continuation.spans[i].input_offset);
                    EXPECT_EQ(actual_continuation.spans[i].media,
                              expected_continuation.spans[i].media);
                    EXPECT_EQ(actual_continuation.output_limits[i],
                              expected_continuation.output_limits[i]);
                  }

                  iree_host_size_t previous_total = 0;
                  for (iree_host_size_t limit = publication.minimum_token_count;
                       limit < publication.maximum_token_count; ++limit) {
                    const auto limited_publication =
                        loom_serve_text_epoch_admit(&options, rows, kRowCount,
                                                    &first, admitted_spans,
                                                    &actual_epoch);
                    loom_serve_text_continuation_t limited_continuation;
                    loom_serve_text_epoch_prepare_publication(
                        &options, rows, kRowCount, &limited_publication, limit,
                        &actual_epoch, &limited_continuation);
                    const iree_host_size_t total =
                        actual_epoch.input_count +
                        actual_epoch.continuation_token_count;
                    EXPECT_LE(total, limit);
                    EXPECT_GE(total, publication.minimum_token_count);
                    EXPECT_GE(total, previous_total);
                    EXPECT_EQ(actual_epoch.device_epochs,
                              publication.device_epoch_count);
                    EXPECT_LE(actual_epoch.prefill_token_count, total);
                    ASSERT_EQ(actual_epoch.count, first.span_count);
                    for (iree_host_size_t i = 0; i < first.span_count; ++i) {
                      const iree_host_size_t row = admitted_spans[i].row_index;
                      EXPECT_EQ(actual_epoch.spans[i].row_index, row);
                      EXPECT_GE(actual_epoch.spans[i].token_count,
                                admitted_spans[i].token_count);
                      if (continuation_epochs == 2 &&
                          input_counts[row] > admitted_spans[i].token_count) {
                        EXPECT_LT(actual_epoch.spans[i].token_count,
                                  input_counts[row]);
                      }
                    }
                    ASSERT_EQ(limited_continuation.span_count,
                              limited_publication.continuation.span_count);
                    for (iree_host_size_t i = 0;
                         i < limited_continuation.span_count; ++i) {
                      const auto& following = limited_continuation.spans[i];
                      iree_host_size_t compact = first.span_count;
                      for (iree_host_size_t j = 0; j < first.span_count; ++j) {
                        if (actual_epoch.spans[j].row_index ==
                            following.row_index) {
                          compact = j;
                          break;
                        }
                      }
                      ASSERT_LT(compact, first.span_count);
                      if (iree_any_bit_set(following.flags, kPropose)) {
                        EXPECT_EQ(following.token_count, width);
                        EXPECT_EQ(following.token_ids, nullptr);
                      } else {
                        ASSERT_GT(rows[compact].input_count,
                                  actual_epoch.spans[compact].token_count);
                        const iree_host_size_t remaining =
                            rows[compact].input_count -
                            actual_epoch.spans[compact].token_count;
                        EXPECT_LE(following.token_count, remaining);
                        EXPECT_EQ(following.token_ids,
                                  rows[compact].input_tokens +
                                      actual_epoch.spans[compact].token_count);
                      }
                    }
                    previous_total = total;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  EXPECT_TRUE(saw_reduced_interval);
  EXPECT_TRUE(saw_wide_only_phase_transition);
}

TEST(TextEpochTest,
     ConstrainedDecodeAndFinalPrefillExcludeContinuationKeepPeers) {
  const loom_serve_text_epoch_options_t options = {
      .context_capacity = 64,
      .chunk_size = 8,
      .continuation_epochs = 2,
      .draft_depth = 3,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  const int32_t tokens[] = {10, 11, 12, 13};
  const uint32_t mask_a = 1u;
  const uint32_t mask_b = 2u;
  loom_serve_text_epoch_row_t rows[3] = {};
  // Row 0: constrained decode row (remains at {1,1}, never continues).
  rows[0] = {.output_count = 8,
             .position = 12,
             .token = 20,
             .constrained = true,
             .token_mask = &mask_a};
  // Row 1: unconstrained speculative decode row (continues at {4,4}).
  rows[1] = {.output_count = 8, .position = 12, .token = 21};
  // Row 2: constrained final prefill chunk (input_count <= chunk_size): masks
  // on first epoch, excluded from unmasked continuation!
  rows[2] = {.input_tokens = tokens,
             .input_count = 4,
             .output_count = 8,
             .position = 4,
             .constrained = true,
             .token_mask = &mask_b};
  const loom_serve_packed_span_t scheduled[] = {{0, 1}, {1, 4}, {2, 4}};
  const loom_serve_packing_plan_t plan = {
      .span_count = 3,
      .token_count = 9,
      .next_row = 1,
      .next_span = 0,
  };
  Epoch epoch(3);
  loom_serve_text_continuation_t next;
  loom_serve_text_epoch_prepare(&options, rows, 4, &plan, scheduled, &epoch,
                                &next);
  EXPECT_EQ(epoch.spans[0].flags, kSelect);
  EXPECT_EQ(epoch.spans[0].token_mask, &mask_a);
  EXPECT_EQ(epoch.spans[1].flags, kSelect | kPropose);
  EXPECT_EQ(epoch.spans[1].token_mask, nullptr);
  EXPECT_EQ(epoch.spans[2].flags, kSelect);
  EXPECT_EQ(epoch.spans[2].token_mask, &mask_b);

  ASSERT_EQ(next.span_count, 1u);
  EXPECT_EQ(next.spans[0].row_index, 1u);
  EXPECT_EQ(next.spans[0].flags, kSelect | kPropose);
  EXPECT_EQ(next.spans[0].token_mask, nullptr);
}

TEST(TextEpochTest, ConstrainedPrefillAllowsIntermediateContinuationNotFinal) {
  const loom_serve_text_epoch_options_t options = {
      .context_capacity = 64,
      .chunk_size = 4,
      .continuation_epochs = 2,
      .draft_depth = 3,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  std::vector<int32_t> tokens(12, 7);
  const uint32_t mask_should_not_attach = 1u;
  // Remaining after first 4-token chunk is 8 > chunk_size(4) -> intermediate
  // unmasked prefill continuation IS allowed (SELECT = 0)!
  loom_serve_text_epoch_row_t intermediate_row = {
      .input_tokens = tokens.data(),
      .input_count = 12,
      .output_count = 5,
      .position = 0,
      .constrained = true,
      .token_mask = nullptr,
  };
  const loom_serve_packed_span_t sched_inter[] = {{0, 4}, {1, 1}};
  loom_serve_text_epoch_row_t both[2] = {
      intermediate_row, {.output_count = 5, .position = 10, .token = 9}};
  const loom_serve_packing_plan_t plan = {
      .span_count = 2, .token_count = 5, .next_row = 0, .next_span = 0};
  Epoch epoch(2);
  loom_serve_text_continuation_t next;
  loom_serve_text_epoch_prepare(&options, both, 2, &plan, sched_inter, &epoch,
                                &next);
  EXPECT_EQ(epoch.spans[0].flags, 0u);
  EXPECT_EQ(epoch.spans[0].token_mask, nullptr);
  ASSERT_EQ(next.span_count, 2u);
  EXPECT_EQ(next.spans[0].row_index, 0u);
  EXPECT_EQ(next.spans[0].token_count, 4u);
  EXPECT_EQ(next.spans[0].flags, 0u);  // SELECT = 0 intermediate chunk!
  EXPECT_EQ(next.spans[0].token_mask, nullptr);

  // When remaining after chunk is <= chunk_size (8 - 4 == 4), continuation MUST
  // NOT schedule the final SELECT=1 chunk without a mask!
  both[0].input_count = 8;
  both[0].token_mask = &mask_should_not_attach;
  loom_serve_text_epoch_prepare(&options, both, 2, &plan, sched_inter, &epoch,
                                &next);
  EXPECT_EQ(epoch.spans[0].flags, 0u);
  EXPECT_EQ(epoch.spans[0].token_mask, nullptr);
  ASSERT_EQ(next.span_count, 1u);
  EXPECT_EQ(next.spans[0].row_index, 1u);  // Only peer row continues!
}

TEST(TextEpochTest, ReducedPublicationPreservesMediaAcrossBothEpochs) {
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 64,
      .chunk_size = 8,
      .continuation_epochs = 2,
      .token_capacity = 8,
      .span_capacity = 2,
  };
  const int32_t tokens[10] = {};
  const loom_serve_text_media_input_t media = {};
  const loom_serve_ready_span_t ready[] = {{10, 1}, {1, 1}};
  loom_serve_packed_span_t admitted_spans[2];
  const auto first = loom_serve_admit_spans(2, ready, 8, 2, 0, admitted_spans);
  const loom_serve_text_epoch_row_t rows[] = {
      {
          .input_tokens = tokens,
          .input_count = 10,
          .input_offset = 7,
          .media = &media,
          .output_count = 8,
      },
      {.output_count = 8, .token = 42},
  };
  Epoch epoch(2);
  const auto publication = loom_serve_text_epoch_admit(
      &options, rows, 2, &first, admitted_spans, &epoch);
  loom_serve_text_continuation_t continuation;
  loom_serve_text_epoch_prepare_publication(&options, rows, 2, &publication,
                                            publication.minimum_token_count,
                                            &epoch, &continuation);
  ASSERT_EQ(epoch.count, 2);
  EXPECT_EQ(epoch.spans[0].media, &media);
  ASSERT_EQ(continuation.span_count, 1);
  EXPECT_EQ(continuation.spans[0].row_index, 0);
  EXPECT_EQ(continuation.spans[0].media, &media);
  EXPECT_EQ(continuation.spans[0].token_ids, tokens + 1);
  EXPECT_EQ(continuation.spans[0].input_offset, 8u);
}

TEST(TextEpochTest, ConstrainedSelectingSpanWithoutMaskFailsClosedAtSubmit) {
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 64,
      .chunk_size = 8,
      .continuation_epochs = 1,
      .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  const int32_t prompt[] = {1, 2};
  const loom_serve_text_epoch_row_t row = {
      .input_tokens = prompt,
      .input_count = 2,
      .output_count = 4,
      .position = 0,
      .constrained = true,
      .token_mask = nullptr,
  };
  const loom_serve_packed_span_t sched[] = {{0, 2}};
  const loom_serve_packing_plan_t plan = {
      .span_count = 1, .token_count = 2, .next_row = 0, .next_span = 0};
  Epoch epoch(1);
  loom_serve_text_continuation_t next;
  loom_serve_text_epoch_prepare(&options, &row, 1, &plan, sched, &epoch, &next);
  EXPECT_TRUE(epoch.invalid_unmasked_constraint);
  loom_runtime_execution_frontier_t frontier = {};
  iree_status_t status =
      loom_serve_text_epoch_submit(nullptr, LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
                                   &epoch, &next, nullptr, &frontier);
  EXPECT_EQ(iree_status_code(status), IREE_STATUS_INTERNAL);
  iree_status_ignore(status);
}

TEST(TextEpochTest,
     ConstrainedAdaptiveQuantumPreservesContinuationAndMaskInvariants) {
  const loom_serve_text_epoch_options_t options = {
      .model_mode = LOOM_SERVE_TEXT_MODE_GENERATE,
      .context_capacity = 64,
      .chunk_size = 4,
      .continuation_epochs = 2,
      .draft_depth = 3,
      .token_capacity = 16,
      .span_capacity = 4,
  };
  const int32_t prompt[16] = {};
  const uint32_t mask = 0x55u;
  for (iree_host_size_t input_count : {3u, 4u, 5u, 6u, 7u, 10u}) {
    for (bool peer_prefill : {false, true}) {
      SCOPED_TRACE(input_count);
      SCOPED_TRACE(peer_prefill);
      const loom_serve_ready_span_t ready[] = {
          {input_count, 1},
          {peer_prefill ? 6u : 4u, peer_prefill ? 1u : 4u},
      };
      loom_serve_packed_span_t admitted_spans[2];
      const auto first =
          loom_serve_admit_spans(2, ready, options.token_capacity,
                                 options.span_capacity, 0, admitted_spans);
      ASSERT_EQ(first.span_count, 2u);
      const loom_serve_text_epoch_row_t rows[] = {
          {
              .input_tokens = prompt,
              .input_count = input_count,
              .output_count = 8,
              .position = 0,
              .constrained = true,
              .token_mask = input_count <= options.chunk_size ? &mask : nullptr,
          },
          {
              .input_tokens = peer_prefill ? prompt : nullptr,
              .input_count = peer_prefill ? 6u : 0u,
              .output_count = 8,
              .position = peer_prefill ? 0u : 10u,
              .token = peer_prefill ? 0 : 42,
          },
      };
      Epoch epoch(2);
      const auto publication = loom_serve_text_epoch_admit(
          &options, rows, 2, &first, admitted_spans, &epoch);
      ASSERT_LE(publication.minimum_token_count,
                publication.maximum_token_count);
      for (iree_host_size_t limit = publication.minimum_token_count;
           limit <= publication.maximum_token_count; ++limit) {
        SCOPED_TRACE(limit);
        const auto iter_publication = loom_serve_text_epoch_admit(
            &options, rows, 2, &first, admitted_spans, &epoch);
        loom_serve_text_continuation_t continuation = {};
        loom_serve_text_epoch_prepare_publication(
            &options, rows, 2, &iter_publication, limit, &epoch, &continuation);
        EXPECT_FALSE(epoch.invalid_unmasked_constraint);
        EXPECT_EQ(epoch.input_count + epoch.continuation_token_count, limit);
        for (iree_host_size_t i = 0; i < epoch.count; ++i) {
          const auto& span = epoch.spans[i];
          const bool selecting = (span.flags & kSelect) != 0;
          if (span.row_index == 0 && selecting) {
            EXPECT_EQ(span.token_mask, &mask);
          } else {
            EXPECT_EQ(span.token_mask, nullptr);
          }
        }
        for (iree_host_size_t i = 0; i < continuation.span_count; ++i) {
          const auto& span = continuation.spans[i];
          EXPECT_EQ(span.token_mask, nullptr);
          if (span.row_index == 0) {
            EXPECT_EQ(span.flags & (kSelect | kPropose), 0u);
          }
        }
      }
    }
  }
}

}  // namespace
