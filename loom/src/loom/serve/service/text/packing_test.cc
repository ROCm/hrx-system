// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/service/text/packing.h"

#include "iree/testing/gtest.h"

namespace {

TEST(PackingTest, CallerOwnsRowCapacityAndIndivisibleSpanLengths) {
  loom_serve_ready_span_t ready[40];
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ready); ++i) {
    const iree_host_size_t count = i % 2 ? 8 : 1;
    ready[i] = {count, count};
  }
  loom_serve_packed_span_t spans[40];
  const auto plan = loom_serve_pack_spans(IREE_ARRAYSIZE(ready), ready, 256, 40,
                                          256, 0, spans);
  ASSERT_EQ(plan.span_count, IREE_ARRAYSIZE(ready));
  EXPECT_EQ(plan.next_row, 1);
  EXPECT_EQ(plan.next_span, 1);
  EXPECT_FALSE(plan.deferred);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ready); ++i) {
    EXPECT_EQ(spans[i].row_index, i);
    EXPECT_EQ(spans[i].token_count, ready[i].token_count);
  }
}

TEST(PackingTest, PromptChunksFillAroundDecodeAndShortTails) {
  const loom_serve_ready_span_t ready[] = {{80, 1}, {1, 1},  {3, 1},
                                           {1, 1},  {50, 1}, {0, 0}};
  loom_serve_packed_span_t spans[6];
  const auto plan = loom_serve_pack_spans(6, ready, 64, 6, 32, 0, spans);
  ASSERT_EQ(plan.span_count, 5);
  const iree_host_size_t expected[] = {32, 1, 3, 1, 27};
  for (iree_host_size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(spans[i].row_index, i);
    EXPECT_EQ(spans[i].token_count, expected[i]);
  }
  EXPECT_EQ(plan.token_count, 64);
  EXPECT_EQ(plan.next_row, 1);
}

TEST(PackingTest, CapacityPressureRotatesWithoutStarvation) {
  const size_t limits[][2] = {{2, 8}, {8, 2}};
  for (uint32_t mask = 1; mask < 256; ++mask) {
    SCOPED_TRACE(mask);
    loom_serve_ready_span_t ready[8] = {};
    iree_host_size_t ready_count = 0;
    for (iree_host_size_t row = 0; row < 8; ++row) {
      if (mask & (1u << row)) {
        ready[row] = {100, 1};
        ++ready_count;
      }
    }
    for (const auto& [token_capacity, span_capacity] : limits) {
      SCOPED_TRACE(token_capacity);
      for (iree_host_size_t start = 0; start < 8; ++start) {
        SCOPED_TRACE(start);
        loom_serve_packed_span_t spans[8];
        iree_host_size_t cursor = start;
        iree_host_size_t visits[8] = {};
        const iree_host_size_t expected_count = iree_min(ready_count, 2);
        for (iree_host_size_t epoch = 0; epoch < ready_count; ++epoch) {
          const auto plan = loom_serve_pack_spans(
              8, ready, token_capacity, span_capacity, 8, cursor, spans);
          cursor = plan.next_row;
          ASSERT_EQ(plan.span_count, expected_count);
          for (iree_host_size_t i = 0; i < expected_count; ++i) {
            ++visits[spans[i].row_index];
          }
        }
        for (iree_host_size_t row = 0; row < 8; ++row) {
          EXPECT_EQ(visits[row], (mask & (1u << row)) ? expected_count : 0);
        }
      }
    }
  }
}

TEST(PackingTest, PromptExpansionRotatesWhenAllRowsFit) {
  const loom_serve_ready_span_t ready[] = {{100, 1}, {100, 1}, {100, 1}};
  loom_serve_packed_span_t spans[3];
  iree_host_size_t cursor = 0;
  for (iree_host_size_t epoch = 0; epoch < 3; ++epoch) {
    const auto plan = loom_serve_pack_spans(3, ready, 8, 3, 8, cursor, spans);
    cursor = plan.next_row;
    ASSERT_EQ(plan.span_count, 3);
    EXPECT_EQ(spans[0].row_index, epoch);
    EXPECT_EQ(spans[0].token_count, 6);
    EXPECT_EQ(spans[1].token_count, 1);
    EXPECT_EQ(spans[2].token_count, 1);
  }
}

TEST(PackingTest, HardAdmissionFixesMembershipAndIndivisibleFloor) {
  const loom_serve_ready_span_t ready[] = {{100, 1}, {4, 4}, {100, 1}};
  loom_serve_packed_span_t spans[3];
  const auto admission = loom_serve_admit_spans(3, ready, 8, 3, 0, spans);
  ASSERT_EQ(admission.span_count, 3);
  EXPECT_EQ(admission.minimum_token_count, 6);
  EXPECT_EQ(admission.first_deferred_row, 3);
  const auto plan =
      loom_serve_expand_spans(3, ready, &admission, 0, 8, 0, spans);
  ASSERT_EQ(plan.span_count, 3);
  EXPECT_EQ(plan.token_count, 6);
  EXPECT_EQ(spans[0].row_index, 0);
  EXPECT_EQ(spans[0].token_count, 1);
  EXPECT_EQ(spans[1].row_index, 1);
  EXPECT_EQ(spans[1].token_count, 4);
  EXPECT_EQ(spans[2].row_index, 2);
  EXPECT_EQ(spans[2].token_count, 1);
  EXPECT_FALSE(plan.deferred);
}

TEST(PackingTest, ExpansionAssignsOnlyOptionalPromptWork) {
  const loom_serve_ready_span_t ready[] = {{100, 1}, {1, 1}, {100, 1}};
  loom_serve_packed_span_t spans[3];
  const auto admission = loom_serve_admit_spans(3, ready, 16, 3, 0, spans);
  ASSERT_EQ(admission.minimum_token_count, 3);
  const auto plan =
      loom_serve_expand_spans(3, ready, &admission, 2, 16, 0, spans);
  ASSERT_EQ(plan.span_count, 3);
  EXPECT_EQ(plan.token_count, 5);
  EXPECT_EQ(spans[0].token_count, 3);
  EXPECT_EQ(spans[1].token_count, 1);
  EXPECT_EQ(spans[2].token_count, 1);
  EXPECT_EQ(plan.next_row, 1);
  EXPECT_EQ(plan.next_span, 1);
}

TEST(PackingTest, HardAdmissionRetainsFirstDeferredResidentAcrossGapFill) {
  const loom_serve_ready_span_t ready[] = {{4, 4}, {4, 4}, {1, 1}};
  loom_serve_packed_span_t spans[3];
  const auto admission = loom_serve_admit_spans(3, ready, 5, 3, 0, spans);
  ASSERT_EQ(admission.span_count, 2);
  EXPECT_EQ(admission.minimum_token_count, 5);
  EXPECT_EQ(admission.first_deferred_row, 1);
  EXPECT_EQ(spans[0].row_index, 0);
  EXPECT_EQ(spans[0].token_count, 4);
  EXPECT_EQ(spans[1].row_index, 2);
  EXPECT_EQ(spans[1].token_count, 1);
  const auto plan =
      loom_serve_expand_spans(3, ready, &admission, 0, 5, 0, spans);
  EXPECT_TRUE(plan.deferred);
  EXPECT_EQ(plan.next_row, 1);
}

TEST(PackingTest, WideAdmissionAndExpansionExactlyMatchOrdinaryPacking) {
  const loom_serve_ready_span_t ready[] = {
      {80, 1}, {4, 4}, {3, 1}, {0, 0}, {50, 1}};
  loom_serve_packed_span_t ordinary[5];
  loom_serve_packed_span_t limited[5];
  const auto expected = loom_serve_pack_spans(5, ready, 32, 5, 11, 4, ordinary);
  const auto admission = loom_serve_admit_spans(5, ready, 32, 5, 4, limited);
  const auto actual = loom_serve_expand_spans(
      5, ready, &admission, 32 - admission.minimum_token_count, 11, 4, limited);
  EXPECT_EQ(actual.span_count, expected.span_count);
  EXPECT_EQ(actual.token_count, expected.token_count);
  EXPECT_EQ(actual.next_row, expected.next_row);
  EXPECT_EQ(actual.next_span, expected.next_span);
  EXPECT_EQ(actual.deferred, expected.deferred);
  for (iree_host_size_t i = 0; i < expected.span_count; ++i) {
    EXPECT_EQ(limited[i].row_index, ordinary[i].row_index);
    EXPECT_EQ(limited[i].token_count, ordinary[i].token_count);
  }
}

TEST(PackingTest, PromptExpansionSkipsIndivisiblePeers) {
  const loom_serve_ready_span_t ready[] = {{1, 1},     {1, 1}, {1, 1}, {1, 1},
                                           {1, 1},     {1, 1}, {1, 1}, {1, 1},
                                           {32768, 1}, {24, 1}};
  loom_serve_packed_span_t spans[10];
  auto plan = loom_serve_pack_spans(10, ready, 8192, 16, 8192, 0, spans);
  ASSERT_EQ(plan.span_count, 10);
  EXPECT_EQ(spans[8].token_count, 8183);
  EXPECT_EQ(spans[9].token_count, 1);
  EXPECT_EQ(plan.next_row, 9);
  EXPECT_EQ(plan.next_span, 9);
  plan = loom_serve_pack_spans(10, ready, 8192, 16, 8192, plan.next_row, spans);
  ASSERT_EQ(plan.span_count, 10);
  EXPECT_EQ(spans[0].row_index, 9);
  EXPECT_EQ(spans[0].token_count, 24);
  EXPECT_EQ(spans[9].row_index, 8);
  EXPECT_EQ(spans[9].token_count, 8160);
  for (iree_host_size_t i = 1; i < 9; ++i) {
    EXPECT_EQ(spans[i].row_index, i - 1);
    EXPECT_EQ(spans[i].token_count, 1);
  }
}

TEST(PackingTest, PromptExpansionRotatesAcrossEveryReadyRowLayout) {
  for (uint32_t mask = 1; mask < 256; ++mask) {
    SCOPED_TRACE(mask);
    loom_serve_ready_span_t ready[8] = {};
    iree_host_size_t ready_count = 0;
    for (iree_host_size_t row = 0; row < 8; ++row) {
      if (mask & (1u << row)) {
        ready[row] = {64, 1};
        ++ready_count;
      }
    }
    for (iree_host_size_t start = 0; start < 8; ++start) {
      SCOPED_TRACE(start);
      iree_host_size_t cursor = start;
      iree_host_size_t expanded[8] = {};
      loom_serve_packed_span_t spans[8];
      for (iree_host_size_t epoch = 0; epoch < ready_count; ++epoch) {
        const auto plan =
            loom_serve_pack_spans(8, ready, 16, ready_count, 16, cursor, spans);
        cursor = plan.next_row;
        ASSERT_EQ(plan.span_count, ready_count);
        for (iree_host_size_t i = 0; i < ready_count; ++i) {
          expanded[spans[i].row_index] += spans[i].token_count > 1;
        }
      }
      for (iree_host_size_t row = 0; row < 8; ++row) {
        EXPECT_EQ(expanded[row], (mask & (1u << row)) ? 1 : 0);
      }
    }
  }
}

TEST(PackingTest, DeferredVerifierGetsNextPriorityAcrossInactiveRows) {
  const loom_serve_ready_span_t ready[] = {{4, 4}, {4, 4}, {30, 1}, {0, 0}};
  loom_serve_packed_span_t spans[4];
  iree_host_size_t cursor = 0;
  iree_host_size_t visits[4] = {};
  for (iree_host_size_t epoch = 0; epoch < 2; ++epoch) {
    const auto plan = loom_serve_pack_spans(4, ready, 5, 4, 5, cursor, spans);
    cursor = plan.next_row;
    ASSERT_EQ(plan.span_count, 2);
    for (iree_host_size_t i = 0; i < 2; ++i) {
      EXPECT_EQ(spans[i].token_count, ready[spans[i].row_index].minimum_count);
      ++visits[spans[i].row_index];
    }
  }
  EXPECT_EQ(visits[0], 1);
  EXPECT_EQ(visits[1], 1);
  EXPECT_EQ(visits[2], 2);
  EXPECT_EQ(visits[3], 0);
}

TEST(PackingTest, ExpansionRotatesAcrossMixedReadinessLayouts) {
  // Every layout of idle, decoding, verifying, and prefilling rows, including
  // every starting priority. Capacity admits all minima and expands one row.
  for (iree_host_size_t width : {4u, 8u}) {
    SCOPED_TRACE(width);
    const loom_serve_ready_span_t states[] = {
        {0, 0}, {1, 1}, {width, width}, {64, 1}};
    for (uint32_t layout = 0; layout < 1024; ++layout) {
      SCOPED_TRACE(layout);
      loom_serve_ready_span_t ready[5];
      iree_host_size_t ready_count = 0, prompt_count = 0, minima = 0;
      for (iree_host_size_t row = 0; row < 5; ++row) {
        ready[row] = states[(layout >> (row * 2)) & 3];
        ready_count += ready[row].token_count != 0;
        prompt_count += ready[row].token_count > ready[row].minimum_count;
        minima += ready[row].minimum_count;
      }
      for (iree_host_size_t start = 0; start < 5; ++start) {
        SCOPED_TRACE(start);
        iree_host_size_t cursor = start;
        iree_host_size_t expanded[5] = {};
        loom_serve_packed_span_t spans[5];
        for (iree_host_size_t epoch = 0; epoch < iree_max(prompt_count, 1);
             ++epoch) {
          const auto plan =
              loom_serve_pack_spans(5, ready, minima + 8, 5, 64, cursor, spans);
          cursor = plan.next_row;
          ASSERT_EQ(plan.span_count, ready_count);
          uint32_t seen = 0;
          iree_host_size_t tokens = 0;
          for (iree_host_size_t i = 0; i < ready_count; ++i) {
            const auto span = spans[i];
            ASSERT_LT(span.row_index, 5);
            EXPECT_EQ(seen & (1u << span.row_index), 0);
            seen |= 1u << span.row_index;
            ASSERT_GE(span.token_count, ready[span.row_index].minimum_count);
            ASSERT_LE(span.token_count, ready[span.row_index].token_count);
            expanded[span.row_index] +=
                span.token_count > ready[span.row_index].minimum_count;
            tokens += span.token_count;
          }
          EXPECT_EQ(tokens, minima + (prompt_count ? 8 : 0));
          EXPECT_EQ(plan.token_count, tokens);
          EXPECT_FALSE(plan.deferred);
          if (ready_count) {
            ASSERT_LT(plan.next_span, ready_count);
            const auto previous =
                (plan.next_span + ready_count - 1) % ready_count;
            EXPECT_EQ(plan.next_row, (spans[previous].row_index + 1) % 5);
          }
          if (!prompt_count) {
            EXPECT_EQ(cursor,
                      ready_count ? (spans[0].row_index + 1) % 5 : start);
          }
        }
        for (iree_host_size_t row = 0; row < 5; ++row) {
          EXPECT_EQ(expanded[row],
                    ready[row].token_count > ready[row].minimum_count ? 1 : 0);
        }
      }
    }
  }
}

TEST(PackingTest, DeferredAdmissionPrecedesExpansionRotation) {
  const loom_serve_ready_span_t ready[] = {
      {1, 1}, {64, 1}, {1, 1}, {8, 8}, {64, 1}};
  loom_serve_packed_span_t spans[5];
  for (iree_host_size_t span_capacity : {3u, 5u}) {
    SCOPED_TRACE(span_capacity);
    auto plan =
        loom_serve_pack_spans(5, ready, 10, span_capacity, 10, 0, spans);
    EXPECT_EQ(plan.span_count, span_capacity == 3 ? 3 : 4);
    EXPECT_EQ(spans[0].row_index, 0);
    EXPECT_EQ(spans[0].token_count, 1);
    EXPECT_EQ(spans[1].row_index, 1);
    EXPECT_EQ(spans[1].token_count, span_capacity == 3 ? 8 : 7);
    EXPECT_EQ(plan.next_row, 3);
    EXPECT_EQ(plan.next_span, 2);
    EXPECT_TRUE(plan.deferred);
    plan = loom_serve_pack_spans(5, ready, 10, span_capacity, 10, plan.next_row,
                                 spans);
    ASSERT_EQ(plan.span_count, 3);
    EXPECT_EQ(spans[0].row_index, 3);
    EXPECT_EQ(spans[0].token_count, 8);
    EXPECT_EQ(spans[1].row_index, 4);
    EXPECT_EQ(spans[1].token_count, 1);
    EXPECT_EQ(spans[2].row_index, 0);
    EXPECT_EQ(spans[2].token_count, 1);
    EXPECT_EQ(plan.next_row, 1);
  }
}

TEST(PackingTest, IneligibleMinimumDoesNotPinExpansionPriority) {
  const loom_serve_ready_span_t ready[] = {{16, 16}, {32, 1}, {32, 1}, {0, 0}};
  loom_serve_packed_span_t spans[4];
  iree_host_size_t cursor = 0;
  for (iree_host_size_t row : {1u, 2u}) {
    const auto plan = loom_serve_pack_spans(4, ready, 8, 2, 8, cursor, spans);
    cursor = plan.next_row;
    ASSERT_EQ(plan.span_count, 2);
    EXPECT_EQ(spans[0].row_index, row);
    EXPECT_EQ(spans[0].token_count, 7);
    EXPECT_EQ(spans[1].token_count, 1);
  }
}

TEST(PackingTest, PausedRowsConsumeNeitherTokensNorSpanSlots) {
  const loom_serve_ready_span_t ready[] = {{0, 0}, {1, 1}, {0, 0},
                                           {7, 1}, {0, 0}, {2, 1}};
  loom_serve_packed_span_t spans[6];
  const auto plan = loom_serve_pack_spans(6, ready, 16, 3, 16, 4, spans);
  ASSERT_EQ(plan.span_count, 3);
  EXPECT_EQ(spans[0].row_index, 5);
  EXPECT_EQ(spans[0].token_count, 2);
  EXPECT_EQ(spans[1].row_index, 1);
  EXPECT_EQ(spans[1].token_count, 1);
  EXPECT_EQ(spans[2].row_index, 3);
  EXPECT_EQ(spans[2].token_count, 7);
}

TEST(PackingTest, EmptyReadinessDoesNotAdvanceCursor) {
  const loom_serve_ready_span_t ready[3] = {};
  loom_serve_packed_span_t spans[3];
  const auto plan = loom_serve_pack_spans(3, ready, 8, 3, 8, 2, spans);
  EXPECT_EQ(plan.span_count, 0);
  EXPECT_EQ(plan.token_count, 0);
  EXPECT_EQ(plan.next_row, 2);
  EXPECT_EQ(plan.next_span, 0);
  EXPECT_FALSE(plan.deferred);
}

TEST(PackingTest, ExhaustsFiniteMixedWorkExactlyOnce) {
  loom_serve_ready_span_t ready[] = {{71, 1}, {1, 1},  {3, 1}, {256, 1},
                                     {1, 1},  {23, 1}, {1, 1}, {91, 1}};
  const iree_host_size_t expected[] = {71, 1, 3, 256, 1, 23, 1, 91};
  iree_host_size_t consumed[8] = {};
  iree_host_size_t cursor = 0;
  loom_serve_packed_span_t spans[8];
  while (true) {
    const auto plan = loom_serve_pack_spans(8, ready, 32, 4, 24, cursor, spans);
    if (!plan.span_count) {
      break;
    }
    cursor = plan.next_row;
    iree_host_size_t total = 0;
    uint32_t seen = 0;
    for (iree_host_size_t i = 0; i < plan.span_count; ++i) {
      const auto span = spans[i];
      ASSERT_LT(span.row_index, 8);
      EXPECT_EQ(seen & (1u << span.row_index), 0);
      seen |= 1u << span.row_index;
      ASSERT_GT(span.token_count, 0);
      ASSERT_LE(span.token_count, ready[span.row_index].token_count);
      EXPECT_LE(span.token_count, 24);
      ready[span.row_index].token_count -= span.token_count;
      consumed[span.row_index] += span.token_count;
      total += span.token_count;
    }
    EXPECT_LE(total, 32);
    EXPECT_EQ(total, plan.token_count);
  }
  for (iree_host_size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(consumed[i], expected[i]);
  }
}

TEST(PackingTest, SmallerSubmissionsConsumeOnlyTheirReadyInputs) {
  loom_serve_ready_span_t ready[] = {{500, 1}, {1, 1}, {1, 1}, {1, 1},
                                     {1, 1},   {1, 1}, {1, 1}, {1, 1}};
  loom_serve_packed_span_t spans[8];
  for (size_t first : {500u, 70u, 1u}) {
    ready[0].token_count = first;
    const auto plan = loom_serve_pack_spans(8, ready, 512, 8, 512, 0, spans);
    ASSERT_EQ(plan.span_count, 8);
    EXPECT_EQ(plan.token_count, first + 7);
    EXPECT_EQ(spans[0].token_count, first);
  }
}

TEST(PackingTest, ReservesWholeVerifiersBeforePromptExpansion) {
  const loom_serve_ready_span_t ready[] = {{80, 1}, {4, 4}, {3, 1}, {4, 4},
                                           {50, 1}, {4, 4}, {1, 1}, {4, 4}};
  loom_serve_packed_span_t spans[8];
  auto plan = loom_serve_pack_spans(8, ready, 32, 8, 7, 0, spans);
  ASSERT_EQ(plan.span_count, 8);
  const iree_host_size_t expected[] = {7, 4, 3, 4, 5, 4, 1, 4};
  for (iree_host_size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(spans[i].row_index, i);
    EXPECT_EQ(spans[i].token_count, expected[i]);
  }
  plan = loom_serve_pack_spans(8, ready, 32, 8, 6, 0, spans);
  ASSERT_EQ(plan.span_count, 8);
  EXPECT_EQ(spans[0].token_count, 6);
  EXPECT_EQ(spans[4].token_count, 6);
  plan = loom_serve_pack_spans(8, ready, 32, 8, 1, 0, spans);
  ASSERT_EQ(plan.span_count, 8);
  for (iree_host_size_t i = 0; i < 8; ++i) {
    EXPECT_EQ(spans[i].token_count, ready[i].minimum_count);
  }
}

TEST(PackingTest, FillsGapsWithoutSplittingOrStarvingVerifiers) {
  const loom_serve_ready_span_t ready[] = {{4, 4}, {4, 4}, {30, 1}};
  loom_serve_packed_span_t spans[3];
  iree_host_size_t cursor = 0;
  iree_host_size_t visits[3] = {};
  for (int epoch = 0; epoch < 3; ++epoch) {
    const auto plan = loom_serve_pack_spans(3, ready, 6, 3, 6, cursor, spans);
    cursor = plan.next_row;
    ASSERT_EQ(plan.span_count, 2);
    iree_host_size_t tokens = 0;
    for (iree_host_size_t i = 0; i < 2; ++i) {
      const auto span = spans[i];
      EXPECT_EQ(span.token_count, span.row_index == 2 ? 2 : 4);
      tokens += span.token_count;
      ++visits[span.row_index];
    }
    EXPECT_EQ(tokens, 6);
  }
  for (auto count : visits) {
    EXPECT_GT(count, 0);
  }
}

}  // namespace
