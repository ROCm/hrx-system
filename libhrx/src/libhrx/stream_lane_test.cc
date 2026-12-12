// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "stream_lane.h"

#include <atomic>
#include <thread>
#include <vector>

#include "hrx_internal.h"
#include "hrx_runtime_cxx.h"
#include "iree/base/threading/notification.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"

namespace {

using hrx::runtime::buffer_ptr;
using hrx::runtime::queue_ptr;
using hrx::runtime::stream_ptr;
using Event =
    hrx::runtime::hrx_ptr<hrx_event_t, hrx_event_retain, hrx_event_release>;

// Forwards event timestamps to a real lane while observing or rejecting the
// publication flush. The lane owns the wrapper reference while installed.
struct EventFlushQueue {
  iree_hal_queue_t base;
  iree_hal_queue_t* target = nullptr;
  bool reject_flush = false;
  uint32_t flush_count = 0;

  static EventFlushQueue* Cast(iree_hal_queue_t* queue) {
    return reinterpret_cast<EventFlushQueue*>(queue);
  }

  static void Destroy(iree_hal_queue_t* queue) {
    EventFlushQueue* self = Cast(queue);
    iree_hal_queue_release(self->target);
    self->target = nullptr;
  }

  static iree_status_t Timestamp(iree_hal_queue_t* queue,
                                 iree_hal_semaphore_list_t waits,
                                 iree_hal_semaphore_list_t signals,
                                 iree_hal_buffer_t* target_buffer,
                                 iree_device_size_t target_offset,
                                 const iree_hal_queue_barriers_t* barriers,
                                 iree_hal_timestamp_flags_t flags) {
    return iree_hal_queue_timestamp(Cast(queue)->target, waits, signals,
                                    target_buffer, target_offset, barriers,
                                    flags);
  }

  static iree_status_t Flush(iree_hal_queue_t* queue) {
    EventFlushQueue* self = Cast(queue);
    ++self->flush_count;
    return self->reject_flush
               ? iree_make_status(IREE_STATUS_ABORTED,
                                  "injected event publication failure")
               : iree_hal_queue_flush(self->target);
  }

  void Initialize(iree_hal_queue_t* queue, bool reject) {
    static const iree_hal_queue_vtable_t vtable = {
        .destroy = Destroy,
        .timestamp = Timestamp,
        .flush = Flush,
    };
    target = queue;
    reject_flush = reject;
    iree_hal_queue_retain(target);
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    params.priority = iree_hal_queue_priority(target);
    params.placement = iree_hal_queue_placement(target);
    params.features = iree_hal_queue_features(target);
    params.execution_resources = iree_hal_queue_execution_resources(target);
    iree_hal_queue_initialize(iree_hal_queue_family(target), &params, &vtable,
                              &base);
  }
};

class StreamLaneTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const hrx_device_event_sink_t sink = {
        .fn = [](void*, const hrx_device_event_t*) {},
    };
    const hrx_runtime_options_t options = {.event_sink = sink};
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_runtime_create(&options, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(hrx_status_to_iree(status));
    device_ = hrx_device_group_get_device(group_, 0);
    primary_ = hrx_device_get_queue(device_, 0, 0);
    ASSERT_NE(primary_, nullptr);

    stream_ = CreateStream();
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_allocate(
        stream_.get(), sizeof(initial_values_), HRX_MEMORY_TYPE_DEVICE_LOCAL,
        HRX_BUFFER_USAGE_DEFAULT, target_.for_output())));
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_copy_h2d_linear(stream_.get(), initial_values_,
                                   target_.get(), 0, sizeof(initial_values_))));
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  }

  void TearDown() override {
    target_.reset();
    stream_.reset();
    hrx_device_group_release(group_);
  }

  stream_ptr CreateStream() {
    stream_ptr stream;
    IREE_EXPECT_OK(hrx_status_to_iree(
        hrx_stream_create(primary_, 0, stream.for_output())));
    return stream;
  }

  hrx_atomic_operation_t MakeWait() {
    return {
        .kind = HRX_ATOMIC_OPERATION_WAIT,
        .width = HRX_ATOMIC_WIDTH_32,
        .target = target_.get(),
        .params =
            {
                .wait =
                    {
                        .value = initial_values_[0],
                        .mask = UINT32_MAX,
                        .condition = HRX_ATOMIC_WAIT_CONDITION_EQUAL,
                    },
            },
    };
  }

  static hrx_stream_lane_t* ActiveLane(hrx_stream_t stream) {
    return reinterpret_cast<hrx_stream_lane_t*>(
        iree_atomic_load(&stream->lane, iree_memory_order_acquire));
  }

  hrx_device_group_t group_ = nullptr;
  hrx_device_t device_ = nullptr;
  hrx_queue_t primary_ = nullptr;
  stream_ptr stream_;
  buffer_ptr target_;
  uint32_t initial_values_[4] = {7, 11, 13, 17};
};

TEST_F(StreamLaneTest, ScalarAndRecordedBatchesShareOneTimeline) {
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .flags = HRX_ATOMIC_FLAG_RELEASE,
      .target = target_.get(),
      .params = {.store = {.value = 9}},
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &store)));

  hrx_atomic_operation_t operations[2] = {
      {
          .kind = HRX_ATOMIC_OPERATION_RMW,
          .width = HRX_ATOMIC_WIDTH_32,
          .target = target_.get(),
          .params =
              {
                  .rmw =
                      {
                          .operand = 5,
                          .operation = HRX_ATOMIC_RMW_OPERATION_ADD,
                      },
              },
      },
      {
          .kind = HRX_ATOMIC_OPERATION_RMW,
          .width = HRX_ATOMIC_WIDTH_32,
          .flags = HRX_ATOMIC_FLAG_ACQUIRE,
          .target = target_.get(),
          .params =
              {
                  .rmw =
                      {
                          .operand = 3,
                          .operation = HRX_ATOMIC_RMW_OPERATION_XOR,
                      },
              },
      },
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_atomic_batch(
      stream_.get(), IREE_ARRAYSIZE(operations), operations)));

  uint32_t result = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_d2h_linear(
      stream_.get(), target_.get(), 0, &result, sizeof(result))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result, (9u + 5u) ^ 3u);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

TEST_F(StreamLaneTest, InvalidBatchPreservesPendingStreamState) {
  buffer_ptr restricted;
  IREE_ASSERT_OK(hrx_buffer_create_from_hal(
      /*hal_buffer=*/nullptr, group_, HRX_MEMORY_TYPE_HOST_LOCAL,
      sizeof(uint32_t), /*device_ptr=*/nullptr, restricted.for_output()));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_barrier(stream_.get(), nullptr)));
  ASSERT_TRUE(stream_.get()->pending_full_barrier);
  const uint64_t timepoint = stream_.get()->timepoint;

  hrx_atomic_operation_t operations[2] = {
      {
          .kind = HRX_ATOMIC_OPERATION_STORE,
          .width = HRX_ATOMIC_WIDTH_32,
          .target = target_.get(),
          .params = {.store = {.value = 1}},
      },
      {
          .kind = HRX_ATOMIC_OPERATION_STORE,
          .width = 16,
          .target = target_.get(),
          .params = {.store = {.value = 2}},
      },
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_atomic_batch(
          stream_.get(), IREE_ARRAYSIZE(operations), operations)));
  EXPECT_TRUE(stream_.get()->pending_full_barrier);
  EXPECT_EQ(stream_.get()->timepoint, timepoint);

  operations[0].target_offset = target_.get()->size - 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        hrx_status_to_iree(hrx_stream_atomic_batch(
                            stream_.get(), 1, operations)));
  operations[0].target_offset = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_status_to_iree(hrx_stream_atomic_batch(
                            stream_.get(), 1, operations)));
  operations[0].target_offset = 0;
  operations[0].flags = HRX_ATOMIC_FLAG_ZERO_COMPUTE;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        hrx_status_to_iree(hrx_stream_atomic_batch(
                            stream_.get(), 1, operations)));
  operations[0].flags = HRX_ATOMIC_FLAG_NONE;
  operations[0].target = restricted.get();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_PERMISSION_DENIED,
                        hrx_status_to_iree(hrx_stream_atomic_batch(
                            stream_.get(), 1, operations)));

  EXPECT_TRUE(stream_.get()->pending_full_barrier);
  EXPECT_EQ(stream_.get()->timepoint, timepoint);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_flush(stream_.get())));
}

TEST_F(StreamLaneTest, AttachedLaneCarriesSubsequentCanonicalWork) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  const uint64_t wait_point = stream_.get()->timepoint;
  EXPECT_EQ(lane->tail, wait_point);

  uint32_t result = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_d2h_linear(
      stream_.get(), target_.get(), 0, &result, sizeof(result))));
  EXPECT_EQ(ActiveLane(stream_.get()), lane);
  EXPECT_EQ(lane->tail, wait_point + 1);
  EXPECT_EQ(lane->tail, stream_.get()->timepoint);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result, initial_values_[0]);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  hrx_stream_lane_family_t* family = hrx_stream_lane_family_lookup(
      device_, iree_hal_queue_family(primary_->hal_queue));
  ASSERT_NE(family->standby, nullptr);
  EXPECT_EQ(family->standby, lane);
}

TEST_F(StreamLaneTest, EventPointsAndPendingRecordingStayOnAttachedLane) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  const uint64_t wait_point = stream_.get()->timepoint;

  Event start;
  Event stop;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_event_create(device_, HRX_EVENT_FLAG_NONE, start.for_output())));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_event_create(device_, HRX_EVENT_FLAG_NONE, stop.for_output())));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_event_record(start.get(), stream_.get())));
  EXPECT_EQ(start.get()->point.semaphore,
            stream_.get()->semaphore->hal_semaphore);
  EXPECT_EQ(start.get()->point.value, wait_point + 1);
  EXPECT_EQ(start.get()->point.timestamp_family,
            iree_hal_queue_family(primary_->hal_queue));
  EXPECT_TRUE(start.get()->point.requires_independent_lane);
  EXPECT_EQ(lane->tail, start.get()->point.value);

  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_wait_event(stream_.get(), start.get())));
  EXPECT_EQ(lane->tail, start.get()->point.value);

  const uint32_t pattern = 29;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_fill_buffer_linear(
      stream_.get(), target_.get(), 0, sizeof(pattern), &pattern,
      sizeof(pattern))));
  ASSERT_NE(stream_.get()->pending_cb, nullptr);
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_event_record(stop.get(), stream_.get())));
  EXPECT_EQ(stream_.get()->pending_cb, nullptr);
  EXPECT_EQ(stop.get()->point.semaphore,
            stream_.get()->semaphore->hal_semaphore);
  EXPECT_EQ(stop.get()->point.value, start.get()->point.value + 2);
  EXPECT_EQ(stop.get()->point.timestamp_family,
            start.get()->point.timestamp_family);
  EXPECT_TRUE(stop.get()->point.requires_independent_lane);
  EXPECT_EQ(lane->tail, stop.get()->point.value);
  EXPECT_EQ(ActiveLane(stream_.get()), lane);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_event_synchronize(stop.get(), HRX_WAIT_FLAG_NONE)));
  bool complete = false;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_event_query(start.get(), &complete)));
  EXPECT_TRUE(complete);
  float milliseconds = 0.0f;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_event_elapsed_time(start.get(), stop.get(), &milliseconds)));
  EXPECT_GE(milliseconds, 0.0f);

  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_query(stream_.get(), &complete)));
  EXPECT_TRUE(complete);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->family->standby, lane);
}

TEST_F(StreamLaneTest, SynchronousAllocationRetiresAttachedLane) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  const uint64_t wait_point = stream_.get()->timepoint;

  buffer_ptr buffer;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_allocate(
      stream_.get(), sizeof(uint32_t), HRX_MEMORY_TYPE_DEVICE_LOCAL,
      HRX_BUFFER_USAGE_DEFAULT, buffer.for_output())));
  ASSERT_TRUE(buffer);
  EXPECT_EQ(stream_.get()->timepoint, wait_point + 1);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->family->standby, lane);
}

TEST_F(StreamLaneTest, SharedPrimaryProducerSatisfiesBlockedLane) {
  const uint32_t initial = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_h2d_linear(
      stream_.get(), &initial, target_.get(), 0, sizeof(initial))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));

  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  uint32_t result = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_d2h_linear(
      stream_.get(), target_.get(), 0, &result, sizeof(result))));
  EXPECT_EQ(ActiveLane(stream_.get()), lane);

  stream_ptr producer = CreateStream();
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = initial_values_[0]}},
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(producer.get(), 1, &store)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(producer.get(), HRX_WAIT_FLAG_NONE)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result, initial_values_[0]);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

TEST_F(StreamLaneTest, EventWaitKeepsTheSharedPrimaryAvailableForAProducer) {
  const uint32_t blocked_value = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_h2d_linear(
      stream_.get(), &blocked_value, target_.get(), 0, sizeof(blocked_value))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));

  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* producer_lane = ActiveLane(stream_.get());
  ASSERT_NE(producer_lane, nullptr);

  Event event;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_event_create(
      device_, HRX_EVENT_FLAG_DISABLE_TIMING, event.for_output())));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_event_record(event.get(), stream_.get())));
  ASSERT_TRUE(event.get()->point.requires_independent_lane);

  stream_ptr consumer = CreateStream();
  const uint32_t consumer_pattern = 31;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_fill_buffer_linear(
      consumer.get(), target_.get(), sizeof(uint32_t), sizeof(consumer_pattern),
      &consumer_pattern, sizeof(consumer_pattern))));
  ASSERT_NE(consumer.get()->pending_cb, nullptr);
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_wait_event(consumer.get(), event.get())));
  EXPECT_EQ(consumer.get()->pending_cb, nullptr);
  hrx_stream_lane_t* consumer_lane = ActiveLane(consumer.get());
  ASSERT_NE(consumer_lane, nullptr);
  EXPECT_NE(consumer_lane, producer_lane);

  // Both dependent streams are blocked on independent lanes, leaving the
  // shared primary queue available to publish the value that releases them.
  stream_ptr producer = CreateStream();
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = initial_values_[0]}},
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(producer.get(), 1, &store)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(producer.get(), HRX_WAIT_FLAG_NONE)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(consumer.get(), HRX_WAIT_FLAG_NONE)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(consumer.get()), nullptr);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

TEST_F(StreamLaneTest, CompletedEventPointDoesNotAcquireAnIndependentLane) {
  const uint32_t blocked_value = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_h2d_linear(
      stream_.get(), &blocked_value, target_.get(), 0, sizeof(blocked_value))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));

  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  ASSERT_NE(ActiveLane(stream_.get()), nullptr);

  Event event;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_event_create(
      device_, HRX_EVENT_FLAG_DISABLE_TIMING, event.for_output())));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_event_record(event.get(), stream_.get())));
  ASSERT_TRUE(event.get()->point.requires_independent_lane);

  stream_ptr producer = CreateStream();
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = initial_values_[0]}},
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(producer.get(), 1, &store)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(producer.get(), HRX_WAIT_FLAG_NONE)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));

  stream_ptr consumer = CreateStream();
  const uint64_t initial_timepoint = consumer.get()->timepoint;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_wait_event(consumer.get(), event.get())));
  EXPECT_EQ(consumer.get()->timepoint, initial_timepoint);
  EXPECT_EQ(ActiveLane(consumer.get()), nullptr);
}

TEST_F(StreamLaneTest, TimedEventPublishesItsExactIndependentLane) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream_.get());
  ASSERT_NE(lane, nullptr);

  EventFlushQueue queue;
  queue.Initialize(lane->queue, /*reject=*/false);
  iree_hal_queue_t* previous_queue = lane->queue;
  lane->queue = &queue.base;
  iree_hal_queue_release(previous_queue);
  hrx_stream_lane_unlock(lane);

  Event event;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_event_create(device_, HRX_EVENT_FLAG_NONE, event.for_output())));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_event_record(event.get(), stream_.get())));
  EXPECT_EQ(queue.flush_count, 1u);
  EXPECT_EQ(hrx_event_generation(event.get()), 1u);
  EXPECT_TRUE(event.get()->point.requires_independent_lane);

  lane = hrx_stream_lane_lock_active(stream_.get());
  ASSERT_NE(lane, nullptr);
  iree_hal_queue_retain(queue.target);
  lane->queue = queue.target;
  iree_hal_queue_release(&queue.base);
  hrx_stream_lane_unlock(lane);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
}

TEST_F(StreamLaneTest, EventFlushFailurePreservesAcceptedPoint) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream_.get());
  ASSERT_NE(lane, nullptr);

  EventFlushQueue queue;
  queue.Initialize(lane->queue, /*reject=*/true);
  iree_hal_queue_t* previous_queue = lane->queue;
  lane->queue = &queue.base;
  iree_hal_queue_release(previous_queue);
  hrx_stream_lane_unlock(lane);

  Event event;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_event_create(device_, HRX_EVENT_FLAG_NONE, event.for_output())));
  const uint64_t event_value = stream_.get()->timepoint + 1;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      hrx_status_to_iree(hrx_event_record(event.get(), stream_.get())));
  EXPECT_EQ(queue.flush_count, 1u);
  EXPECT_EQ(queue.target, nullptr);
  EXPECT_EQ(hrx_event_generation(event.get()), 1u);
  EXPECT_EQ(event.get()->point.semaphore,
            stream_.get()->semaphore->hal_semaphore);
  EXPECT_EQ(event.get()->point.value, event_value);
  EXPECT_EQ(stream_.get()->timepoint, event_value);
  EXPECT_TRUE(event.get()->point.requires_independent_lane);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        iree_status_clone(stream_.get()->terminal_status));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->queue, nullptr);
  EXPECT_EQ(lane->state, HRX_STREAM_LANE_STATE_EMPTY);
}

TEST_F(StreamLaneTest, BlockedWaitDoesNotCreateAStreamReleaseCycle) {
  const uint32_t initial = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_h2d_linear(
      stream_.get(), &initial, target_.get(), 0, sizeof(initial))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));

  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);

  stream_ptr producer = CreateStream();
  ASSERT_TRUE(producer);
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = initial_values_[0]}},
  };

  iree_notification_t release_started_notification;
  iree_notification_initialize(&release_started_notification);
  std::atomic<bool> release_started{false};
  hrx_stream_t blocked_stream = stream_.release();
  hrx_semaphore_t blocked_timeline = blocked_stream->semaphore;
  hrx_semaphore_retain(blocked_timeline);
  std::thread releaser([&] {
    release_started.store(true, std::memory_order_release);
    iree_notification_post(&release_started_notification, IREE_ALL_WAITERS);
    hrx_stream_release(blocked_stream);
  });
  iree_notification_await(
      &release_started_notification,
      [](void* user_data) {
        return static_cast<std::atomic<bool>*>(user_data)->load(
            std::memory_order_acquire);
      },
      &release_started, iree_infinite_timeout());

  iree_status_t producer_status =
      hrx_status_to_iree(hrx_stream_atomic_batch(producer.get(), 1, &store));
  if (iree_status_is_ok(producer_status)) {
    producer_status = hrx_status_to_iree(
        hrx_stream_synchronize(producer.get(), HRX_WAIT_FLAG_NONE));
  }
  if (!iree_status_is_ok(producer_status)) {
    iree_hal_semaphore_fail(blocked_timeline->hal_semaphore,
                            iree_status_clone(producer_status));
  }
  releaser.join();
  iree_notification_deinitialize(&release_started_notification);
  hrx_semaphore_release(blocked_timeline);
  IREE_EXPECT_OK(producer_status);

  EXPECT_EQ(lane->state, HRX_STREAM_LANE_STATE_STANDBY);
  EXPECT_EQ(lane->family->standby, lane);
}

TEST_F(StreamLaneTest, RepeatedWaitsUseOneLaneAndCanonicalTimeline) {
  hrx_stream_lane_family_t* family = hrx_stream_lane_family_lookup(
      device_, iree_hal_queue_family(primary_->hal_queue));
  ASSERT_NE(family, nullptr);
  ASSERT_EQ(family->shell_count, 1u);
  ASSERT_TRUE(family->shells->embedded);
  iree_hal_semaphore_t* const timeline =
      stream_.get()->semaphore->hal_semaphore;

  hrx_stream_lane_t* selected_lane = nullptr;
  iree_hal_queue_t* selected_queue = nullptr;
  for (int i = 0; i < 300; ++i) {
    SCOPED_TRACE(i);
    hrx_atomic_operation_t wait = MakeWait();
    IREE_ASSERT_OK(
        hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
    hrx_stream_lane_t* lane = ActiveLane(stream_.get());
    ASSERT_NE(lane, nullptr);
    ASSERT_NE(lane->queue, nullptr);
    if (!selected_lane) {
      selected_lane = lane;
      selected_queue = lane->queue;
    }
    EXPECT_EQ(lane, selected_lane);
    EXPECT_EQ(lane->queue, selected_queue);
    EXPECT_EQ(stream_.get()->semaphore->hal_semaphore, timeline);
    EXPECT_EQ(lane->tail, stream_.get()->timepoint);
  }
  EXPECT_EQ(family->shell_count, 1u);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(family->standby, selected_lane);
}

TEST_F(StreamLaneTest, OnlyOneCompletedLaneRemainsStandby) {
  stream_ptr first = CreateStream();
  stream_ptr second = CreateStream();
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(first.get(), 1, &wait)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(second.get(), 1, &wait)));
  hrx_stream_lane_t* first_lane = ActiveLane(first.get());
  hrx_stream_lane_t* second_lane = ActiveLane(second.get());
  ASSERT_NE(first_lane, nullptr);
  ASSERT_NE(second_lane, nullptr);
  ASSERT_NE(first_lane, second_lane);
  ASSERT_NE(first_lane->queue, second_lane->queue);
  hrx_stream_lane_family_t* family = first_lane->family;
  ASSERT_EQ(second_lane->family, family);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(first.get(), HRX_WAIT_FLAG_NONE)));
  ASSERT_EQ(family->standby, first_lane);
  ASSERT_NE(first_lane->queue, nullptr);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(second.get(), HRX_WAIT_FLAG_NONE)));

  EXPECT_EQ(family->standby, first_lane);
  EXPECT_NE(first_lane->queue, nullptr);
  EXPECT_EQ(second_lane->queue, nullptr);
  EXPECT_EQ(second_lane->state, HRX_STREAM_LANE_STATE_EMPTY);
  uint32_t queue_bearing_shell_count = 0;
  for (hrx_stream_lane_t* lane = family->shells; lane; lane = lane->next) {
    queue_bearing_shell_count += lane->queue != nullptr;
  }
  EXPECT_EQ(queue_bearing_shell_count, 1u);
}

TEST_F(StreamLaneTest, CompletedWaitLaneRecyclesAcrossLiveStreams) {
  hrx_stream_lane_family_t* family = hrx_stream_lane_family_lookup(
      device_, iree_hal_queue_family(primary_->hal_queue));
  ASSERT_NE(family, nullptr);
  ASSERT_TRUE(family->supports_independent_wait);
  ASSERT_EQ(family->shell_count, 1u);
  ASSERT_TRUE(family->shells->embedded);

  iree_hal_queue_t* reused_queue = nullptr;
  std::vector<stream_ptr> streams;
  streams.reserve(300);
  for (int i = 0; i < 300; ++i) {
    SCOPED_TRACE(i);
    streams.push_back(CreateStream());
    hrx_atomic_operation_t wait = MakeWait();
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_atomic_batch(streams.back().get(), 1, &wait)));
    hrx_stream_lane_t* lane = ActiveLane(streams.back().get());
    ASSERT_NE(lane, nullptr);
    ASSERT_NE(lane->queue, nullptr);
    if (!reused_queue) {
      reused_queue = lane->queue;
    }
    EXPECT_EQ(lane->queue, reused_queue);
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_synchronize(streams.back().get(), HRX_WAIT_FLAG_NONE)));
    EXPECT_EQ(ActiveLane(streams.back().get()), nullptr);
    ASSERT_NE(family->standby, nullptr);
    EXPECT_EQ(family->standby->queue, reused_queue);
  }
  EXPECT_EQ(family->shell_count, 1u);
}

TEST_F(StreamLaneTest, CapacityPressureTransfersACompletedAttachedLane) {
  stream_ptr first = CreateStream();
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(first.get(), 1, &wait)));
  hrx_stream_lane_t* first_lane = ActiveLane(first.get());
  ASSERT_NE(first_lane, nullptr);
  IREE_ASSERT_OK(iree_hal_semaphore_wait(
      first.get()->semaphore->hal_semaphore, first.get()->timepoint,
      iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));
  EXPECT_EQ(ActiveLane(first.get()), first_lane);

  hrx_queue_family_info_t family_info;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_device_query_queue_family(device_, 0, &family_info)));
  ASSERT_GT(family_info.maximum_queue_count,
            family_info.provisioned_queue_count);
  const uint32_t remaining =
      family_info.maximum_queue_count - family_info.provisioned_queue_count - 1;
  std::vector<queue_ptr> capacity;
  capacity.reserve(remaining);
  for (uint32_t i = 0; i < remaining; ++i) {
    capacity.emplace_back();
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_queue_acquire(device_, 0, nullptr, capacity.back().for_output())));
  }
  queue_ptr unavailable;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        hrx_status_to_iree(hrx_queue_acquire(
                            device_, 0, nullptr, unavailable.for_output())));

  stream_ptr second = CreateStream();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(second.get(), 1, &wait)));
  EXPECT_EQ(ActiveLane(first.get()), nullptr);
  EXPECT_EQ(ActiveLane(second.get()), first_lane);
  hrx_stream_lane_family_t* family = first_lane->family;
  EXPECT_EQ(family->shell_count, 2u);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(second.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(family->standby, first_lane);

  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = 23}},
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(first.get(), 1, &store)));
  EXPECT_EQ(ActiveLane(first.get()), nullptr);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(first.get(), HRX_WAIT_FLAG_NONE)));
}

TEST_F(StreamLaneTest, FailedCanonicalObservationDestroysLaneQueue) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);

  iree_hal_semaphore_fail(
      stream_.get()->semaphore->hal_semaphore,
      iree_make_status(IREE_STATUS_ABORTED, "injected canonical failure"));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      hrx_status_to_iree(hrx_stream_wait(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->queue, nullptr);
  EXPECT_EQ(lane->state, HRX_STREAM_LANE_STATE_EMPTY);
  EXPECT_EQ(lane->family->standby, nullptr);
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = 19}},
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &store)));
}

TEST_F(StreamLaneTest, TransientWaitFailureKeepsAnIncompleteLaneAttached) {
  const uint32_t initial = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_h2d_linear(
      stream_.get(), &initial, target_.get(), 0, sizeof(initial))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));

  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  hrx_stream_observe_wait_result(
      stream_.get(), iree_status_from_code(IREE_STATUS_DEADLINE_EXCEEDED));
  EXPECT_EQ(ActiveLane(stream_.get()), lane);
  IREE_EXPECT_OK(iree_status_clone(stream_.get()->terminal_status));

  stream_ptr producer = CreateStream();
  hrx_atomic_operation_t store = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = target_.get(),
      .params = {.store = {.value = initial_values_[0]}},
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(producer.get(), 1, &store)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(producer.get(), HRX_WAIT_FLAG_NONE)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->family->standby, lane);
}

TEST_F(StreamLaneTest,
       EarlierSuccessfulObservationKeepsLaneForLaterAcceptedTail) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  const uint64_t observed_value = stream_.get()->timepoint;
  IREE_ASSERT_OK(iree_hal_semaphore_wait(
      stream_.get()->semaphore->hal_semaphore, observed_value,
      iree_infinite_timeout(), IREE_ASYNC_WAIT_FLAG_NONE));

  const uint32_t pattern = 29;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_fill_buffer_linear(
      stream_.get(), target_.get(), sizeof(uint32_t), sizeof(pattern), &pattern,
      sizeof(pattern))));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_flush(stream_.get())));
  ASSERT_GT(stream_.get()->timepoint, observed_value);
  EXPECT_EQ(lane->tail, stream_.get()->timepoint);

  // A frontend wait drops its mutex around the host wait. A producer may
  // publish this later tail before the waiter reacquires that mutex to report
  // success for its exact snapshot.
  hrx_stream_observe_wait_result_at(stream_.get(), observed_value,
                                    iree_ok_status());
  EXPECT_EQ(ActiveLane(stream_.get()), lane);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

TEST_F(StreamLaneTest, PostAcceptancePublicationFailureDestroysLaneQueue) {
  hrx_atomic_operation_t wait = MakeWait();
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream_.get());
  ASSERT_NE(lane, nullptr);

  hrx_stream_submission_t submission;
  IREE_ASSERT_OK(hrx_stream_submission_prepare_with_locked_lane(
      stream_.get(), lane, /*attaches_lane=*/false, &submission));
  IREE_ASSERT_OK(iree_hal_queue_barrier(
      submission.queue, hrx_stream_submission_waits(&submission),
      hrx_stream_submission_signals(&submission), /*barriers=*/nullptr,
      IREE_HAL_QUEUE_BARRIER_FLAG_NONE));
  hrx_stream_submission_publish_keep_lane_locked(stream_.get(), &submission);
  iree_status_t failure =
      iree_make_status(IREE_STATUS_ABORTED, "injected publication failure");
  hrx_stream_submission_fail_after_publish(stream_.get(), &submission, failure);
  iree_status_free(failure);

  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->queue, nullptr);
  EXPECT_EQ(lane->state, HRX_STREAM_LANE_STATE_EMPTY);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        iree_status_clone(stream_.get()->terminal_status));
  uint64_t value = 0;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        iree_hal_semaphore_query(
                            stream_.get()->semaphore->hal_semaphore, &value));
}

}  // namespace
