// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "common/context.h"
#include "common/device.h"
#include "common/event.h"
#include "common/graph.h"
#include "common/host_callback.h"
#include "common/hrx_bridge.h"
#include "common/stream.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/device.h"
#include "libhrx/src/libhrx/queue.h"
#include "libhrx/src/libhrx/stream.h"
#include "libhrx/src/libhrx/timeline_semaphore.h"

namespace {

void SetFlag(void* data) {
  static_cast<std::atomic<bool>*>(data)->store(true, std::memory_order_release);
}

// Runs |cleanup| when it leaves scope. A test body builds its handles across a
// run of fatal assertions and a fatal assertion returns from the body, so the
// releases have to sit somewhere that return cannot skip.
template <typename Cleanup>
class ScopeExit {
 public:
  explicit ScopeExit(Cleanup cleanup) : cleanup_(std::move(cleanup)) {}
  ~ScopeExit() { cleanup_(); }
  ScopeExit(const ScopeExit&) = delete;
  ScopeExit& operator=(const ScopeExit&) = delete;

 private:
  // Called once, when this object is destroyed.
  Cleanup cleanup_;
};
// Required despite matching the implicit guide: clang builds this file with
// -Wctad-maybe-unsupported under -Werror, and that warning fires wherever a
// template's arguments are deduced and the template declares no guide of its
// own. A guard deduces because its cleanup is a lambda, whose type no
// declaration can spell.
template <typename Cleanup>
ScopeExit(Cleanup) -> ScopeExit<Cleanup>;

struct GraphLaunchObservation {
  // Guards every phase field below.
  std::mutex mutex;
  // Notifies the test whenever one of the observed phases changes.
  std::condition_variable notification;
  // True after the queue wrapper injects the later submission rejection.
  bool later_call_rejected = false;
  // Number of accepted host calls that reached the user callback.
  int prefix_call_count = 0;
  // True after the graph launch returns to its calling thread.
  bool launch_returned = false;
};

void ObserveGraphLaunchPrefix(void* user_data) {
  auto* observation = static_cast<GraphLaunchObservation*>(user_data);
  {
    std::lock_guard<std::mutex> lock(observation->mutex);
    ++observation->prefix_call_count;
  }
  observation->notification.notify_all();
}

struct RejectGraphQueue {
  // Base queue interface exposed to the graph executor.
  iree_hal_queue_t base;
  // Retained queue receiving submissions accepted by this wrapper.
  iree_hal_queue_t* target = nullptr;
  // Gate appended to the first accepted host call.
  iree_hal_semaphore_t* first_call_gate = nullptr;
  // Required value of |first_call_gate|.
  uint64_t first_call_gate_value = 0;
  // Shared test phase observation.
  GraphLaunchObservation* observation = nullptr;
  // Zero-based call to reject once; later retry calls reach the real queue.
  int rejected_call_index = 1;
  // Zero-based command-buffer execution to reject once, or -1 for none.
  int rejected_execute_index = -1;
  // Zero-based barrier to reject once, or -1 for none.
  int rejected_barrier_index = -1;
  // Reports a publication failure after forwarding accepted work.
  bool fail_flush = false;
  // Number of command buffers presented to this wrapper.
  std::atomic<int> execute_count = 0;
  // Number of barriers presented to this wrapper.
  std::atomic<int> barrier_count = 0;
  // Number of host calls presented to this wrapper.
  std::atomic<int> host_call_count = 0;
  // Number of host calls accepted by the target queue.
  std::atomic<int> accepted_host_call_count = 0;
};

RejectGraphQueue* CastRejectGraphQueue(iree_hal_queue_t* base_queue) {
  return reinterpret_cast<RejectGraphQueue*>(base_queue);
}

void DestroyRejectGraphQueue(iree_hal_queue_t* base_queue) {
  auto* queue = CastRejectGraphQueue(base_queue);
  iree_hal_queue_release(queue->target);
  queue->target = nullptr;
}

iree_status_t RejectGraphQueueBarrier(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_queue_barrier_flags_t flags) {
  auto* queue = CastRejectGraphQueue(base_queue);
  if (queue->barrier_count.fetch_add(1, std::memory_order_acq_rel) ==
      queue->rejected_barrier_index) {
    return iree_make_status(IREE_STATUS_ABORTED, "injected barrier rejection");
  }
  return iree_hal_queue_barrier(queue->target, wait_semaphore_list,
                                signal_semaphore_list, barriers, flags);
}

iree_status_t RejectGraphSubmission(RejectGraphQueue* queue) {
  {
    std::lock_guard<std::mutex> lock(queue->observation->mutex);
    queue->observation->later_call_rejected = true;
  }
  queue->observation->notification.notify_all();
  return iree_make_status(IREE_STATUS_ABORTED,
                          "injected later graph block rejection");
}

iree_status_t RejectGraphQueueExecute(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_queue_execute_flags_t flags) {
  auto* queue = CastRejectGraphQueue(base_queue);
  const int execute_index = queue->execute_count.fetch_add(1);
  if (execute_index == queue->rejected_execute_index) {
    return RejectGraphSubmission(queue);
  }
  return iree_hal_queue_execute(queue->target, wait_semaphore_list,
                                signal_semaphore_list, command_buffer,
                                binding_table, flags);
}

iree_status_t RejectGraphQueueHostCall(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_host_call_t call, const uint64_t args[4],
    iree_hal_host_call_flags_t flags) {
  auto* queue = CastRejectGraphQueue(base_queue);
  const int call_index =
      queue->host_call_count.fetch_add(1, std::memory_order_acq_rel);
  if (call_index == queue->rejected_call_index) {
    return RejectGraphSubmission(queue);
  }
  if (call_index != 0 || !queue->first_call_gate) {
    iree_status_t status =
        iree_hal_queue_host_call(queue->target, wait_semaphore_list,
                                 signal_semaphore_list, call, args, flags);
    if (iree_status_is_ok(status)) {
      queue->accepted_host_call_count.fetch_add(1, std::memory_order_acq_rel);
    }
    return status;
  }
  if (wait_semaphore_list.count >= 4) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "injected queue wait capacity exceeded");
  }

  std::array<iree_hal_semaphore_t*, 4> wait_semaphores = {};
  std::array<uint64_t, 4> wait_values = {};
  for (iree_host_size_t i = 0; i < wait_semaphore_list.count; ++i) {
    wait_semaphores[i] = wait_semaphore_list.semaphores[i];
    wait_values[i] = wait_semaphore_list.payload_values[i];
  }
  wait_semaphores[wait_semaphore_list.count] = queue->first_call_gate;
  wait_values[wait_semaphore_list.count] = queue->first_call_gate_value;
  const iree_hal_semaphore_list_t gated_waits = {
      .count = wait_semaphore_list.count + 1,
      .semaphores = wait_semaphores.data(),
      .payload_values = wait_values.data(),
  };
  iree_status_t status = iree_hal_queue_host_call(
      queue->target, gated_waits, signal_semaphore_list, call, args, flags);
  if (iree_status_is_ok(status)) {
    queue->accepted_host_call_count.fetch_add(1, std::memory_order_acq_rel);
  }
  return status;
}

iree_status_t RejectGraphQueueFlush(iree_hal_queue_t* base_queue) {
  auto* queue = CastRejectGraphQueue(base_queue);
  IREE_RETURN_IF_ERROR(iree_hal_queue_flush(queue->target));
  return queue->fail_flush ? iree_make_status(IREE_STATUS_ABORTED,
                                              "injected publication failure")
                           : iree_ok_status();
}

const iree_hal_queue_vtable_t kRejectGraphQueueVtable = {
    .destroy = DestroyRejectGraphQueue,
    .barrier = RejectGraphQueueBarrier,
    .execute = RejectGraphQueueExecute,
    .host_call = RejectGraphQueueHostCall,
    .query_dispatch_concurrency = nullptr,
    .dispatch = nullptr,
    .atomic_wait = nullptr,
    .atomic_store = nullptr,
    .atomic_rmw = nullptr,
    .timestamp = nullptr,
    .flush = RejectGraphQueueFlush,
    .alloca = nullptr,
    .dealloca = nullptr,
    .transfer = nullptr,
    .read = nullptr,
    .write = nullptr,
};

void InitializeRejectGraphQueue(iree_hal_queue_t* target,
                                GraphLaunchObservation* observation,
                                RejectGraphQueue* out_queue) {
  out_queue->target = target;
  out_queue->observation = observation;
  iree_hal_queue_retain(target);
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  params.priority = iree_hal_queue_priority(target);
  params.features = iree_hal_queue_features(target);
  params.execution_resources = iree_hal_queue_execution_resources(target);
  iree_hal_queue_initialize(iree_hal_queue_family(target), &params,
                            &kRejectGraphQueueVtable, &out_queue->base);
}

iree_hal_queue_t* ReplaceGraphExecTestQueue(iree_hal_streaming_stream_t* stream,
                                            iree_hal_queue_t* replacement) {
  iree_slim_mutex_lock(&stream->mutex);
  hrx_queue_t queue = hrx_stream_get_queue(stream->hrx_stream);
  iree_hal_queue_t* previous = stream->hrx_stream->hal_queue;
  IREE_ASSERT(queue->hal_queue == previous);
  stream->hrx_stream->hal_queue = replacement;
  queue->hal_queue = replacement;
  iree_slim_mutex_unlock(&stream->mutex);
  return previous;
}

uint64_t StreamPosition(iree_hal_streaming_stream_t* stream) {
  iree_slim_mutex_lock(&stream->mutex);
  hrx_timeline_point_t position = {};
  IREE_EXPECT_OK(HRX_CALL(
      hrx_stream_get_timeline_position(stream->hrx_stream, &position)));
  iree_slim_mutex_unlock(&stream->mutex);
  return position.value;
}

iree_hal_semaphore_t* StreamTimeline(iree_hal_streaming_stream_t* stream) {
  return stream->hrx_stream->semaphore->hal_semaphore;
}

class GraphSubmissionTestBase : public ::testing::Test {
 protected:
  // Owns the task device and its runtime through fixture cleanup.
  hrx_device_group_t group_ = nullptr;
  // Real Task inventory used to exercise dynamic placement under pressure.
  hrx_queue_family_info_t family_ = {};

  void SetUp() override {
    iree_hal_streaming_host_callback_queue_initialize(iree_allocator_system(),
                                                      &host_callbacks_);
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(HRX_CALL(
        hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(HRX_CALL(status));
    hrx_device_t hrx_device = hrx_device_group_get_device(group_, 0);

    // Stands in for the registry entry global initialization builds around an
    // enumerated accelerator: contexts take their HAL device from the entry and
    // graphs carve their node storage out of its block pool.
    memset(&device_entry_, 0, sizeof(device_entry_));
    device_entry_.hrx_device = hrx_device;
    device_entry_.hal_device = hrx_device_hal(hrx_device);
    IREE_ASSERT_OK(iree_hal_streaming_device_initialize_queue_pool(
        &device_entry_, iree_allocator_system()));
    device_entry_.host_callbacks = &host_callbacks_;
    iree_slim_mutex_initialize(&device_entry_.primary_context_mutex);
    iree_slim_mutex_initialize(&device_entry_.graph_memory_mutex);
    iree_arena_block_pool_initialize(/*block_size=*/64 * 1024,
                                     iree_allocator_system(),
                                     &device_entry_.block_pool);

    iree_hal_streaming_context_flags_t context_flags = {
        .scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO,
    };
    IREE_ASSERT_OK(iree_hal_streaming_context_create(
        &device_entry_, context_flags, iree_allocator_system(), &context_));
    IREE_ASSERT_OK(HRX_CALL(hrx_device_query_queue_family(
        hrx_device, hrx_queue_get_family_ordinal(context_->hrx_queue),
        &family_)));
    // The registry keeps each provisioned queue occupied through teardown.
    // Install the fault wrapper only on a privately owned dynamic queue.
    for (uint32_t i = 0; i < family_.provisioned_queue_count; ++i) {
      iree_hal_streaming_stream_release(stream_);
      IREE_ASSERT_OK(iree_hal_streaming_stream_create(
          context_, /*queue_params=*/nullptr,
          IREE_HAL_STREAMING_STREAM_FLAG_NONE, /*priority=*/0,
          iree_allocator_system(), &stream_));
    }
    ASSERT_GE(stream_->queue_lease.slot_ordinal,
              family_.provisioned_queue_count);
  }

  void TearDown() override {
    if (context_) {
      iree_status_t status = iree_hal_streaming_context_synchronize(context_);
      if (expect_context_failure_) {
        IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED, status);
      } else {
        IREE_EXPECT_OK(status);
      }
    }
    iree_hal_streaming_stream_release(stream_);
    iree_hal_streaming_context_release(context_);
    iree_hal_streaming_host_callback_queue_stop(&host_callbacks_);
    iree_hal_streaming_queue_pool_release(device_entry_.queue_pool);
    iree_arena_block_pool_deinitialize(&device_entry_.block_pool);
    iree_slim_mutex_deinitialize(&device_entry_.graph_memory_mutex);
    iree_slim_mutex_deinitialize(&device_entry_.primary_context_mutex);
    hrx_device_group_release(group_);
    group_ = nullptr;
    iree_hal_streaming_host_callback_queue_deinitialize(&host_callbacks_);
  }

  // Explicit frontend-owned callout service borrowed by the test device entry.
  iree_hal_streaming_host_callback_queue_t host_callbacks_ = {};
  // Registry entry backing |context_|; outlives every context created from it.
  iree_hal_streaming_device_t device_entry_ = {};
  // Context owning the graphs, events, and streams each test builds.
  iree_hal_streaming_context_t* context_ = nullptr;
  // Stream every launch submits on.
  iree_hal_streaming_stream_t* stream_ = nullptr;
  // True after the test terminally fails the fixture stream.
  bool expect_context_failure_ = false;
  // Rejected suffix marker, fixture-owned through teardown.
  std::atomic<bool> stream_marker_ran_{false};
  // Callback and launch observations shared across the gated submissions.
  GraphLaunchObservation launch_observation_;
};

class GraphSubmissionTest
    : public GraphSubmissionTestBase,
      public ::testing::WithParamInterface<std::tuple<int, bool, bool, bool>> {
};

TEST_F(GraphSubmissionTestBase,
       RejectedFirstBlockPreservesStreamAndExecutable) {
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  RejectGraphQueue fault_queue = {};
  iree_hal_queue_t* original_queue = nullptr;
  bool wrapper_installed = false;
  ScopeExit release_handles([&] {
    if (wrapper_installed) {
      iree_hal_queue_t* installed_queue =
          ReplaceGraphExecTestQueue(stream_, original_queue);
      iree_hal_queue_release(installed_queue);
    }
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(graph);
  });

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, nullptr, 0, &SetFlag, &stream_marker_ran_, nullptr));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec));

  original_queue = stream_->hrx_stream->hal_queue;
  InitializeRejectGraphQueue(original_queue, &launch_observation_,
                             &fault_queue);
  EXPECT_EQ(original_queue,
            ReplaceGraphExecTestQueue(stream_, &fault_queue.base));
  wrapper_installed = true;
  fault_queue.rejected_call_index = 0;

  const uint64_t initial_pending_value = StreamPosition(stream_);
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR, launch_result);
  EXPECT_EQ(StreamPosition(stream_), initial_pending_value);
  EXPECT_EQ(
      fault_queue.accepted_host_call_count.load(std::memory_order_acquire), 0);

  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS, launch_result);
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_TRUE(stream_marker_ran_.load(std::memory_order_acquire));
}

TEST_F(GraphSubmissionTestBase, OnlyAnAcceptedWaitOwnsTheEventDependency) {
  iree_hal_streaming_event_t* event = nullptr;
  hrx_semaphore_t gate = nullptr;
  RejectGraphQueue queue = {};
  iree_hal_queue_t* original = nullptr;
  ScopeExit cleanup([&] {
    if (gate) {
      IREE_EXPECT_OK(HRX_CALL(hrx_semaphore_signal(gate, 1)));
      hrx_semaphore_release(gate);
    }
    if (original) {
      iree_hal_queue_release(ReplaceGraphExecTestQueue(stream_, original));
    }
    iree_hal_streaming_event_release(event);
  });
  auto* source = context_->default_stream;
  IREE_ASSERT_OK(
      HRX_CALL(hrx_semaphore_create(device_entry_.hrx_device, 0, &gate)));
  uint64_t value = 1;
  IREE_ASSERT_OK(iree_hal_streaming_stream_wait_semaphores(
      source, {1, &gate->hal_semaphore, &value}));
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &event));
  IREE_ASSERT_OK(iree_hal_streaming_event_record(
      event, source, /*capture_external_record=*/false));
  const uint64_t source_value = StreamPosition(source);

  InitializeRejectGraphQueue(stream_->hrx_stream->hal_queue,
                             &launch_observation_, &queue);
  original = ReplaceGraphExecTestQueue(stream_, &queue.base);
  IREE_ASSERT_OK(HRX_CALL(hrx_stream_barrier(stream_->hrx_stream, nullptr)));
  queue.rejected_barrier_index = 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        iree_hal_streaming_stream_wait_event(
                            stream_, event, /*capture_external_wait=*/false));
  EXPECT_EQ(StreamPosition(stream_), 1u);
  EXPECT_FALSE(iree_hal_streaming_stream_has_memory_reuse_dependency(
      stream_, source->stream_id, source_value));
  EXPECT_FALSE(
      iree_hal_streaming_queue_lease_is_isolated(&stream_->queue_lease));

  // The retry accepts the join and then fails to flush. Its exact point and
  // dependency remain valid, and the primary must never be offered for reuse.
  queue.fail_flush = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        iree_hal_streaming_stream_wait_event(
                            stream_, event, /*capture_external_wait=*/false));
  expect_context_failure_ = true;
  EXPECT_EQ(StreamPosition(stream_), 2u);
  EXPECT_TRUE(iree_hal_streaming_stream_has_memory_reuse_dependency(
      stream_, source->stream_id, source_value));
  IREE_ASSERT_OK(HRX_CALL(hrx_semaphore_signal(gate, 1)));
  hrx_semaphore_release(gate);
  gate = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        HRX_CALL(hrx_stream_synchronize(stream_->hrx_stream,
                                                        HRX_WAIT_FLAG_NONE)));
  iree_hal_streaming_queue_lease_t next = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(
      device_entry_.queue_pool, nullptr, nullptr, &next));
  EXPECT_TRUE(
      iree_hal_streaming_queue_lease_is_isolated(&stream_->queue_lease));
  iree_hal_streaming_queue_lease_release(&next);
}

class IsolatedGraphSubmissionTest : public GraphSubmissionTestBase,
                                    public ::testing::WithParamInterface<bool> {
};

TEST_P(IsolatedGraphSubmissionTest,
       RejectedSuffixHoldsIsolatedQueueThroughBothOwners) {
  const bool stream_first = GetParam();
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  iree_hal_streaming_event_t* event = nullptr;
  iree_hal_streaming_event_t* replacement = nullptr;
  hrx_semaphore_t gate = nullptr;
  std::vector<iree_hal_streaming_queue_lease_t> pressure(
      family_.maximum_queue_count, IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY);
  RejectGraphQueue fault_queue = {};
  iree_hal_queue_t* original_queue = nullptr;
  bool wrapper_installed = false;
  auto unblock = [&] {
    if (gate) {
      IREE_EXPECT_OK(HRX_CALL(hrx_semaphore_signal(gate, 1)));
      hrx_semaphore_release(gate);
      gate = nullptr;
    }
  };
  ScopeExit release_handles([&] {
    unblock();
    for (auto& lease : pressure) {
      iree_hal_streaming_queue_lease_release(&lease);
    }
    if (wrapper_installed) {
      iree_hal_queue_t* installed_queue =
          ReplaceGraphExecTestQueue(stream_, original_queue);
      iree_hal_queue_release(installed_queue);
    }
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_event_release(replacement);
    iree_hal_streaming_event_release(event);
  });

  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &event));
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &replacement));
  IREE_ASSERT_OK(
      HRX_CALL(hrx_semaphore_create(device_entry_.hrx_device, 0, &gate)));
  IREE_ASSERT_OK(HRX_CALL(
      hrx_stream_wait_on(context_->default_stream->hrx_stream, {gate, 1})));
  IREE_ASSERT_OK(
      iree_hal_streaming_event_record(replacement, context_->default_stream,
                                      /*capture_external_record=*/false));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* wait_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_event_node(
      graph, nullptr, 0, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT,
      replacement, &wait_node));
  iree_hal_streaming_graph_node_t* record_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_event_node(
      graph, &wait_node, 1, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD,
      event, &record_node));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, &record_node, 1, &SetFlag, &stream_marker_ran_, nullptr));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec));

  original_queue = stream_->hrx_stream->hal_queue;
  InitializeRejectGraphQueue(original_queue, &launch_observation_,
                             &fault_queue);
  EXPECT_EQ(original_queue,
            ReplaceGraphExecTestQueue(stream_, &fault_queue.base));
  wrapper_installed = true;
  fault_queue.rejected_call_index = 0;

  const uint64_t initial_pending_value = StreamPosition(stream_);
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR, launch_result);
  EXPECT_EQ(fault_queue.barrier_count.load(std::memory_order_acquire), 2);
  EXPECT_EQ(
      fault_queue.accepted_host_call_count.load(std::memory_order_acquire), 0);
  EXPECT_EQ(StreamPosition(stream_), initial_pending_value);
  expect_context_failure_ = true;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_streaming_graph_exec_set_event_node_event(
          exec, record_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD,
          replacement));
  EXPECT_FALSE(stream_marker_ran_.load(std::memory_order_acquire));
  iree_hal_streaming_recorded_point_t point = {};
  iree_hal_streaming_event_acquire_recorded_point(event, &point);
  EXPECT_TRUE(point.requires_independent_queue);
  iree_hal_streaming_event_release_recorded_point(&point);
  bool complete = true;
  IREE_ASSERT_OK(HRX_CALL(hrx_event_query(event->hrx_event, &complete)));
  EXPECT_FALSE(complete);
  EXPECT_TRUE(
      iree_hal_streaming_queue_lease_is_isolated(&stream_->queue_lease));
  EXPECT_FALSE(hrx_stream_has_lane(stream_->hrx_stream));
  iree_hal_queue_release(ReplaceGraphExecTestQueue(stream_, original_queue));
  wrapper_installed = false;

  const uint32_t ordinal = stream_->queue_lease.slot_ordinal;
  auto release_stream = [&] {
    iree_hal_streaming_context_unregister_stream(context_, stream_);
    iree_hal_streaming_stream_release(stream_);
    stream_ = nullptr;
    expect_context_failure_ = false;
  };
  auto release_exec = [&] {
    unblock();
    IREE_ASSERT_OK(iree_hal_streaming_graph_exec_destroy_handle(exec));
    exec = nullptr;
  };
  if (stream_first) {
    release_stream();
  } else {
    release_exec();
  }
  // Either the outstanding prefix or the terminal stream still owns the slot.
  for (auto& lease : pressure) {
    IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(
        device_entry_.queue_pool, nullptr, nullptr, &lease));
    EXPECT_NE(ordinal, lease.slot_ordinal);
  }
  if (stream_first) {
    release_exec();
  } else {
    release_stream();
  }
  IREE_ASSERT_OK(HRX_CALL(hrx_event_query(event->hrx_event, &complete)));
  EXPECT_TRUE(complete);
  iree_hal_streaming_queue_lease_t next = IREE_HAL_STREAMING_QUEUE_LEASE_EMPTY;
  IREE_ASSERT_OK(iree_hal_streaming_queue_pool_acquire(
      device_entry_.queue_pool, nullptr, nullptr, &next));
  EXPECT_EQ(ordinal, next.slot_ordinal);
  iree_hal_streaming_queue_lease_release(&next);
}

INSTANTIATE_TEST_SUITE_P(StreamFirst, IsolatedGraphSubmissionTest,
                         ::testing::Bool());

// A rejection inside or after a child must not let accepted blocks outlive
// graph-exec state. The rejected final block cannot signal the reserved point,
// so the accepted prefix makes both the stream and executable terminal without
// claiming that the prefix has retired.
TEST_P(GraphSubmissionTest,
       RejectedSuffixFailsWithoutDrainingAcceptedChildren) {
  const int child_prefix_count = std::get<0>(GetParam());
  const bool reject_parent_suffix = std::get<1>(GetParam());
  const bool parallel_prefix = std::get<2>(GetParam());
  const bool reject_recorded_block = std::get<3>(GetParam());
  const int accepted_count = child_prefix_count + 1;
  iree_hal_streaming_graph_t* child_graph = nullptr;
  iree_hal_streaming_graph_t* parent_graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  iree_hal_semaphore_t* gate = nullptr;
  iree_hal_streaming_buffer_t* storage = nullptr;
  RejectGraphQueue fault_queue = {};
  iree_hal_queue_t* original_queue = nullptr;
  bool wrapper_installed = false;
  ScopeExit release_handles([&] {
    if (gate) {
      uint64_t gate_value = 0;
      IREE_EXPECT_OK(iree_hal_semaphore_query(gate, &gate_value));
      if (!gate_value) {
        IREE_EXPECT_OK(
            iree_hal_semaphore_signal(gate, 1, /*frontier=*/nullptr));
      }
    }
    if (wrapper_installed) {
      iree_hal_queue_t* installed_queue =
          ReplaceGraphExecTestQueue(stream_, original_queue);
      iree_hal_queue_release(installed_queue);
    }
    iree_hal_semaphore_release(gate);
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(parent_graph);
    iree_hal_streaming_graph_release(child_graph);
    iree_hal_streaming_memory_release_wrapped_buffer(storage);
  });

  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, sizeof(uint32_t), &storage));
  *static_cast<uint32_t*>(storage->host_ptr) = 0;
  const auto append_rejected_suffix =
      [&](iree_hal_streaming_graph_t* graph,
          iree_hal_streaming_graph_node_t* tail) {
        if (reject_recorded_block) {
          auto fill = iree_hal_streaming_graph_make_fill(
              storage->device_ptr, {storage, 0}, 34, sizeof(uint32_t),
              sizeof(uint32_t), 1, 0);
          return iree_hal_streaming_graph_add_fill_node(graph, &tail, 1, &fill,
                                                        nullptr);
        }
        return iree_hal_streaming_graph_add_host_call_node(
            graph, &tail, 1, &SetFlag, &stream_marker_ran_, nullptr);
      };
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      context_->device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
      /*initial_value=*/0, IREE_HAL_SEMAPHORE_FLAG_NONE, &gate));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &child_graph));
  iree_hal_streaming_graph_node_t* first_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      child_graph, /*dependencies=*/nullptr, /*dependency_count=*/0,
      &ObserveGraphLaunchPrefix, &launch_observation_, &first_node));
  for (int i = 1; i < child_prefix_count; ++i) {
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
        child_graph, parallel_prefix ? nullptr : &first_node,
        parallel_prefix ? 0 : 1, &ObserveGraphLaunchPrefix,
        &launch_observation_, &first_node));
  }
  if (!reject_parent_suffix) {
    IREE_ASSERT_OK(append_rejected_suffix(child_graph, first_node));
  }

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &parent_graph));
  iree_hal_streaming_graph_node_t* parent_prefix = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      parent_graph, nullptr, 0, &ObserveGraphLaunchPrefix, &launch_observation_,
      &parent_prefix));
  // A real recorded transfer separates the parent's frontend operation from
  // the child, so the accepted prefix spans both queue execution forms.
  iree_hal_streaming_graph_node_t* recorded_prefix = nullptr;
  auto fill = iree_hal_streaming_graph_make_fill(
      storage->device_ptr, {storage, 0}, 17, sizeof(uint32_t), sizeof(uint32_t),
      1, 0);
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_fill_node(
      parent_graph, &parent_prefix, 1, &fill, &recorded_prefix));
  iree_hal_streaming_graph_node_t* child_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      parent_graph, &recorded_prefix, 1, child_graph, &child_node));
  if (reject_parent_suffix) {
    IREE_ASSERT_OK(append_rejected_suffix(parent_graph, child_node));
  }

  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      parent_graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec));

  original_queue = stream_->hrx_stream->hal_queue;
  InitializeRejectGraphQueue(original_queue, &launch_observation_,
                             &fault_queue);
  EXPECT_EQ(original_queue,
            ReplaceGraphExecTestQueue(stream_, &fault_queue.base));
  wrapper_installed = true;
  fault_queue.rejected_call_index = reject_recorded_block ? -1 : accepted_count;
  fault_queue.rejected_execute_index = reject_recorded_block ? 1 : -1;
  fault_queue.first_call_gate = gate;
  fault_queue.first_call_gate_value = 1;

  const uint64_t initial_pending_value = StreamPosition(stream_);

  std::atomic<iree_status_code_t> launch_status_code = IREE_STATUS_UNKNOWN;
  std::thread launch_thread([&] {
    iree_hal_streaming_graph_exec_launch_result_t launch_result =
        IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
    iree_status_t status =
        iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result);
    EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR, launch_result);
    launch_status_code.store(iree_status_code(status),
                             std::memory_order_release);
    iree_status_ignore(status);
    {
      std::lock_guard<std::mutex> lock(launch_observation_.mutex);
      launch_observation_.launch_returned = true;
    }
    launch_observation_.notification.notify_all();
  });

  {
    std::unique_lock<std::mutex> lock(launch_observation_.mutex);
    launch_observation_.notification.wait(lock, [&] {
      return launch_observation_.later_call_rejected &&
             launch_observation_.launch_returned;
    });
    EXPECT_EQ(launch_observation_.prefix_call_count, 0);
  }
  launch_thread.join();
  EXPECT_EQ(IREE_STATUS_ABORTED,
            launch_status_code.load(std::memory_order_acquire));
  EXPECT_EQ(accepted_count, fault_queue.accepted_host_call_count.load(
                                std::memory_order_acquire));
  EXPECT_EQ(reject_recorded_block ? 2 : 1,
            fault_queue.execute_count.load(std::memory_order_acquire));

  EXPECT_EQ(StreamPosition(stream_), initial_pending_value);
  expect_context_failure_ = true;
  uint64_t timeline_value = 0;
  IREE_EXPECT_OK(
      iree_hal_semaphore_query(StreamTimeline(stream_), &timeline_value));
  EXPECT_EQ(timeline_value, initial_pending_value);
  bool complete = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      HRX_CALL(hrx_stream_query(stream_->hrx_stream, &complete)));

  const int host_call_count =
      fault_queue.host_call_count.load(std::memory_order_acquire);
  const int execute_count =
      fault_queue.execute_count.load(std::memory_order_acquire);
  iree_hal_streaming_graph_exec_launch_result_t retry_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_streaming_graph_exec_launch(exec, stream_, &retry_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR, retry_result);
  EXPECT_EQ(fault_queue.host_call_count.load(std::memory_order_acquire),
            host_call_count);
  EXPECT_EQ(fault_queue.execute_count.load(std::memory_order_acquire),
            execute_count);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        HRX_CALL(hrx_stream_barrier(stream_->hrx_stream,
                                                    /*dependency=*/nullptr)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      iree_hal_streaming_graph_exec_set_node_enabled(exec, parent_prefix,
                                                     /*enabled=*/false));

  IREE_EXPECT_OK(iree_hal_semaphore_signal(gate, 1, /*frontier=*/nullptr));
  iree_hal_streaming_graph_exec_release(exec);
  exec = nullptr;
  EXPECT_FALSE(stream_marker_ran_.load(std::memory_order_acquire));
  EXPECT_EQ(*static_cast<uint32_t*>(storage->host_ptr), 17u);
  std::lock_guard<std::mutex> lock(launch_observation_.mutex);
  EXPECT_EQ(launch_observation_.prefix_call_count, accepted_count);
}

INSTANTIATE_TEST_SUITE_P(Prefixes, GraphSubmissionTest,
                         ::testing::Combine(::testing::Values(1, 17, 64),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

}  // namespace
