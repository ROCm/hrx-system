// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <atomic>
#include <cstring>
#include <semaphore>
#include <utility>
#include <vector>

#include "common/context.h"
#include "common/device.h"
#include "common/event.h"
#include "common/graph.h"
#include "common/host_callback.h"
#include "common/hrx_bridge.h"
#include "common/module.h"
#include "common/stream.h"
#include "common/stream_value.h"
#include "iree/base/api.h"
#include "iree/base/internal/atomics.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/buffer.h"
#include "libhrx/src/libhrx/device.h"
#include "libhrx/src/libhrx/executable.h"
#include "libhrx/src/libhrx/mem_pool_backing.h"
#include "libhrx/src/libhrx/queue.h"
#include "libhrx/src/libhrx/stream.h"
#include "libhrx/src/libhrx/timeline_semaphore.h"

namespace {

// Marks the flag |user_data| names as reached. Used as the body of host calls
// whose only purpose is to say whether the stream got that far.
void SetFlag(void* user_data) {
  static_cast<std::atomic<bool>*>(user_data)->store(true,
                                                    std::memory_order_release);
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

// Metadata-only executable retained by graph dispatch blocks. The controlled
// queue below answers occupancy without consulting executable metadata and no
// dispatch is allowed to reach the executable.
struct AtomicPreflightExecutable {
  // Resource retained by the graph's kernel nodes.
  iree_hal_executable_t base;
};

void DestroyAtomicPreflightExecutable(iree_hal_executable_t* executable) {
  (void)executable;
}

const iree_hal_executable_vtable_t kAtomicPreflightExecutableVtable = {
    .destroy = DestroyAtomicPreflightExecutable,
    .function_count = [](iree_hal_executable_t*) -> iree_host_size_t {
      return 1;
    },
    .function_info =
        [](iree_hal_executable_t*, iree_hal_executable_function_t,
           iree_hal_executable_function_info_t* out_info) {
          *out_info = {
              .flags = IREE_HAL_EXECUTABLE_FUNCTION_FLAG_WORKGROUP_SIZE_DYNAMIC,
              .maximum_workgroup_invocations = 24,
              .workgroup_size = {1, 1, 1},
          };
          return iree_ok_status();
        },
    .function_parameters = nullptr,
    .lookup_function_by_name = nullptr,
    .try_lookup_global_by_name = nullptr,
    .global_info = nullptr,
    .global_buffer = nullptr,
};

// Queue wrapper that gives one cooperative workgroup concurrent residency and
// rejects every submission. A correct launch only asks it the former question;
// submission counters make any prefix that escapes preflight observable.
struct AtomicPreflightQueue {
  // Queue installed on the stream for launch preflight.
  iree_hal_queue_t base;
  // Retained queue supplying the original device and queue family.
  iree_hal_queue_t* target = nullptr;
  // Residency queries completed by the queue.
  std::atomic<int> concurrency_query_count = 0;
  // Work that reached the queue despite the oversized grid.
  std::atomic<int> submission_count = 0;
  // Geometry and local memory supplied by the most recent preflight.
  iree_hal_queue_dispatch_concurrency_params_t queried_params = {};
};

AtomicPreflightQueue* CastAtomicPreflightQueue(iree_hal_queue_t* base_queue) {
  return reinterpret_cast<AtomicPreflightQueue*>(base_queue);
}

void DestroyAtomicPreflightQueue(iree_hal_queue_t* base_queue) {
  auto* queue = CastAtomicPreflightQueue(base_queue);
  iree_hal_queue_release(queue->target);
  queue->target = nullptr;
}

iree_status_t AtomicPreflightQueueBarrier(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_queue_barrier_flags_t flags) {
  (void)wait_semaphore_list;
  (void)signal_semaphore_list;
  (void)flags;
  CastAtomicPreflightQueue(base_queue)
      ->submission_count.fetch_add(1, std::memory_order_acq_rel);
  return iree_make_status(IREE_STATUS_ABORTED,
                          "unexpected graph submission before preflight");
}

iree_status_t AtomicPreflightQueueHostCall(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_host_call_t call, const uint64_t args[4],
    iree_hal_host_call_flags_t flags) {
  (void)wait_semaphore_list;
  (void)signal_semaphore_list;
  (void)call;
  (void)args;
  (void)flags;
  CastAtomicPreflightQueue(base_queue)
      ->submission_count.fetch_add(1, std::memory_order_acq_rel);
  return iree_make_status(IREE_STATUS_ABORTED,
                          "unexpected graph submission before preflight");
}

iree_status_t AtomicPreflightQueueQueryDispatchConcurrency(
    iree_hal_queue_t* base_queue, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function,
    iree_hal_queue_dispatch_concurrency_params_t params,
    iree_hal_queue_dispatch_concurrency_flags_t flags,
    iree_hal_queue_dispatch_concurrency_t* out_concurrency) {
  (void)executable;
  (void)function;
  (void)flags;
  auto* queue = CastAtomicPreflightQueue(base_queue);
  queue->queried_params = params;
  queue->concurrency_query_count.fetch_add(1, std::memory_order_acq_rel);
  *out_concurrency = {
      .scheduling_domain_count = 1,
      .maximum_concurrent_workgroup_count_per_domain = 1,
  };
  return iree_ok_status();
}

iree_status_t AtomicPreflightQueueDispatch(
    iree_hal_queue_t* base_queue,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_executable_t* executable, iree_hal_executable_function_t function,
    const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
    const iree_hal_buffer_ref_list_t bindings,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_dispatch_flags_t flags) {
  (void)wait_semaphore_list;
  (void)signal_semaphore_list;
  (void)executable;
  (void)function;
  (void)config;
  (void)constants;
  (void)bindings;
  (void)flags;
  CastAtomicPreflightQueue(base_queue)
      ->submission_count.fetch_add(1, std::memory_order_acq_rel);
  return iree_make_status(IREE_STATUS_ABORTED,
                          "unexpected graph submission before preflight");
}

iree_status_t AtomicPreflightQueueFlush(iree_hal_queue_t* base_queue) {
  return iree_hal_queue_flush(CastAtomicPreflightQueue(base_queue)->target);
}

const iree_hal_queue_vtable_t kAtomicPreflightQueueVtable = {
    .destroy = DestroyAtomicPreflightQueue,
    .barrier = AtomicPreflightQueueBarrier,
    .execute = nullptr,
    .host_call = AtomicPreflightQueueHostCall,
    .query_dispatch_concurrency = AtomicPreflightQueueQueryDispatchConcurrency,
    .dispatch = AtomicPreflightQueueDispatch,
    .atomic_wait = nullptr,
    .atomic_store = nullptr,
    .atomic_rmw = nullptr,
    .timestamp = nullptr,
    .flush = AtomicPreflightQueueFlush,
    .alloca = nullptr,
    .dealloca = nullptr,
    .transfer = nullptr,
    .read = nullptr,
    .write = nullptr,
};

void InitializeAtomicPreflightQueue(iree_hal_queue_t* target,
                                    AtomicPreflightQueue* out_queue) {
  out_queue->target = target;
  iree_hal_queue_retain(target);
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  params.priority = iree_hal_queue_priority(target);
  params.features = iree_hal_queue_features(target) |
                    IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH;
  params.execution_resources = iree_hal_queue_execution_resources(target);
  iree_hal_queue_initialize(iree_hal_queue_family(target), &params,
                            &kAtomicPreflightQueueVtable, &out_queue->base);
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

// Forwards an accepted empty-graph join and then fails its publication flush.
struct PostAcceptFlushQueue {
  // Queue interface temporarily installed on the launch stream.
  iree_hal_queue_t base;
  // Retained exact queue receiving the accepted barrier and flush.
  iree_hal_queue_t* target = nullptr;
  // Number of accepted barriers forwarded to |target|.
  int accepted_barrier_count = 0;
  // Number of injected post-accept flush failures.
  int failed_flush_count = 0;
};

PostAcceptFlushQueue* CastPostAcceptFlushQueue(iree_hal_queue_t* queue) {
  return reinterpret_cast<PostAcceptFlushQueue*>(queue);
}

void DestroyPostAcceptFlushQueue(iree_hal_queue_t* queue) {
  auto* fault_queue = CastPostAcceptFlushQueue(queue);
  iree_hal_queue_release(fault_queue->target);
  fault_queue->target = nullptr;
}

iree_status_t PostAcceptFlushQueueBarrier(
    iree_hal_queue_t* queue, iree_hal_semaphore_list_t waits,
    iree_hal_semaphore_list_t signals,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_queue_barrier_flags_t flags) {
  auto* fault_queue = CastPostAcceptFlushQueue(queue);
  iree_status_t status = iree_hal_queue_barrier(fault_queue->target, waits,
                                                signals, barriers, flags);
  if (iree_status_is_ok(status)) {
    ++fault_queue->accepted_barrier_count;
  }
  return status;
}

iree_status_t PostAcceptFlushQueueFlush(iree_hal_queue_t* queue) {
  auto* fault_queue = CastPostAcceptFlushQueue(queue);
  IREE_RETURN_IF_ERROR(iree_hal_queue_flush(fault_queue->target));
  ++fault_queue->failed_flush_count;
  return iree_make_status(IREE_STATUS_INTERNAL,
                          "injected post-accept graph flush failure");
}

const iree_hal_queue_vtable_t kPostAcceptFlushQueueVtable = {
    .destroy = DestroyPostAcceptFlushQueue,
    .barrier = PostAcceptFlushQueueBarrier,
    .flush = PostAcceptFlushQueueFlush,
};

void InitializePostAcceptFlushQueue(iree_hal_queue_t* target,
                                    PostAcceptFlushQueue* out_queue) {
  out_queue->target = target;
  iree_hal_queue_retain(target);
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  params.priority = iree_hal_queue_priority(target);
  params.placement = iree_hal_queue_placement(target);
  params.features = iree_hal_queue_features(target);
  params.execution_resources = iree_hal_queue_execution_resources(target);
  iree_hal_queue_initialize(iree_hal_queue_family(target), &params,
                            &kPostAcceptFlushQueueVtable, &out_queue->base);
}

// Observes submitted graph boundaries while the real task queue executes them.
struct GraphBoundaryQueue {
  // Queue interface borrowed by the launch stream during observation.
  iree_hal_queue_t base;
  // Retained execution target.
  iree_hal_queue_t* target = nullptr;
  // Stream predecessor that every initial workstream must wait for.
  std::pair<iree_hal_semaphore_t*, uint64_t> predecessor;
  // Actual completion points supplied to the independent workstreams.
  std::vector<std::pair<iree_hal_semaphore_t*, uint64_t>> completions;
  // True after a barrier joins all observed workstream completions.
  bool joined = false;
};

GraphBoundaryQueue* CastGraphBoundaryQueue(iree_hal_queue_t* queue) {
  return reinterpret_cast<GraphBoundaryQueue*>(queue);
}

void DestroyGraphBoundaryQueue(iree_hal_queue_t* base_queue) {
  iree_hal_queue_release(CastGraphBoundaryQueue(base_queue)->target);
}

bool ContainsPoint(iree_hal_semaphore_list_t points,
                   std::pair<iree_hal_semaphore_t*, uint64_t> expected) {
  for (iree_host_size_t i = 0; i < points.count; ++i) {
    if (points.semaphores[i] == expected.first &&
        points.payload_values[i] == expected.second) {
      return true;
    }
  }
  return false;
}

iree_status_t GraphBoundaryQueueExecute(
    iree_hal_queue_t* base_queue, iree_hal_semaphore_list_t waits,
    iree_hal_semaphore_list_t signals,
    iree_hal_command_buffer_t* command_buffer,
    iree_hal_buffer_binding_table_t binding_table,
    iree_hal_queue_execute_flags_t flags) {
  auto* queue = CastGraphBoundaryQueue(base_queue);
  EXPECT_TRUE(ContainsPoint(waits, queue->predecessor));
  EXPECT_GT(signals.count, 0u);
  if (signals.count) {
    queue->completions.emplace_back(signals.semaphores[0],
                                    signals.payload_values[0]);
  }
  return iree_hal_queue_execute(queue->target, waits, signals, command_buffer,
                                binding_table, flags);
}

iree_status_t GraphBoundaryQueueBarrier(
    iree_hal_queue_t* base_queue, iree_hal_semaphore_list_t waits,
    iree_hal_semaphore_list_t signals,
    const iree_hal_queue_barriers_t* barriers,
    iree_hal_queue_barrier_flags_t flags) {
  auto* queue = CastGraphBoundaryQueue(base_queue);
  EXPECT_FALSE(queue->completions.empty());
  EXPECT_EQ(queue->completions.size(), waits.count);
  for (const auto& completion : queue->completions) {
    EXPECT_TRUE(ContainsPoint(waits, completion));
  }
  EXPECT_TRUE(ContainsPoint(
      signals, {queue->predecessor.first, queue->predecessor.second + 1}));
  queue->joined = true;
  return iree_hal_queue_barrier(queue->target, waits, signals, barriers, flags);
}

iree_status_t GraphBoundaryQueueFlush(iree_hal_queue_t* base_queue) {
  return iree_hal_queue_flush(CastGraphBoundaryQueue(base_queue)->target);
}

const iree_hal_queue_vtable_t kGraphBoundaryQueueVtable = {
    .destroy = DestroyGraphBoundaryQueue,
    .barrier = GraphBoundaryQueueBarrier,
    .execute = GraphBoundaryQueueExecute,
    .host_call = nullptr,
    .query_dispatch_concurrency = nullptr,
    .dispatch = nullptr,
    .atomic_wait = nullptr,
    .atomic_store = nullptr,
    .atomic_rmw = nullptr,
    .timestamp = nullptr,
    .flush = GraphBoundaryQueueFlush,
    .alloca = nullptr,
    .dealloca = nullptr,
    .transfer = nullptr,
    .read = nullptr,
    .write = nullptr,
};

void InitializeGraphBoundaryQueue(iree_hal_queue_t* target,
                                  GraphBoundaryQueue* queue) {
  queue->target = target;
  iree_hal_queue_retain(target);
  iree_hal_queue_params_t params;
  iree_hal_queue_params_initialize(&params);
  params.priority = iree_hal_queue_priority(target);
  params.features = iree_hal_queue_features(target);
  params.execution_resources = iree_hal_queue_execution_resources(target);
  iree_hal_queue_initialize(iree_hal_queue_family(target), &params,
                            &kGraphBoundaryQueueVtable, &queue->base);
}

// Runs streaming graph launches against the host CPU device. Launches take the
// same block submit path they take on an accelerator.
class GraphExecTest : public ::testing::Test {
 protected:
  // Owns the task device and its runtime through fixture cleanup.
  hrx_device_group_t group_ = nullptr;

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
    IREE_ASSERT_OK(iree_hal_streaming_stream_create(
        context_, /*queue_params=*/nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
        /*priority=*/0, iree_allocator_system(), &stream_));
  }

  void TearDown() override {
    if (context_) {
      IREE_EXPECT_STATUS_IS(expected_synchronization_status_,
                            iree_hal_streaming_context_synchronize(context_));
    }
    iree_hal_streaming_host_callback_queue_stop(&host_callbacks_);
    iree_hal_streaming_stream_release(stream_);
    iree_hal_streaming_context_release(context_);
    iree_hal_streaming_queue_pool_release(device_entry_.queue_pool);
    iree_arena_block_pool_deinitialize(&device_entry_.block_pool);
    iree_slim_mutex_deinitialize(&device_entry_.graph_memory_mutex);
    iree_slim_mutex_deinitialize(&device_entry_.primary_context_mutex);
    hrx_device_group_release(group_);
    group_ = nullptr;
    iree_hal_streaming_host_callback_queue_deinitialize(&host_callbacks_);
  }

  // Adds |count| event record nodes recording |events| to |graph|, each
  // depending on the node |tail| names. Chaining them pins the schedule's node
  // order and puts each node in a partition, and so a block, of its own.
  // Leaves |tail| naming the last node added.
  void AppendEventRecordChain(iree_hal_streaming_graph_t* graph,
                              iree_hal_streaming_event_t* const* events,
                              iree_host_size_t count,
                              iree_hal_streaming_graph_node_t** tail) {
    for (iree_host_size_t i = 0; i < count; ++i) {
      iree_hal_streaming_graph_node_t* node = nullptr;
      IREE_ASSERT_OK(iree_hal_streaming_graph_add_event_node(
          graph, *tail ? tail : nullptr, *tail ? 1 : 0,
          IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD, events[i], &node));
      ASSERT_NE(node, nullptr);
      *tail = node;
    }
  }

  // Explicit frontend-owned callout service borrowed by the test device entry.
  iree_hal_streaming_host_callback_queue_t host_callbacks_ = {};
  // Registry entry backing |context_|; outlives every context created from it.
  iree_hal_streaming_device_t device_entry_ = {};
  // Context owning the graphs, events, and streams each test builds.
  iree_hal_streaming_context_t* context_ = nullptr;
  // Stream every launch submits on.
  iree_hal_streaming_stream_t* stream_ = nullptr;
  // A failed submission remains observable at the context's completion join.
  iree_status_code_t expected_synchronization_status_ = IREE_STATUS_OK;
  // Set by a graph callback, possibly as late as final executable release.
  std::atomic<bool> graph_host_node_ran_{false};
  // Set by an independent stream callback to verify continued progress.
  std::atomic<bool> stream_marker_ran_{false};
};

TEST_F(GraphExecTest, EmptyLaunchPublishesPendingStreamWork) {
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
  });

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));

  const uint64_t initial_position = StreamPosition(stream_);
  IREE_ASSERT_OK(
      HRX_CALL(hrx_stream_barrier(stream_->hrx_stream, /*barrier=*/nullptr)));
  ASSERT_TRUE(stream_->hrx_stream->pending_full_barrier);

  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS, launch_result);
  EXPECT_FALSE(stream_->hrx_stream->pending_full_barrier);
  EXPECT_EQ(initial_position + 1, StreamPosition(stream_));
}

TEST_F(GraphExecTest, EmptyCrossStreamJoinFailureIsAnAcceptedTerminalLaunch) {
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  iree_hal_streaming_stream_t* second_stream = nullptr;
  iree_hal_streaming_graph_node_t* node = nullptr;
  PostAcceptFlushQueue fault_queue = {};
  iree_hal_queue_t* original_queue = nullptr;
  ScopeExit release_handles([&] {
    if (original_queue) {
      iree_hal_queue_release(
          ReplaceGraphExecTestQueue(second_stream, original_queue));
    }
    if (second_stream) {
      iree_hal_streaming_context_unregister_stream(context_, second_stream);
      iree_hal_streaming_stream_release(second_stream);
    }
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
  });

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, nullptr, 0, SetFlag, &graph_host_node_ran_, &node));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_TRUE(graph_host_node_ran_.load(std::memory_order_acquire));

  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_set_node_enabled(executable, node, false));
  IREE_ASSERT_OK(iree_hal_streaming_stream_create(
      context_, /*queue_params=*/nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE,
      /*priority=*/0, iree_allocator_system(), &second_stream));
  original_queue = second_stream->hrx_stream->hal_queue;
  InitializePostAcceptFlushQueue(original_queue, &fault_queue);
  EXPECT_EQ(original_queue,
            ReplaceGraphExecTestQueue(second_stream, &fault_queue.base));

  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        iree_hal_streaming_graph_exec_launch(
                            executable, second_stream, &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR, launch_result);
  EXPECT_EQ(1, fault_queue.accepted_barrier_count);
  EXPECT_EQ(1, fault_queue.failed_flush_count);
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INTERNAL,
      iree_hal_streaming_graph_exec_set_node_enabled(executable, node, true));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INTERNAL,
                        iree_hal_streaming_stream_synchronize(second_stream));
}

TEST_F(GraphExecTest, RejectedCopyConstructionPreservesTopologyAndBacking) {
  for (const size_t initial_nodes : {size_t{0}, size_t{15}, size_t{64}}) {
    SCOPED_TRACE(initial_nodes);
    std::array<int, 2> calls = {};
    iree_hal_streaming_buffer_t* destination = nullptr;
    iree_hal_streaming_graph_t* graph = nullptr;
    iree_hal_streaming_graph_exec_t* executable = nullptr;
    ScopeExit release_handles([&] {
      IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
      iree_hal_streaming_graph_exec_release(executable);
      iree_hal_streaming_graph_release(graph);
      iree_hal_streaming_memory_release_wrapped_buffer(destination);
    });
    IREE_ASSERT_OK(iree_hal_streaming_graph_create(
        context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
        &graph));
    for (size_t i = 0; i < initial_nodes; ++i) {
      IREE_ASSERT_OK(
          iree_hal_streaming_graph_add_empty_node(graph, nullptr, 0, nullptr));
    }
    IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
        context_, sizeof(uint32_t), &destination));
    const auto checkpoint = iree_hal_streaming_graph_copy_checkpoint(graph);
    const auto increment = +[](void* data) { ++*static_cast<int*>(data); };
    struct NodeAllocator {
      // Real arena used by the graph's node and block constructors.
      iree_allocator_t arena;
      // Construction allocation to reject in this attempt.
      size_t fail_index;
      // Number of allocations observed in this attempt.
      size_t count = 0;
    } allocator = {graph->arena_allocator, 0};
    const uint32_t value = 37;
    struct CopyParameters {
      // Executable-owned staging pointer filled during instantiation.
      void* destination;
      // Caller-owned source, live through completion.
      const uint32_t* source;
      // Counts preparation invocations independently of the copy value.
      int* calls;
    } parameters = {nullptr, &value, &calls[0]};
    const auto prepare_copy = +[](void* user_data) {
      const auto* parameters = static_cast<const CopyParameters*>(user_data);
      memcpy(parameters->destination, parameters->source, sizeof(uint32_t));
      ++*parameters->calls;
    };
    size_t rejected = 0;
    for (;; ++allocator.fail_index) {
      allocator.count = 0;
      graph->arena_allocator = {
          .self = &allocator,
          .ctl =
              +[](void* self, iree_allocator_command_t command,
                  const void* parameters, void** pointer) {
                auto* state = static_cast<NodeAllocator*>(self);
                if (command != IREE_ALLOCATOR_COMMAND_FREE &&
                    state->count++ == state->fail_index) {
                  return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
                }
                return state->arena.ctl(state->arena.self, command, parameters,
                                        pointer);
              },
      };
      iree_hal_streaming_graph_node_t* prepare = nullptr;
      iree_hal_streaming_graph_node_t* copy = nullptr;
      iree_hal_streaming_graph_node_t* complete = nullptr;
      iree_status_t status = iree_hal_streaming_graph_add_host_call_node(
          graph, nullptr, 0, prepare_copy, &parameters, &prepare);
      if (iree_status_is_ok(status)) {
        iree_hal_streaming_graph_node_host(prepare)->user_data_size =
            sizeof(parameters);
        status = iree_hal_streaming_graph_add_staged_copy_node(
            graph, nullptr, 0, prepare, IREE_HAL_STREAMING_GRAPH_STAGING_UPLOAD,
            {destination, 0}, sizeof(value),
            offsetof(CopyParameters, destination), &copy);
      }
      if (iree_status_is_ok(status)) {
        iree_hal_streaming_graph_attach_copy_callback(copy, prepare, false);
        status = iree_hal_streaming_graph_add_host_call_node(
            graph, &copy, 1, increment, &calls[1], &complete);
      }
      graph->arena_allocator = allocator.arena;
      if (iree_status_is_ok(status)) {
        iree_hal_streaming_graph_attach_copy_callback(copy, complete, true);
        break;
      }
      IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
      ++rejected;
      iree_hal_streaming_graph_rollback_copy(graph, checkpoint);
      EXPECT_EQ(graph->node_count, checkpoint.node_count);
      EXPECT_EQ(graph->copy_helper_count, checkpoint.helper_count);
    }
    EXPECT_GE(rejected, 3u);
    IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
        graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
    iree_hal_streaming_graph_exec_launch_result_t result;
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
    IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
    uint32_t actual = 0;
    memcpy(&actual, destination->host_ptr, sizeof(actual));
    EXPECT_EQ(value, actual);
    EXPECT_EQ(calls, (std::array<int, 2>{1, 1}));
  }
}

TEST_F(GraphExecTest, ParallelWorkstreamsCarryBothLaunchBoundaries) {
  for (const size_t fill_count : {size_t{1}, size_t{64}}) {
    for (const bool append_empty_join : {false, true}) {
      SCOPED_TRACE(fill_count);
      SCOPED_TRACE(append_empty_join);
      iree_hal_streaming_buffer_t* storage = nullptr;
      iree_hal_streaming_graph_t* graph = nullptr;
      iree_hal_streaming_graph_exec_t* executable = nullptr;
      GraphBoundaryQueue queue;
      InitializeGraphBoundaryQueue(stream_->hrx_stream->hal_queue, &queue);
      auto* original_queue = ReplaceGraphExecTestQueue(stream_, &queue.base);
      ScopeExit release_handles([&] {
        IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
        ReplaceGraphExecTestQueue(stream_, original_queue);
        iree_hal_queue_release(&queue.base);
        iree_hal_streaming_graph_exec_release(executable);
        iree_hal_streaming_graph_release(graph);
        iree_hal_streaming_memory_release_wrapped_buffer(storage);
      });
      IREE_ASSERT_OK(iree_hal_streaming_graph_create(
          context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
          &graph));
      IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
          context_, fill_count, &storage));
      std::vector<iree_hal_streaming_graph_node_t*> fills(fill_count);
      for (size_t i = 0; i < fill_count; ++i) {
        auto fill = iree_hal_streaming_graph_make_fill(
            storage->device_ptr + i, {storage, i}, i + 1, 1, 1, 1, 0);
        IREE_ASSERT_OK(iree_hal_streaming_graph_add_fill_node(
            graph, nullptr, 0, &fill, &fills[i]));
      }
      if (append_empty_join) {
        IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
            graph, fills.data(), fills.size(), nullptr));
      }
      IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
          graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
      for (int replay = 0; replay < 2; ++replay) {
        memset(storage->host_ptr, 0, fill_count);
        queue.predecessor = {StreamTimeline(stream_), StreamPosition(stream_)};
        queue.completions.clear();
        queue.joined = false;
        // The first graph also has a real predecessor; no queue-ordering
        // assumption is allowed even when its timeline has already completed.
        if (queue.predecessor.second == 0) {
          ReplaceGraphExecTestQueue(stream_, original_queue);
          IREE_ASSERT_OK(iree_hal_streaming_launch_host_function(
              stream_, SetFlag, &stream_marker_ran_));
          ReplaceGraphExecTestQueue(stream_, &queue.base);
          queue.predecessor.second = StreamPosition(stream_);
        }
        iree_hal_streaming_graph_exec_launch_result_t result;
        IREE_ASSERT_OK(
            iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
        EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS, result);
        IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
        EXPECT_EQ(fill_count > 1, queue.joined);
        if (fill_count > 1) {
          EXPECT_GT(queue.completions.size(), 1u);
        } else {
          EXPECT_EQ(1u, queue.completions.size());
        }
        const auto* bytes = static_cast<const uint8_t*>(storage->host_ptr);
        for (size_t i = 0; i < fill_count; ++i) {
          EXPECT_EQ(i + 1, bytes[i]);
        }
      }
    }
  }
}

TEST_F(GraphExecTest, RemovingEmbeddedDependenciesPreservesTheNodePayload) {
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  uint32_t result = 0;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
  });
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* predecessors[2] = {};
  for (auto& predecessor : predecessors) {
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(graph, nullptr, 0,
                                                           &predecessor));
  }
  iree_hal_streaming_graph_node_t* node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, predecessors, IREE_ARRAYSIZE(predecessors),
      +[](void* data) { *static_cast<uint32_t*>(data) = 37; }, &result, &node));
  // Remove the first embedded predecessor, compacting the array, then the last
  // one. Neither edit changes the callback payload copied by instantiation.
  for (auto& predecessor : predecessors) {
    IREE_ASSERT_OK(iree_hal_streaming_graph_remove_dependencies(
        graph, &predecessor, &node, 1));
    IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
        graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
    result = 0;
    iree_hal_streaming_graph_exec_launch_result_t launch_result;
    IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                        &launch_result));
    IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
    EXPECT_EQ(result, 37u);
    iree_hal_streaming_graph_exec_release(executable);
    executable = nullptr;
  }
}

TEST_F(GraphExecTest, ReorderedBranchesJoinAcrossHostAndDeviceOperations) {
  iree_hal_streaming_buffer_t* storage = nullptr;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_memory_release_wrapped_buffer(storage);
  });
  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, 4 * sizeof(uint32_t), &storage));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* tail = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_copy_ptr_node(
      graph, nullptr, 0, storage->device_ptr + 3 * sizeof(uint32_t),
      storage->device_ptr + 2 * sizeof(uint32_t), sizeof(uint32_t), &tail));
  iree_hal_streaming_graph_node_t* host = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, nullptr, 0,
      [](void* user_data) {
        auto* values = static_cast<uint32_t*>(user_data);
        values[2] = values[0] + values[1];
      },
      storage->host_ptr, &host));
  iree_hal_streaming_graph_node_t* branches[2] = {};
  for (size_t i = 0; i < 2; ++i) {
    const size_t offset = i * sizeof(uint32_t);
    auto fill = iree_hal_streaming_graph_make_fill(
        storage->device_ptr + offset, {storage, offset}, 17 + i * 12,
        sizeof(uint32_t), sizeof(uint32_t), 1, 0);
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_fill_node(graph, nullptr, 0,
                                                          &fill, &branches[i]));
  }
  iree_hal_streaming_graph_node_t* root = nullptr;
  auto zero = iree_hal_streaming_graph_make_fill(
      storage->device_ptr, {storage, 0}, 0, sizeof(uint32_t),
      4 * sizeof(uint32_t), 1, 0);
  IREE_ASSERT_OK(
      iree_hal_streaming_graph_add_fill_node(graph, nullptr, 0, &zero, &root));
  iree_hal_streaming_graph_node_t* join = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(
      graph, branches, IREE_ARRAYSIZE(branches), &join));
  iree_hal_streaming_graph_node_t* from[] = {root, root, join, host};
  iree_hal_streaming_graph_node_t* to[] = {branches[0], branches[1], host,
                                           tail};
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_dependencies(
      graph, from, to, IREE_ARRAYSIZE(from)));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  for (int replay = 0; replay < 3; ++replay) {
    memset(storage->host_ptr, 0xCD, 4 * sizeof(uint32_t));
    iree_hal_streaming_graph_exec_launch_result_t result;
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
    IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
    std::array<uint32_t, 4> actual;
    memcpy(actual.data(), storage->host_ptr, sizeof(actual));
    EXPECT_EQ(actual, (std::array<uint32_t, 4>{17, 29, 46, 46}));
  }
}

TEST_F(GraphExecTest,
       HostOperationFailureStopsDependentsAndPreservesOtherStreams) {
  struct Operation {
    // Allows the whole graph to be submitted before its dependency fails.
    std::binary_semaphore release{0};
    // Proves the operation reached its allocation dependency.
    std::atomic<bool> invoked{false};
  } operation;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  iree_hal_streaming_stream_t* failed_stream = nullptr;
  bool operation_released = false;
  ScopeExit release_handles([&] {
    if (!operation_released) {
      operation.release.release();
    }
    iree_hal_streaming_host_callback_queue_stop(&host_callbacks_);
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_stream_release(failed_stream);
  });
  IREE_ASSERT_OK(iree_hal_streaming_stream_create(
      context_, /*queue_params=*/nullptr,
      IREE_HAL_STREAMING_STREAM_FLAG_NON_BLOCKING,
      /*priority=*/0, iree_allocator_system(), &failed_stream));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* operation_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_operation_node(
      graph, nullptr, 0,
      +[](void* user_data) {
        auto* operation = static_cast<Operation*>(user_data);
        operation->release.acquire();
        operation->invoked.store(true, std::memory_order_release);
        const iree_allocator_t allocator = {
            .self = nullptr,
            .ctl =
                +[](void*, iree_allocator_command_t command, const void*,
                    void**) {
                  return command == IREE_ALLOCATOR_COMMAND_FREE
                             ? iree_ok_status()
                             : iree_status_from_code(
                                   IREE_STATUS_RESOURCE_EXHAUSTED);
                },
        };
        void* staging = nullptr;
        return iree_allocator_malloc(allocator, 16, &staging);
      },
      &operation, &operation_node));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, &operation_node, 1, SetFlag, &graph_host_node_ran_, nullptr));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, failed_stream,
                                                      &launch_result));
  EXPECT_EQ(launch_result, IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS);
  expected_synchronization_status_ = IREE_STATUS_RESOURCE_EXHAUSTED;
  operation.release.release();
  operation_released = true;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        HRX_CALL(hrx_stream_synchronize(
                            failed_stream->hrx_stream, HRX_WAIT_FLAG_NONE)));
  EXPECT_TRUE(operation.invoked.load(std::memory_order_acquire));
  EXPECT_FALSE(graph_host_node_ran_.load(std::memory_order_acquire));
  IREE_ASSERT_OK(iree_hal_streaming_launch_host_function(stream_, SetFlag,
                                                         &stream_marker_ran_));
  IREE_ASSERT_OK(HRX_CALL(
      hrx_stream_synchronize(stream_->hrx_stream, HRX_WAIT_FLAG_NONE)));
  EXPECT_TRUE(stream_marker_ran_.load(std::memory_order_acquire));
}

TEST_F(GraphExecTest, CopyHelpersShareEnableStateAndTemplateLifetime) {
  std::array<int, 2> calls = {};
  iree_hal_streaming_buffer_t* source = nullptr;
  iree_hal_streaming_buffer_t* destination = nullptr;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_t* clone = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(clone);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_memory_release_wrapped_buffer(source);
    iree_hal_streaming_memory_release_wrapped_buffer(destination);
  });
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, sizeof(uint32_t), &source));
  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, sizeof(uint32_t), &destination));
  const uint32_t value = 37;
  memcpy(source->host_ptr, &value, sizeof(value));
  memset(destination->host_ptr, 0, sizeof(value));
  const auto increment = +[](void* pointer) { ++*static_cast<int*>(pointer); };
  iree_hal_streaming_graph_node_t* pre_callback = nullptr;
  iree_hal_streaming_graph_node_t* copy = nullptr;
  iree_hal_streaming_graph_node_t* post_callback = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, nullptr, 0, increment, &calls[0], &pre_callback));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_copy_ptr_node(
      graph, &pre_callback, 1, destination->device_ptr, source->device_ptr,
      sizeof(value), &copy));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, &copy, 1, increment, &calls[1], &post_callback));
  iree_hal_streaming_graph_attach_copy_callback(copy, pre_callback, false);
  iree_hal_streaming_graph_attach_copy_callback(copy, post_callback, true);
  IREE_ASSERT_OK(iree_hal_streaming_graph_clone(
      graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE, &clone));
  auto* cloned_copy = clone->node_blocks->nodes[1];
  EXPECT_EQ(clone->copy_helper_count, 2u);
  EXPECT_EQ(iree_hal_streaming_graph_node_host(
                iree_hal_streaming_graph_node_memcpy(cloned_copy)->pre_callback)
                ->copy_node,
            cloned_copy);
  EXPECT_EQ(
      iree_hal_streaming_graph_node_host(
          iree_hal_streaming_graph_node_memcpy(cloned_copy)->post_callback)
          ->copy_node,
      cloned_copy);
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      clone, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_set_node_enabled(
      executable, cloned_copy, false));
  iree_hal_streaming_graph_exec_launch_result_t result;
  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(calls, (std::array<int, 2>{0, 0}));
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_set_node_enabled(
      executable, cloned_copy, true));
  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(calls, (std::array<int, 2>{1, 1}));
  IREE_ASSERT_OK(iree_hal_streaming_graph_destroy_node(cloned_copy));
  EXPECT_EQ(clone->node_count, 0u);
  EXPECT_EQ(clone->copy_helper_count, 0u);
  // Removing the template operation does not alter the compiled snapshot.
  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(calls, (std::array<int, 2>{2, 2}));
}

TEST_F(GraphExecTest, ClonedHostOperationOwnsItsPayloadAndExecutableSnapshot) {
  struct Copy {
    // Value captured by the graph and snapshotted at instantiation.
    int value;
    // Borrowed application output, live through stream completion.
    int* output;
  };
  int output = 0;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_t* clone = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(clone);
    iree_hal_streaming_graph_release(graph);
  });
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  Copy* copy = nullptr;
  IREE_ASSERT_OK(iree_arena_allocate(&graph->arena, sizeof(*copy),
                                     reinterpret_cast<void**>(&copy)));
  *copy = {17, &output};
  iree_hal_streaming_graph_node_t* node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_operation_node(
      graph, nullptr, 0,
      +[](void* user_data) {
        auto* copy = static_cast<Copy*>(user_data);
        *copy->output = copy->value;
        return iree_ok_status();
      },
      copy, &node));
  iree_hal_streaming_graph_node_host(node)->user_data_size = sizeof(*copy);
  IREE_ASSERT_OK(iree_hal_streaming_graph_clone(
      graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE, &clone));
  copy->value = 23;
  iree_hal_streaming_graph_release(graph);
  graph = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      clone, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  iree_hal_streaming_graph_node_t* cloned_node = clone->node_blocks->nodes[0];
  auto* cloned_copy = static_cast<Copy*>(
      iree_hal_streaming_graph_node_host(cloned_node)->user_data);
  EXPECT_EQ(cloned_copy->value, 17);
  cloned_copy->value = 31;
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(output, 17);
}

TEST_F(GraphExecTest, UpdatePreservesParametersOfPendingHostOperations) {
  struct Gate {
    // Publishes that the first callback holds the frontend worker.
    std::binary_semaphore entered{0};
    // Allows each launch to continue after its update/inspection boundary.
    std::binary_semaphore release{0};
  } gate;
  struct Value {
    // Shared by graph snapshots and their pending host operations.
    iree_hal_resource_t resource;
    // Immutable value read by the operation.
    int value;
    // Records reclamation independently of graph metadata lifetime.
    std::atomic<int>* destroyed;
  };
  static const iree_hal_resource_vtable_t value_vtable = {
      .destroy =
          +[](iree_hal_resource_t* resource) {
            auto* value = reinterpret_cast<Value*>(resource);
            value->destroyed->fetch_add(1, std::memory_order_release);
            delete value;
          },
  };
  std::atomic<int> destroyed{0};
  struct Copy {
    // Immutable resource referenced by the snapshotted parameters.
    Value* value;
    // Application output retained until the launch completes.
    int* output;
  };
  int output = 0;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  bool gate_released = false;
  ScopeExit release_handles([&] {
    if (!gate_released) {
      gate.release.release();
    }
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
  });
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* gate_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, nullptr, 0,
      +[](void* user_data) {
        auto* gate = static_cast<Gate*>(user_data);
        gate->entered.release();
        gate->release.acquire();
      },
      &gate, &gate_node));
  iree_hal_streaming_graph_node_t* gate_dependency = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_empty_node(graph, &gate_node, 1,
                                                         &gate_dependency));
  Copy* copy = nullptr;
  IREE_ASSERT_OK(iree_arena_allocate(&graph->arena, sizeof(*copy),
                                     reinterpret_cast<void**>(&copy)));
  auto* initial_value = new Value{{}, 17, &destroyed};
  iree_hal_resource_initialize(&value_vtable, &initial_value->resource);
  *copy = {initial_value, &output};
  iree_hal_streaming_graph_node_t* node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_operation_node(
      graph, &gate_dependency, 1,
      +[](void* user_data) {
        const auto* copy = static_cast<const Copy*>(user_data);
        *copy->output = copy->value->value;
        return iree_ok_status();
      },
      copy, &node));
  iree_hal_streaming_graph_node_host(node)->user_data_size = sizeof(*copy);
  iree_hal_streaming_graph_node_host(node)->resource = &initial_value->resource;
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  gate.entered.acquire();

  // Rebuilding releases the compiled arena while the old launch still owns a
  // pending operation. Its captured parameters must survive that release.
  auto* updated_value = new Value{{}, 31, &destroyed};
  iree_hal_resource_initialize(&value_vtable, &updated_value->resource);
  iree_hal_resource_release(iree_hal_streaming_graph_node_host(node)->resource);
  iree_hal_streaming_graph_node_host(node)->resource = &updated_value->resource;
  copy->value = updated_value;
  iree_hal_streaming_graph_node_t* error_node = nullptr;
  iree_hal_streaming_graph_exec_update_result_t update_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_update(
      executable, graph, &error_node, &update_result));
  EXPECT_EQ(update_result, IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS);
  EXPECT_EQ(destroyed.load(std::memory_order_acquire), 0);
  gate.release.release();
  gate_released = true;
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(output, 17);
  EXPECT_EQ(destroyed.load(std::memory_order_acquire), 1);

  gate.release.release();
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(output, 31);
}

TEST_F(GraphExecTest, QueuedReplaysPreserveEveryHostPartition) {
  constexpr uint32_t kNodeCount = 96;
  constexpr uint32_t kLaunchCount = 4;
  struct Sequence {
    // Holds the first invocation while all replays are submitted.
    std::binary_semaphore entered{0};
    // Releases the first invocation without imposing sleeps on worker timing.
    std::binary_semaphore release{0};
    // Next expected callback ordinal across all invocations.
    uint32_t next = 0;
    // Records any node running before its own predecessor.
    bool ordered = true;
  } sequence;
  struct Call {
    // Caller-owned state, live until stream completion.
    Sequence* sequence;
    // Position of this callback in each graph invocation.
    uint32_t index;
  };
  std::array<Call, kNodeCount> calls;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  bool released = false;
  ScopeExit release_handles([&] {
    if (!released) {
      sequence.release.release();
    }
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
  });
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* tail = nullptr;
  for (uint32_t i = 0; i < kNodeCount; ++i) {
    calls[i] = {&sequence, i};
    iree_hal_streaming_graph_node_t* node = nullptr;
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
        graph, tail ? &tail : nullptr, tail ? 1 : 0,
        +[](void* user_data) {
          const auto& call = *static_cast<Call*>(user_data);
          auto& sequence = *call.sequence;
          if (sequence.next == 0) {
            sequence.entered.release();
            sequence.release.acquire();
          }
          sequence.ordered &= call.index == sequence.next % kNodeCount;
          ++sequence.next;
        },
        &calls[i], &node));
    tail = node;
  }
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  for (uint32_t i = 0; i < kLaunchCount; ++i) {
    iree_hal_streaming_graph_exec_launch_result_t result;
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
    if (i == 0) {
      sequence.entered.acquire();
    }
  }
  sequence.release.release();
  released = true;
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_TRUE(sequence.ordered);
  EXPECT_EQ(sequence.next, kNodeCount * kLaunchCount);
}

TEST_F(GraphExecTest, ChildEventWaitInheritsParallelPredecessors) {
  constexpr size_t kFillCount = 64;
  iree_hal_streaming_buffer_t* storage = nullptr;
  iree_hal_streaming_event_t* event = nullptr;
  iree_hal_streaming_graph_t* parent = nullptr;
  iree_hal_streaming_graph_t* child = nullptr;
  iree_hal_streaming_graph_t* empty_child = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(parent);
    iree_hal_streaming_graph_release(child);
    iree_hal_streaming_graph_release(empty_child);
    iree_hal_streaming_event_release(event);
    iree_hal_streaming_memory_release_wrapped_buffer(storage);
  });
  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, kFillCount, &storage));
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &event));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &parent));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &child));
  iree_hal_streaming_graph_node_t* record = nullptr;
  AppendEventRecordChain(parent, &event, 1, &record);
  ASSERT_FALSE(HasFatalFailure());
  std::array<iree_hal_streaming_graph_node_t*, kFillCount> fills;
  for (size_t i = 0; i < kFillCount; ++i) {
    auto fill = iree_hal_streaming_graph_make_fill(
        storage->device_ptr + i, {storage, i}, i + 1, 1, 1, 1, 0);
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_fill_node(parent, &record, 1,
                                                          &fill, &fills[i]));
  }
  iree_hal_streaming_graph_node_t* wait = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_event_node(
      child, nullptr, 0, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT, event,
      &wait));
  iree_hal_streaming_graph_node_t* callback = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      child, &wait, 1,
      +[](void* user_data) {
        const auto* bytes = static_cast<const uint8_t*>(user_data);
        for (size_t i = 0; i < kFillCount; ++i) {
          EXPECT_EQ(bytes[i], i + 1);
        }
      },
      storage->host_ptr, &callback));
  iree_hal_streaming_graph_node_t* child_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      parent, fills.data(), fills.size(), child, &child_node));
  // The empty child owns the final signal joining the preceding callback.
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &empty_child));
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      parent, &child_node, 1, empty_child, nullptr));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      parent, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  for (int replay = 0; replay < 3; ++replay) {
    memset(storage->host_ptr, 0, kFillCount);
    iree_hal_streaming_graph_exec_launch_result_t result;
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
    iree_hal_streaming_recorded_point_t point = {};
    iree_hal_streaming_event_acquire_recorded_point(event, &point);
    EXPECT_TRUE(point.requires_independent_queue);
    iree_hal_streaming_event_release_recorded_point(&point);
    IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  }
}

TEST_F(GraphExecTest, FailedUpdatePreservesThePreviousExecutable) {
  struct AllocationControl {
    // Number of graph-owned host allocations attempted during this update.
    size_t allocation_count = 0;
    // Allocation to reject, or SIZE_MAX for ordinary allocation behavior.
    size_t fail_index = SIZE_MAX;
  } allocation_control;
  const iree_allocator_t allocator = {
      .self = &allocation_control,
      .ctl =
          +[](void* self, iree_allocator_command_t command,
              const void* parameters, void** pointer) {
            auto* control = static_cast<AllocationControl*>(self);
            if (command != IREE_ALLOCATOR_COMMAND_FREE &&
                control->allocation_count++ == control->fail_index) {
              return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
            }
            const auto system = iree_allocator_system();
            return system.ctl(system.self, command, parameters, pointer);
          },
  };
  std::array<int, 2> calls = {};
  constexpr size_t kCapacity = 64;
  iree_hal_streaming_buffer_t* storage = nullptr;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_t* replacement = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(replacement);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_memory_release_wrapped_buffer(storage);
  });
  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, 2 * kCapacity, &storage));
  auto build = [&](size_t length, uint8_t pattern, int* count,
                   iree_hal_streaming_graph_t** out_graph) {
    IREE_ASSERT_OK(iree_hal_streaming_graph_create(
        context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, allocator, out_graph));
    const auto fill = iree_hal_streaming_graph_make_fill(
        storage->device_ptr, {storage, 0}, pattern, 1, length, 1, 0);
    iree_hal_streaming_graph_node_t* fill_node = nullptr;
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_fill_node(
        *out_graph, nullptr, 0, &fill, &fill_node));
    iree_hal_streaming_graph_node_t* copy_node = nullptr;
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_copy_ptr_node(
        *out_graph, &fill_node, 1, storage->device_ptr + kCapacity,
        storage->device_ptr, length, &copy_node));
    IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
        *out_graph, &copy_node, 1, [](void* p) { ++*static_cast<int*>(p); },
        count, nullptr));
  };
  ASSERT_NO_FATAL_FAILURE(build(16, 0x33, &calls[0], &graph));
  ASSERT_NO_FATAL_FAILURE(build(48, 0x77, &calls[1], &replacement));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  auto check = [&](size_t length, uint8_t pattern) {
    auto* bytes = static_cast<uint8_t*>(storage->host_ptr);
    memset(bytes, 0, 2 * kCapacity);
    iree_hal_streaming_graph_exec_launch_result_t launch_result;
    IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                        &launch_result));
    IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
    for (size_t i = 0; i < kCapacity; ++i) {
      EXPECT_EQ(bytes[i], i < length ? pattern : 0);
      EXPECT_EQ(bytes[i + kCapacity], i < length ? pattern : 0);
    }
  };

  // Count the allocations of a successful growth. Fail each allocation in
  // the reverse edit and observe both device operations and the host call.
  allocation_control.allocation_count = 0;
  iree_hal_streaming_graph_node_t* error_node = nullptr;
  iree_hal_streaming_graph_exec_update_result_t update_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_update(
      executable, replacement, &error_node, &update_result));
  const size_t allocation_count = allocation_control.allocation_count;
  ASSERT_GT(allocation_count, 0u);
  for (size_t failure_index = 0; failure_index < allocation_count;
       ++failure_index) {
    SCOPED_TRACE(failure_index);
    allocation_control.allocation_count = 0;
    allocation_control.fail_index = failure_index;
    iree_status_t status = iree_hal_streaming_graph_exec_update(
        executable, graph, &error_node, &update_result);
    allocation_control.fail_index = SIZE_MAX;
    IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED, status);
    EXPECT_EQ(update_result, IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR);
    ASSERT_NO_FATAL_FAILURE(check(48, 0x77));
    EXPECT_EQ(calls[0], 0);
    EXPECT_EQ(calls[1], static_cast<int>(failure_index + 1));
  }
  allocation_control.allocation_count = 0;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_update(
      executable, graph, &error_node, &update_result));
  EXPECT_EQ(allocation_count, allocation_control.allocation_count);
  ASSERT_NO_FATAL_FAILURE(check(16, 0x33));
  EXPECT_EQ(calls[0], 1);
}

TEST_F(GraphExecTest, BatchMemoryNodePreservesWriteSemantics) {
  iree_hal_pool_t* memory_pool = nullptr;
  iree_hal_buffer_t* buffer = nullptr;
  iree_hal_buffer_mapping_t mapping = {};
  iree_hal_streaming_retained_buffer_ref_t target = {};
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_t* clone_graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(clone_graph);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_retained_buffer_ref_deinitialize(&target);
    if (mapping.contents.data) {
      IREE_EXPECT_OK(iree_hal_buffer_unmap_range(&mapping));
    }
    iree_hal_buffer_release(buffer);
    iree_hal_pool_release(memory_pool);
  });

  const hrx_memory_type_t memory_type =
      HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_DEVICE_VISIBLE;
  IREE_ASSERT_OK(hrx_mem_pool_backing_retain_allocation_source(
      device_entry_.hrx_device, memory_type, HRX_BUFFER_USAGE_DEFAULT,
      &memory_pool));
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      memory_pool,
      iree_hal_make_pool_reservation_request(sizeof(uint64_t),
                                             /*min_alignment=*/0),
      iree_infinite_timeout(), &buffer));
  IREE_ASSERT_OK(iree_hal_buffer_map_range(
      buffer, IREE_HAL_MAPPING_MODE_PERSISTENT, IREE_HAL_MEMORY_ACCESS_ALL,
      IREE_HAL_BUFFER_MAP_FLAG_NONE,
      /*local_byte_offset=*/0, sizeof(uint64_t), &mapping));
  ASSERT_NE(mapping.contents.data, nullptr);
  *reinterpret_cast<uint64_t*>(mapping.contents.data) = 0;
  IREE_ASSERT_OK(hrx_buffer_create_from_hal(
      buffer, device_entry_.hrx_device->group, memory_type, sizeof(uint64_t),
      mapping.contents.data, &target.owner));
  target.execution_buffer = target.owner;
  hrx_buffer_retain(target.execution_buffer);
  target.memory_type = memory_type;
  target.allocation_size = sizeof(uint64_t);
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));

  const hrx_atomic_operation_t operation = {
      .kind = HRX_ATOMIC_OPERATION_STORE,
      .width = HRX_ATOMIC_WIDTH_64,
      .flags = HRX_ATOMIC_FLAG_RELEASE | HRX_ATOMIC_FLAG_SYSTEM_SCOPE,
      .target = target.execution_buffer,
      .target_offset = target.offset,
      .params = {.store = {.value = 47}},
  };
  const uint32_t public_params = 0x12345678u;
  const uint64_t public_operation = 0x87654321u;
  iree_hal_streaming_graph_node_t* node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_batch_mem_op_node(
      graph, /*dependencies=*/nullptr, /*dependency_count=*/0, &public_params,
      sizeof(public_params), &public_operation, sizeof(public_operation),
      &operation, /*operation_count=*/1, &node));
  ASSERT_NE(node, nullptr);
  ASSERT_EQ(1u, iree_hal_streaming_graph_node_batch_mem_op(node)
                    ->command.operation_count);
  EXPECT_EQ(operation.flags, iree_hal_streaming_graph_node_batch_mem_op(node)
                                 ->command.operations[0]
                                 .flags);
  EXPECT_EQ(operation.width, iree_hal_streaming_graph_node_batch_mem_op(node)
                                 ->command.operations[0]
                                 .width);
  EXPECT_EQ(operation.params.store.value,
            iree_hal_streaming_graph_node_batch_mem_op(node)
                ->command.operations[0]
                .params.store.value);
  EXPECT_EQ(target.execution_buffer,
            iree_hal_streaming_graph_node_batch_mem_op(node)
                ->command.operations[0]
                .target);
  EXPECT_EQ(target.offset, iree_hal_streaming_graph_node_batch_mem_op(node)
                               ->command.operations[0]
                               .target_offset);

  IREE_ASSERT_OK(iree_hal_streaming_graph_clone(
      graph, IREE_HAL_STREAMING_GRAPH_CLONE_MODE_TEMPLATE, &clone_graph));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      clone_graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE,
      &executable));
  iree_hal_streaming_graph_exec_launch_result_t launch_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS, launch_result);
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_EQ(47u, *reinterpret_cast<uint64_t*>(mapping.contents.data));
}

TEST_F(GraphExecTest,
       ExternalCaptureKeepsTheIncomingFrontierAndReplaysTheRecord) {
  iree_hal_streaming_event_t* first = nullptr;
  iree_hal_streaming_event_t* second = nullptr;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    iree_hal_streaming_graph_exec_release(executable);
    if (first) {
      iree_hal_streaming_event_clear_capture(first);
    }
    if (second) {
      iree_hal_streaming_event_clear_capture(second);
    }
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_event_release(first);
    iree_hal_streaming_event_release(second);
  });
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &first));
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_DISABLE_TIMING,
      iree_allocator_system(), &second));
  IREE_ASSERT_OK(iree_hal_streaming_begin_capture(
      stream_, IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL));
  IREE_ASSERT_OK(iree_hal_streaming_event_record(
      first, stream_, /*capture_external_record=*/true));
  IREE_ASSERT_OK(iree_hal_streaming_event_record(
      second, stream_, /*capture_external_record=*/true));
  IREE_ASSERT_OK(iree_hal_streaming_end_capture(stream_, &graph));
  ASSERT_EQ(2u, graph->node_count);
  auto* first_node = graph->node_blocks->nodes[0];
  auto* second_node = graph->node_blocks->nodes[1];
  ASSERT_EQ(IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD, first_node->type);
  ASSERT_EQ(IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD, second_node->type);
  EXPECT_EQ(first, iree_hal_streaming_graph_node_event(first_node)->event);
  EXPECT_EQ(second, iree_hal_streaming_graph_node_event(second_node)->event);
  ASSERT_EQ(1u, second_node->dependency_count);
  EXPECT_EQ(first_node,
            iree_hal_streaming_graph_node_dependencies(second_node)[0]);
  EXPECT_EQ(0u, first->capture_dependency_count);
  ASSERT_EQ(1u, second->capture_dependency_count);
  EXPECT_EQ(first_node, second->capture_dependencies[0]);

  // Retiring the public handles detaches metadata, while graph-owned event
  // references continue to serve each later launch.
  iree_hal_streaming_event_clear_capture(first);
  iree_hal_streaming_event_clear_capture(second);
  EXPECT_EQ(nullptr, first->capture_graph);
  EXPECT_EQ(nullptr, second->capture_graph);
  // Borrowed from the graph node after the caller releases its references.
  iree_hal_streaming_event_t* recorded_second = second;
  iree_hal_streaming_event_release(first);
  first = nullptr;
  iree_hal_streaming_event_release(second);
  second = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));
  for (int launch = 0; launch < 2; ++launch) {
    iree_hal_streaming_graph_exec_launch_result_t result;
    IREE_ASSERT_OK(
        iree_hal_streaming_graph_exec_launch(executable, stream_, &result));
    EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS, result);
    IREE_ASSERT_OK(iree_hal_streaming_event_synchronize(recorded_second));
    EXPECT_EQ(nullptr, recorded_second->capture_graph);
  }
}

// A replayed event record ends its event's association with the graph a
// capture-time record left on it, and the launch releases every reference it
// takes over exactly once.
//
// The records are split across a parent graph and a child graph so the child's
// walk claims room in the same storage the parent's does, and there are more of
// them than the sixteen cells one chunk of that storage holds, so the walk has
// to grow it and carry across the growth what it already collected. The test
// keeps no reference to the capture graph, so the launch drops the last one and
// the release of the context the graph retained counts the destruction.
TEST_F(GraphExecTest, ReplayedEventRecordsDropEveryCapturedGraphReference) {
  static constexpr iree_host_size_t kChildEventCount = 7;
  static constexpr iree_host_size_t kParentEventCount = 10;
  std::array<iree_hal_streaming_event_t*, kChildEventCount + kParentEventCount>
      events = {};
  iree_hal_streaming_graph_t* child_graph = nullptr;
  iree_hal_streaming_graph_t* parent_graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  // Hands these handles back, on the assertion failure paths as much as on the
  // last line. They start null and a release takes null, so a body cut short
  // hands back only what it reached. The capture graph is not among them: the
  // test drops its reference mid-body on purpose, to leave the events holding
  // the last ones.
  ScopeExit release_handles([&] {
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(parent_graph);
    iree_hal_streaming_graph_release(child_graph);
    for (iree_hal_streaming_event_t* event : events) {
      iree_hal_streaming_event_release(event);
    }
  });

  for (iree_hal_streaming_event_t*& event : events) {
    IREE_ASSERT_OK(iree_hal_streaming_event_create(
        context_, IREE_HAL_STREAMING_EVENT_FLAG_NONE, iree_allocator_system(),
        &event));
  }

  // Associates every event with one capture graph.
  IREE_ASSERT_OK(iree_hal_streaming_begin_capture(
      stream_, IREE_HAL_STREAMING_CAPTURE_MODE_GLOBAL));
  for (iree_hal_streaming_event_t* event : events) {
    IREE_ASSERT_OK(iree_hal_streaming_event_record(
        event, stream_, /*capture_external_record=*/false));
  }
  iree_hal_streaming_graph_t* captured_graph = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_end_capture(stream_, &captured_graph));
  ASSERT_NE(captured_graph, nullptr);
  for (iree_hal_streaming_event_t* event : events) {
    ASSERT_EQ(event->capture_graph, captured_graph);
  }

  // Leaves the events holding the only references to the capture graph.
  iree_hal_streaming_graph_release(captured_graph);

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &child_graph));
  iree_hal_streaming_graph_node_t* child_tail = nullptr;
  AppendEventRecordChain(child_graph, events.data(), kChildEventCount,
                         &child_tail);
  ASSERT_FALSE(HasFatalFailure());

  // The child graph node leads, so the parent's own record nodes are walked
  // after the child's and on top of the room the child claimed.
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &parent_graph));
  iree_hal_streaming_graph_node_t* parent_tail = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      parent_graph, /*dependencies=*/nullptr, /*dependency_count=*/0,
      child_graph, &parent_tail));
  AppendEventRecordChain(parent_graph, events.data() + kChildEventCount,
                         kParentEventCount, &parent_tail);
  ASSERT_FALSE(HasFatalFailure());

  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      parent_graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec));

  // A graph holds a reference to the context that created it and drops it when
  // it is destroyed, so one release across the launch is the capture graph and
  // nothing else.
  const int32_t context_references_before =
      iree_atomic_ref_count_load(&context_->ref_count);
  iree_hal_streaming_graph_exec_launch_result_t launch_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR;
  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS, launch_result);
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));

  for (iree_hal_streaming_event_t* event : events) {
    EXPECT_EQ(event->capture_graph, nullptr);
  }
  EXPECT_EQ(context_references_before - 1,
            iree_atomic_ref_count_load(&context_->ref_count))
      << "the launch destroyed the capture graph a number of times other than "
         "once";
}

// An instantiated executable takes an event node's event only from the context
// that created the graph, which is the rule the template setters hold every
// other way of naming an event node's event to. A launch relies on it for a
// record node: it answers for every record it holds by comparing the launching
// stream's context with its own, and a record block naming an event of some
// third context would make those two questions different ones. A wait node is
// held to the same rule because the template setter holds both node types to
// it, so retargeting cannot seat an event the template would have refused.
TEST_F(GraphExecTest, ExecEventNodeTakesOnlyItsOwnContextsEvent) {
  std::atomic<bool> original_called = false;
  std::atomic<bool> replacement_called = false;
  iree_hal_streaming_context_t* other_context = nullptr;
  iree_hal_streaming_event_t* event = nullptr;
  iree_hal_streaming_event_t* replacement = nullptr;
  iree_hal_streaming_event_t* other_context_event = nullptr;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  // Hands back whatever was built, on the assertion failure paths as much as
  // on the last line.
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_event_release(other_context_event);
    iree_hal_streaming_event_release(replacement);
    iree_hal_streaming_event_release(event);
    iree_hal_streaming_context_release(other_context);
  });

  iree_hal_streaming_context_flags_t context_flags = {
      .scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO,
  };
  IREE_ASSERT_OK(iree_hal_streaming_context_create(
      &device_entry_, context_flags, iree_allocator_system(), &other_context));

  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_NONE, iree_allocator_system(),
      &event));
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_NONE, iree_allocator_system(),
      &replacement));
  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      other_context, IREE_HAL_STREAMING_EVENT_FLAG_NONE,
      iree_allocator_system(), &other_context_event));

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  iree_hal_streaming_graph_node_t* record_node = nullptr;
  AppendEventRecordChain(graph, &event, /*count=*/1, &record_node);
  ASSERT_FALSE(HasFatalFailure());
  iree_hal_streaming_graph_node_t* wait_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_event_node(
      graph, &record_node, /*dependency_count=*/1,
      IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT, event, &wait_node));
  iree_hal_streaming_graph_node_t* host_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      graph, &wait_node, 1, SetFlag, &original_called, &host_node));

  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec));

  iree_status_t status = iree_hal_streaming_graph_exec_set_event_node_event(
      exec, record_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD,
      other_context_event);
  EXPECT_EQ(IREE_STATUS_INVALID_ARGUMENT, iree_status_code(status))
      << "an executable took a record node event from another context, which a "
         "launch would only find out at the record itself, with the blocks "
         "ahead of it already submitted";
  iree_status_free(status);

  status = iree_hal_streaming_graph_exec_set_event_node_event(
      exec, wait_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT,
      other_context_event);
  EXPECT_EQ(IREE_STATUS_INVALID_ARGUMENT, iree_status_code(status))
      << "an executable took a wait node event from another context, which the "
         "template setter refuses for a wait node just as it does for a record "
         "one";
  iree_status_free(status);

  // The refusals are the context rule and not a blanket one.
  IREE_EXPECT_OK(iree_hal_streaming_graph_exec_set_event_node_event(
      exec, record_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_RECORD,
      replacement));
  IREE_EXPECT_OK(iree_hal_streaming_graph_exec_set_event_node_event(
      exec, wait_node, IREE_HAL_STREAMING_GRAPH_NODE_TYPE_EVENT_WAIT,
      replacement));

  // A later parameter update recompiles the graph and must preserve both
  // event replacements while leaving their template nodes untouched.
  iree_hal_streaming_graph_exec_edit_t edit;
  auto* private_node =
      iree_hal_streaming_graph_exec_lock_node(exec, host_node, &edit);
  iree_hal_streaming_graph_node_host(private_node)->user_data =
      &replacement_called;
  status = iree_hal_streaming_graph_exec_rebuild_locked(exec, &edit);
  iree_hal_streaming_graph_exec_end_edit(exec, &edit);
  IREE_ASSERT_OK(status);
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(
      iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  EXPECT_FALSE(original_called.load());
  EXPECT_TRUE(replacement_called.load());
  EXPECT_EQ(iree_hal_streaming_graph_node_event(record_node)->event, event);
  EXPECT_EQ(iree_hal_streaming_graph_node_event(wait_node)->event, event);
  iree_hal_streaming_recorded_point_t point;
  iree_hal_streaming_event_acquire_recorded_point(event, &point);
  EXPECT_EQ(point.semaphore, nullptr);
  iree_hal_streaming_event_release_recorded_point(&point);
  iree_hal_streaming_event_acquire_recorded_point(replacement, &point);
  EXPECT_NE(point.semaphore, nullptr);
  iree_hal_streaming_event_release_recorded_point(&point);
}

// A launch answers the cross-context record rule once for the whole executable,
// and a record buried in a child graph is one of the records it answers for:
// instantiating a child graph node folds the child's answer into the parent's,
// so the launch below is refused before any of the graph is submitted.
//
// Nothing else in this executable would report the refusal in time. The
// parent's own walk holds no record node, so without the fold the launch would
// submit the host call ahead of the child and only reach the rule at the
// child's record block, leaving that host call in flight on a stream whose
// timeline the failed launch never advanced.
//
// The host-node read is what carries the fold. Drop the fold and the launch is
// still refused with the same code and the same message, raised by the child's
// own record block from inside the walk, so the status read below passes
// either way: it pins that the refusal reaches the caller, not where it was
// decided. Weaken the host-node read and nothing here tells the fold from its
// absence.
TEST_F(GraphExecTest, ChildGraphRecordRefusesALaunchOnAnotherContextsStream) {
  iree_hal_streaming_context_t* other_context = nullptr;
  iree_hal_streaming_stream_t* other_stream = nullptr;
  iree_hal_streaming_event_t* event = nullptr;
  iree_hal_streaming_graph_t* child_graph = nullptr;
  iree_hal_streaming_graph_t* parent_graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  // Hands back whatever was built, on the assertion failure paths as much as
  // on the last line. Releasing the stream and the context is what drains and
  // unregisters them, and the fixture shuts the device down either way.
  ScopeExit release_handles([&] {
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(parent_graph);
    iree_hal_streaming_graph_release(child_graph);
    iree_hal_streaming_event_release(event);
    iree_hal_streaming_stream_release(other_stream);
    iree_hal_streaming_context_release(other_context);
  });

  iree_hal_streaming_context_flags_t context_flags = {
      .scheduling_mode = IREE_HAL_STREAMING_SCHEDULING_MODE_AUTO,
  };
  IREE_ASSERT_OK(iree_hal_streaming_context_create(
      &device_entry_, context_flags, iree_allocator_system(), &other_context));
  IREE_ASSERT_OK(iree_hal_streaming_stream_create(
      other_context, /*queue_params=*/nullptr,
      IREE_HAL_STREAMING_STREAM_FLAG_NONE,
      /*priority=*/0, iree_allocator_system(), &other_stream));

  IREE_ASSERT_OK(iree_hal_streaming_event_create(
      context_, IREE_HAL_STREAMING_EVENT_FLAG_NONE, iree_allocator_system(),
      &event));

  // The executable's only record node sits in the child graph.
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &child_graph));
  iree_hal_streaming_graph_node_t* child_tail = nullptr;
  AppendEventRecordChain(child_graph, &event, /*count=*/1, &child_tail);
  ASSERT_FALSE(HasFatalFailure());

  // The host node depends on nothing and the child graph node depends on it, so
  // the host call is the block a launch submits first and the child's record
  // the block that would refuse it. Whether the host node ran is how the test
  // sees what a refused launch had already submitted.
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &parent_graph));
  iree_hal_streaming_graph_node_t* host_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      parent_graph, /*dependencies=*/nullptr, /*dependency_count=*/0, &SetFlag,
      &graph_host_node_ran_, &host_node));
  iree_hal_streaming_graph_node_t* child_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      parent_graph, &host_node, /*dependency_count=*/1, child_graph,
      &child_node));

  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      parent_graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &exec));

  iree_hal_streaming_graph_exec_launch_result_t launch_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
  iree_status_t status =
      iree_hal_streaming_graph_exec_launch(exec, other_stream, &launch_result);
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_ERROR, launch_result);
  EXPECT_EQ(IREE_STATUS_INCOMPATIBLE, iree_status_code(status))
      << "a launch on another context's stream was accepted for an executable "
         "whose only record sits in a child graph";
  iree_status_free(status);

  // Releasing the executable drains any partially accepted work. The stream
  // must remain usable, and the preceding graph callback must never run.
  iree_hal_streaming_graph_exec_release(exec);
  exec = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_launch_host_function(other_stream, &SetFlag,
                                                         &stream_marker_ran_));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(other_stream));
  ASSERT_TRUE(stream_marker_ran_.load(std::memory_order_acquire));
  EXPECT_FALSE(graph_host_node_ran_.load(std::memory_order_acquire))
      << "the node ahead of the refused record ran, so the launch submitted "
         "part of the graph and then failed";
}

// An updated executable carries the cooperative requirement of a nested graph
// to the final launch. The launch must query the actual cooperative queue and
// reject the whole executable before reserving a stream point or submitting
// the host-call block that precedes the child.
TEST_F(GraphExecTest,
       UpdatedChildCooperativeDispatchPreflightsBeforePrefixAndReservation) {
  AtomicPreflightExecutable test_executable = {};
  iree_hal_streaming_module_t* module = nullptr;
  iree_hal_streaming_graph_t* original_child_graph = nullptr;
  iree_hal_streaming_graph_t* original_parent_graph = nullptr;
  iree_hal_streaming_graph_t* updated_child_graph = nullptr;
  iree_hal_streaming_graph_t* updated_parent_graph = nullptr;
  iree_hal_streaming_graph_exec_t* exec = nullptr;
  AtomicPreflightQueue test_queue = {};
  iree_hal_queue_t* original_queue = nullptr;
  bool wrapper_installed = false;

  iree_hal_streaming_loaded_executable_t loaded_executable = {};
  ScopeExit release_handles([&] {
    if (wrapper_installed) {
      iree_hal_queue_t* installed_queue =
          ReplaceGraphExecTestQueue(stream_, original_queue);
      iree_hal_queue_release(installed_queue);
    }
    iree_hal_streaming_graph_exec_release(exec);
    iree_hal_streaming_graph_release(updated_parent_graph);
    iree_hal_streaming_graph_release(updated_child_graph);
    iree_hal_streaming_graph_release(original_parent_graph);
    iree_hal_streaming_graph_release(original_child_graph);
    iree_hal_streaming_module_release(module);
    hrx_executable_release(loaded_executable.executable);
  });

  iree_hal_executable_initialize(
      iree_hal_queue_family(stream_->hrx_stream->hal_queue),
      &kAtomicPreflightExecutableVtable, &test_executable.base);
  IREE_ASSERT_OK(hrx_executable_create_from_hal(
      context_->device_entry->hrx_device, &test_executable.base,
      &loaded_executable.executable));
  IREE_ASSERT_OK(HRX_CALL(hrx_executable_export_count(
      loaded_executable.executable, &loaded_executable.export_count)));
  IREE_ASSERT_OK(iree_hal_streaming_module_create_from_loaded_executables(
      context_, /*retain_context=*/false, 1, &loaded_executable,
      iree_allocator_system(), &module));
  ASSERT_EQ(1u, module->symbol_count);
  iree_hal_streaming_symbol_t* symbol = &module->symbols[0];

  const iree_hal_streaming_dispatch_params_t original_dispatch = {
      .grid_dim = {1, 1, 1},
      .block_dim = {1, 1, 1},
      .shared_memory_bytes = 0,
      .buffer = nullptr,
      .buffer_size = 0,
      .flags = IREE_HAL_STREAMING_DISPATCH_FLAG_COOPERATIVE,
      .workitem_count = {},
      .binding_function = nullptr,
  };
  iree_hal_streaming_dispatch_params_t updated_dispatch = original_dispatch;
  updated_dispatch.grid_dim[0] = 2;
  updated_dispatch.block_dim[0] = 2;
  updated_dispatch.block_dim[1] = 3;
  updated_dispatch.block_dim[2] = 4;
  updated_dispatch.shared_memory_bytes = 128;

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &original_child_graph));
  iree_hal_streaming_graph_node_t* original_kernel_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_kernel_node(
      original_child_graph, /*dependencies=*/nullptr, /*dependency_count=*/0,
      symbol, &original_dispatch, &original_kernel_node));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &original_parent_graph));
  iree_hal_streaming_graph_node_t* original_host_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      original_parent_graph, /*dependencies=*/nullptr, /*dependency_count=*/0,
      &SetFlag, &graph_host_node_ran_, &original_host_node));
  iree_hal_streaming_graph_node_t* original_child_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      original_parent_graph, &original_host_node, /*dependency_count=*/1,
      original_child_graph, &original_child_node));

  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &updated_child_graph));
  iree_hal_streaming_graph_node_t* updated_kernel_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_kernel_node(
      updated_child_graph, /*dependencies=*/nullptr, /*dependency_count=*/0,
      symbol, &updated_dispatch, &updated_kernel_node));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &updated_parent_graph));
  iree_hal_streaming_graph_node_t* updated_host_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_host_call_node(
      updated_parent_graph, /*dependencies=*/nullptr, /*dependency_count=*/0,
      &SetFlag, &graph_host_node_ran_, &updated_host_node));
  iree_hal_streaming_graph_node_t* updated_child_node = nullptr;
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_child_graph_node(
      updated_parent_graph, &updated_host_node, /*dependency_count=*/1,
      updated_child_graph, &updated_child_node));

  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      original_parent_graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE,
      &exec));
  iree_hal_streaming_graph_node_t* update_error_node = nullptr;
  iree_hal_streaming_graph_exec_update_result_t update_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_update(
      exec, updated_parent_graph, &update_error_node, &update_result));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS, update_result);
  EXPECT_EQ(nullptr, update_error_node);

  original_queue = stream_->hrx_stream->hal_queue;
  InitializeAtomicPreflightQueue(original_queue, &test_queue);
  EXPECT_EQ(original_queue,
            ReplaceGraphExecTestQueue(stream_, &test_queue.base));
  wrapper_installed = true;

  iree_slim_mutex_lock(&stream_->mutex);
  const uint64_t initial_pending_value = stream_->hrx_stream->timepoint;
  iree_slim_mutex_unlock(&stream_->mutex);
  uint64_t initial_timeline_value = 0;
  IREE_ASSERT_OK(iree_hal_semaphore_query(StreamTimeline(stream_),
                                          &initial_timeline_value));

  iree_hal_streaming_graph_exec_launch_result_t launch_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
  iree_status_t status =
      iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result);
  EXPECT_EQ(IREE_STATUS_OUT_OF_RANGE, iree_status_code(status));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_COOPERATIVE_TOO_LARGE,
            launch_result);
  iree_status_free(status);
  EXPECT_EQ(1,
            test_queue.concurrency_query_count.load(std::memory_order_acquire));
  EXPECT_EQ(0, test_queue.submission_count.load(std::memory_order_acquire));
  EXPECT_FALSE(graph_host_node_ran_.load(std::memory_order_acquire));

  iree_slim_mutex_lock(&stream_->mutex);
  const uint64_t pending_after_prefix_check = stream_->hrx_stream->timepoint;
  // A timeline at its maximum makes any reservation fail with overflow.
  // Cooperative preflight must therefore win error precedence and keep the
  // otherwise side-effect-free reservation path unobserved.
  stream_->hrx_stream->timepoint = IREE_HAL_SEMAPHORE_MAX_VALUE;
  iree_slim_mutex_unlock(&stream_->mutex);
  EXPECT_EQ(initial_pending_value, pending_after_prefix_check);

  launch_result = IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_SUCCESS;
  status = iree_hal_streaming_graph_exec_launch(exec, stream_, &launch_result);
  EXPECT_EQ(IREE_STATUS_OUT_OF_RANGE, iree_status_code(status));
  EXPECT_EQ(IREE_HAL_STREAMING_GRAPH_EXEC_LAUNCH_COOPERATIVE_TOO_LARGE,
            launch_result);
  iree_status_free(status);

  iree_slim_mutex_lock(&stream_->mutex);
  const uint64_t pending_after_reservation_check =
      stream_->hrx_stream->timepoint;
  stream_->hrx_stream->timepoint = initial_pending_value;
  iree_slim_mutex_unlock(&stream_->mutex);
  EXPECT_EQ(IREE_HAL_SEMAPHORE_MAX_VALUE, pending_after_reservation_check);
  EXPECT_EQ(2,
            test_queue.concurrency_query_count.load(std::memory_order_acquire));
  EXPECT_EQ(2u, test_queue.queried_params.workgroup_size[0]);
  EXPECT_EQ(3u, test_queue.queried_params.workgroup_size[1]);
  EXPECT_EQ(4u, test_queue.queried_params.workgroup_size[2]);
  EXPECT_EQ(128u, test_queue.queried_params.dynamic_workgroup_local_memory);
  EXPECT_EQ(0, test_queue.submission_count.load(std::memory_order_acquire));

  uint64_t final_timeline_value = 0;
  IREE_ASSERT_OK(
      iree_hal_semaphore_query(StreamTimeline(stream_), &final_timeline_value));
  EXPECT_EQ(initial_timeline_value, final_timeline_value);
}

TEST_F(GraphExecTest, NoOpGraphUpdatePreservesImmutableRecording) {
  constexpr size_t kSize = 32;
  iree_hal_streaming_buffer_t* storage = nullptr;
  iree_hal_streaming_graph_t* graph = nullptr;
  iree_hal_streaming_graph_exec_t* executable = nullptr;
  ScopeExit release_handles([&] {
    IREE_EXPECT_OK(iree_hal_streaming_stream_synchronize(stream_));
    iree_hal_streaming_graph_exec_release(executable);
    iree_hal_streaming_graph_release(graph);
    iree_hal_streaming_memory_release_wrapped_buffer(storage);
  });
  IREE_ASSERT_OK(iree_hal_streaming_memory_allocate_host_staging(
      context_, kSize, &storage));
  IREE_ASSERT_OK(iree_hal_streaming_graph_create(
      context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
      &graph));
  auto fill = iree_hal_streaming_graph_make_fill(
      storage->device_ptr, {storage, 0}, 0x5au, 1, kSize, 1, 0);
  IREE_ASSERT_OK(iree_hal_streaming_graph_add_fill_node(graph, nullptr, 0,
                                                        &fill, nullptr));
  IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
      graph, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_NONE, &executable));

  // No-op update with identical topology and parameters must succeed without
  // invalidating or corrupting the immutable recording.
  iree_hal_streaming_graph_node_t* error_node = nullptr;
  iree_hal_streaming_graph_exec_update_result_t update_result =
      IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_ERROR;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_update(
      executable, graph, &error_node, &update_result));
  EXPECT_EQ(update_result, IREE_HAL_STREAMING_GRAPH_EXEC_UPDATE_SUCCESS);
  EXPECT_EQ(error_node, nullptr);

  memset(storage->host_ptr, 0, kSize);
  iree_hal_streaming_graph_exec_launch_result_t launch_result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(executable, stream_,
                                                      &launch_result));
  IREE_ASSERT_OK(iree_hal_streaming_stream_synchronize(stream_));
  const auto* bytes = static_cast<const uint8_t*>(storage->host_ptr);
  for (size_t i = 0; i < kSize; ++i) {
    EXPECT_EQ(bytes[i], 0x5au);
  }
}

}  // namespace
