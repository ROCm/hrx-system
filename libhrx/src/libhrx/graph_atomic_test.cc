// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>

#include "hrx_internal.h"
#include "hrx_runtime_cxx.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "stream_lane.h"

namespace {

using Graph =
    hrx::runtime::hrx_ptr<hrx_graph_t, hrx_graph_retain, hrx_graph_release>;
using GraphExec = hrx::runtime::hrx_ptr<hrx_graph_exec_t, hrx_graph_exec_retain,
                                        hrx_graph_exec_release>;
using hrx::runtime::buffer_ptr;
using hrx::runtime::device_group_ptr;
using hrx::runtime::stream_ptr;

// Forwards graph work to a real lane and rejects either the terminal host
// call or the subsequent publication flush.
struct RejectGraphQueue {
  // Queue boundary installed on the attached lane.
  iree_hal_queue_t base;
  // Retained Task queue that owns each accepted point.
  iree_hal_queue_t* target = nullptr;
  // Selects rejection before acceptance of the final signal.
  bool reject_host_call = false;
  // Number of attempts to flush the accepted work.
  uint32_t flush_count = 0;

  static RejectGraphQueue* Cast(iree_hal_queue_t* queue) {
    return reinterpret_cast<RejectGraphQueue*>(queue);
  }

  static void Destroy(iree_hal_queue_t* queue) {
    RejectGraphQueue* self = Cast(queue);
    iree_hal_queue_release(self->target);
    self->target = nullptr;
  }

  static iree_status_t Execute(iree_hal_queue_t* queue,
                               iree_hal_semaphore_list_t waits,
                               iree_hal_semaphore_list_t signals,
                               iree_hal_command_buffer_t* command_buffer,
                               iree_hal_buffer_binding_table_t bindings,
                               iree_hal_queue_execute_flags_t flags) {
    return iree_hal_queue_execute(Cast(queue)->target, waits, signals,
                                  command_buffer, bindings, flags);
  }

  static iree_status_t HostCall(iree_hal_queue_t* queue,
                                iree_hal_semaphore_list_t waits,
                                iree_hal_semaphore_list_t signals,
                                iree_hal_host_call_t call,
                                const uint64_t args[4],
                                iree_hal_host_call_flags_t flags) {
    if (Cast(queue)->reject_host_call) {
      return iree_make_status(IREE_STATUS_ABORTED);
    }
    return iree_hal_queue_host_call(Cast(queue)->target, waits, signals, call,
                                    args, flags);
  }

  static iree_status_t Flush(iree_hal_queue_t* queue) {
    RejectGraphQueue* self = Cast(queue);
    ++self->flush_count;
    return self->reject_host_call ? iree_hal_queue_flush(self->target)
                                  : iree_make_status(IREE_STATUS_ABORTED);
  }

  void Initialize(iree_hal_queue_t* queue) {
    static const iree_hal_queue_vtable_t vtable = {
        .destroy = Destroy,
        .execute = Execute,
        .host_call = HostCall,
        .flush = Flush,
    };
    target = queue;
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

class GraphAtomicTest : public ::testing::Test {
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

    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_create(primary_, 0, stream_.for_output())));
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

  Graph CreateGraph() {
    Graph graph;
    IREE_EXPECT_OK(
        hrx_status_to_iree(hrx_graph_create(device_, 0, graph.for_output())));
    return graph;
  }

  GraphExec Instantiate(hrx_graph_t graph) {
    GraphExec executable;
    IREE_EXPECT_OK(hrx_status_to_iree(
        hrx_graph_instantiate(graph, primary_, 0, executable.for_output())));
    return executable;
  }

  hrx_atomic_operation_t MakeStore(uint32_t value) {
    return {
        .kind = HRX_ATOMIC_OPERATION_STORE,
        .width = HRX_ATOMIC_WIDTH_32,
        .flags = HRX_ATOMIC_FLAG_RELEASE,
        .target = target_.get(),
        .params = {.store = {.value = value}},
    };
  }

  hrx_atomic_operation_t MakeWait() {
    return {
        .kind = HRX_ATOMIC_OPERATION_WAIT,
        .width = HRX_ATOMIC_WIDTH_32,
        .flags = HRX_ATOMIC_FLAG_ACQUIRE,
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

  void CheckTerminalGraph(bool reject_host_call);

  // Retains the Task device and provisioned queue throughout the test.
  hrx_device_group_t group_ = nullptr;
  // Borrowed device with independently acquirable queues.
  hrx_device_t device_ = nullptr;
  // Borrowed queue shared by the test's streams.
  hrx_queue_t primary_ = nullptr;
  // Initial stream, also used to prepare the target.
  stream_ptr stream_;
  // Device storage shared by the waiting and publishing streams.
  buffer_ptr target_;
  // Initial signal in word zero followed by three payload words.
  uint32_t initial_values_[4] = {7, 11, 13, 17};
};

TEST_F(GraphAtomicTest, CopiesDescriptorsAndRetainsTheirHrxTargets) {
  Graph graph = CreateGraph();
  hrx_atomic_operation_t operation = MakeStore(31);
  const int32_t initial_ref_count =
      iree_atomic_ref_count_load(&target_.get()->ref_count);
  const hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &operation,
      .operation_count = 1,
  };
  hrx_graph_node_t node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_atomic_batch_node(graph.get(), nullptr, 0, &attrs, &node)));
  ASSERT_NE(node, nullptr);
  EXPECT_EQ(node->type, HRX_GRAPH_NODE_TYPE_INTERNAL_ATOMIC_BATCH);
  EXPECT_EQ(iree_atomic_ref_count_load(&target_.get()->ref_count),
            initial_ref_count + 1);
  EXPECT_TRUE(graph.get()->has_atomic_batches);
  EXPECT_FALSE(graph.get()->requires_independent_lane);

  operation.params.store.value = 99;
  operation.target = nullptr;
  GraphExec executable = Instantiate(graph.get());
  ASSERT_TRUE(executable);
  EXPECT_FALSE(executable.get()->recording.requires_independent_lane);

  hrx_buffer_t graph_owned_target = target_.get();
  graph.reset();
  target_.reset();
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  uint32_t result = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_d2h_linear(
      stream_.get(), graph_owned_target, 0, &result, sizeof(result))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result, 31u);
}

TEST_F(GraphAtomicTest, RejectsSemanticErrorsWithoutAddingOrRetaining) {
  Graph graph = CreateGraph();
  hrx_atomic_operation_t operation = MakeStore(1);
  operation.target_offset = target_.get()->size - 1;
  const hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &operation,
      .operation_count = 1,
  };
  const int32_t initial_ref_count =
      iree_atomic_ref_count_load(&target_.get()->ref_count);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
                            graph.get(), nullptr, 0, &attrs, nullptr)));
  size_t node_count = 1;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_size(graph.get(), &node_count)));
  EXPECT_EQ(node_count, 0u);
  EXPECT_EQ(iree_atomic_ref_count_load(&target_.get()->ref_count),
            initial_ref_count);

  hrx_runtime_t foreign_runtime = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_runtime_create(
      nullptr, hrx_host_allocator_system(), &foreign_runtime)));
  const hrx_device_create_params_t foreign_params = {.uri = "task://"};
  device_group_ptr foreign_group;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_device_group_create(
      foreign_runtime, 1, &foreign_params, foreign_group.for_output())));
  hrx_runtime_release(foreign_runtime);
  hrx_device_t foreign_device =
      hrx_device_group_get_device(foreign_group.get(), 0);
  stream_ptr foreign_stream;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_create(hrx_device_get_queue(foreign_device, 0, 0), 0,
                        foreign_stream.for_output())));
  buffer_ptr foreign_target;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_allocate(
      foreign_stream.get(), sizeof(uint32_t), HRX_MEMORY_TYPE_DEVICE_LOCAL,
      HRX_BUFFER_USAGE_DEFAULT, foreign_target.for_output())));
  operation = MakeStore(1);
  operation.target = foreign_target.get();
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
                            graph.get(), nullptr, 0, &attrs, nullptr)));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_size(graph.get(), &node_count)));
  EXPECT_EQ(node_count, 0u);
}

TEST_F(GraphAtomicTest, DefersQueueAndTargetCapabilitiesToInstantiation) {
  hrx_atomic_operation_t operation = MakeStore(1);
  operation.flags = HRX_ATOMIC_FLAG_ZERO_COMPUTE;
  Graph unsupported_graph = CreateGraph();
  hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &operation,
      .operation_count = 1,
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      unsupported_graph.get(), nullptr, 0, &attrs, nullptr)));
  GraphExec executable;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      hrx_status_to_iree(hrx_graph_instantiate(
          unsupported_graph.get(), primary_, 0, executable.for_output())));
  EXPECT_FALSE(executable);

  buffer_ptr restricted;
  IREE_ASSERT_OK(hrx_buffer_create_from_hal(
      /*hal_buffer=*/nullptr, group_, HRX_MEMORY_TYPE_HOST_LOCAL,
      sizeof(uint32_t), /*device_ptr=*/nullptr, restricted.for_output()));
  operation = MakeStore(1);
  operation.target = restricted.get();
  Graph inaccessible_graph = CreateGraph();
  attrs.operations = &operation;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      inaccessible_graph.get(), nullptr, 0, &attrs, nullptr)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_PERMISSION_DENIED,
      hrx_status_to_iree(hrx_graph_instantiate(
          inaccessible_graph.get(), primary_, 0, executable.for_output())));
  EXPECT_FALSE(executable);
}

TEST_F(GraphAtomicTest, WaitGraphPreflightsBeforePendingStreamMutation) {
  Graph graph = CreateGraph();
  hrx_atomic_operation_t wait = MakeWait();
  const hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &wait,
      .operation_count = 1,
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      graph.get(), nullptr, 0, &attrs, nullptr)));
  ASSERT_TRUE(graph.get()->requires_independent_lane);
  GraphExec executable = Instantiate(graph.get());
  ASSERT_TRUE(executable);
  ASSERT_TRUE(executable.get()->recording.requires_independent_lane);

  const uint32_t pattern = initial_values_[0];
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_fill_buffer_linear(
      stream_.get(), target_.get(), 0, sizeof(pattern), &pattern,
      sizeof(pattern))));
  iree_hal_command_buffer_t* pending = stream_.get()->pending_cb;
  ASSERT_NE(pending, nullptr);
  const uint64_t original_timepoint = stream_.get()->timepoint;
  stream_.get()->timepoint = IREE_HAL_SEMAPHORE_MAX_VALUE - 1;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_OUT_OF_RANGE,
                        hrx_status_to_iree(hrx_graph_exec_launch(
                            executable.get(), stream_.get())));
  EXPECT_EQ(stream_.get()->pending_cb, pending);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(executable.get()->launch_generation, 0u);

  stream_.get()->timepoint = original_timepoint;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  EXPECT_EQ(stream_.get()->pending_cb, nullptr);
  EXPECT_NE(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(executable.get()->launch_generation, 1u);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

TEST_F(GraphAtomicTest, UpdateReplacesResolvedSemanticsAndLaneRequirement) {
  Graph initial_graph = CreateGraph();
  hrx_atomic_operation_t initial_store = MakeStore(19);
  hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &initial_store,
      .operation_count = 1,
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      initial_graph.get(), nullptr, 0, &attrs, nullptr)));
  GraphExec executable = Instantiate(initial_graph.get());
  ASSERT_TRUE(executable);
  EXPECT_FALSE(executable.get()->recording.requires_independent_lane);

  Graph wait_graph = CreateGraph();
  hrx_atomic_operation_t wait = MakeWait();
  attrs.operations = &wait;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      wait_graph.get(), nullptr, 0, &attrs, nullptr)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_update(executable.get(), wait_graph.get())));
  EXPECT_TRUE(executable.get()->recording.requires_independent_lane);
  wait_graph.reset();

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  const uint64_t wait_point = stream_.get()->timepoint;

  Graph replacement_graph = CreateGraph();
  hrx_atomic_operation_t replacement_store = MakeStore(41);
  attrs.operations = &replacement_store;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      replacement_graph.get(), nullptr, 0, &attrs, nullptr)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_update(executable.get(), replacement_graph.get())));
  EXPECT_FALSE(executable.get()->recording.requires_independent_lane);
  replacement_graph.reset();

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  EXPECT_EQ(ActiveLane(stream_.get()), lane);
  EXPECT_EQ(stream_.get()->timepoint, wait_point + 1);
  EXPECT_EQ(lane->tail, stream_.get()->timepoint);

  uint32_t result = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_d2h_linear(
      stream_.get(), target_.get(), 0, &result, sizeof(result))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result, 41u);
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

class GraphReplayProgressTest : public GraphAtomicTest,
                                public ::testing::WithParamInterface<bool> {};

TEST_P(GraphReplayProgressTest, ReplacementInheritsOnlyUnresolvedProgress) {
  const bool empty = GetParam();
  Graph graph = CreateGraph();
  hrx_atomic_operation_t wait = MakeWait();
  wait.params.wait.value = 23;
  hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &wait,
      .operation_count = 1,
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      graph.get(), nullptr, 0, &attrs, nullptr)));
  GraphExec executable = Instantiate(graph.get());
  ASSERT_TRUE(executable);
  Graph replacement = CreateGraph();
  if (!empty) {
    hrx_atomic_operation_t store = MakeStore(41);
    attrs.operations = &store;
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
        replacement.get(), nullptr, 0, &attrs, nullptr)));
  }
  stream_ptr consumer;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_create(primary_, 0, consumer.for_output())));
  stream_ptr writer;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_create(primary_, 0, writer.for_output())));

  // Both launches must leave the primary queue available to the later writer.
  IREE_EXPECT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  IREE_EXPECT_OK(hrx_status_to_iree(
      hrx_graph_exec_update(executable.get(), replacement.get())));
  IREE_EXPECT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), consumer.get())));
  EXPECT_NE(ActiveLane(consumer.get()), nullptr);
  const hrx_atomic_operation_t release = MakeStore(23);
  IREE_EXPECT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(writer.get(), 1, &release)));
  uint32_t result = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_d2h_linear(
      consumer.get(), target_.get(), 0, &result, sizeof(result))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(consumer.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result, empty ? 23u : 41u);

  // Once the predecessor completes, replay needs no extra queue.
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_synchronize(stream_.get(), HRX_WAIT_FLAG_NONE)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
}

INSTANTIATE_TEST_SUITE_P(EmptyReplacement, GraphReplayProgressTest,
                         ::testing::Bool());

TEST_F(GraphAtomicTest, AcceptedHostFailureDestroysTheWaitLane) {
  Graph graph = CreateGraph();
  hrx_atomic_operation_t wait = MakeWait();
  const hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &wait,
      .operation_count = 1,
  };
  hrx_graph_node_t wait_node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      graph.get(), nullptr, 0, &attrs, &wait_node)));
  const hrx_graph_host_call_node_attrs_t host_call = {
      .fn =
          [](void*) {
            return hrx_make_status(HRX_STATUS_ABORTED, "host callback failed");
          },
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_host_call_node(
      graph.get(), &wait_node, 1, &host_call, nullptr)));
  GraphExec executable = Instantiate(graph.get());
  ASSERT_TRUE(executable);

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_exec_launch(executable.get(), stream_.get())));
  hrx_stream_lane_t* lane = ActiveLane(stream_.get());
  ASSERT_NE(lane, nullptr);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        hrx_status_to_iree(hrx_stream_synchronize(
                            stream_.get(), HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(ActiveLane(stream_.get()), nullptr);
  EXPECT_EQ(lane->queue, nullptr);
  EXPECT_EQ(lane->state, HRX_STREAM_LANE_STATE_EMPTY);
}

void GraphAtomicTest::CheckTerminalGraph(bool reject_host_call) {
  stream_ptr producer;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_create(primary_, 0, producer.for_output())));
  Graph graph = CreateGraph();
  hrx_atomic_operation_t wait = MakeWait();
  ++wait.params.wait.value;
  const hrx_graph_atomic_batch_node_attrs_t attrs = {
      .operations = &wait,
      .operation_count = 1,
  };
  hrx_graph_node_t wait_node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_atomic_batch_node(
      graph.get(), nullptr, 0, &attrs, &wait_node)));
  std::atomic<bool> host_called{false};
  const hrx_graph_host_call_node_attrs_t host_call = {
      .fn =
          [](void* data) {
            static_cast<std::atomic<bool>*>(data)->store(true);
            return hrx_ok_status();
          },
      .user_data = &host_called,
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_host_call_node(
      graph.get(), &wait_node, 1, &host_call, nullptr)));
  GraphExec executable = Instantiate(graph.get());
  ASSERT_TRUE(executable);
  ASSERT_EQ(executable.get()->recording.blocks.semaphore_count, 1u);
  graph.reset();

  // Hold the preceding stream point and every graph block pending until the
  // launch has returned. Neither failure may poison the predecessor.
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_.get(), 1, &wait)));
  hrx_stream_lane_t* lane = hrx_stream_lane_lock_active(stream_.get());
  ASSERT_NE(lane, nullptr);
  RejectGraphQueue queue;
  queue.reject_host_call = reject_host_call;
  queue.Initialize(lane->queue);
  iree_hal_queue_t* previous_queue = lane->queue;
  lane->queue = &queue.base;
  iree_hal_queue_release(previous_queue);
  hrx_stream_lane_unlock(lane);

  const uint64_t previous_timepoint = stream_.get()->timepoint;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        hrx_status_to_iree(hrx_graph_exec_launch(
                            executable.get(), stream_.get())));
  EXPECT_EQ(queue.flush_count, 1u);
  EXPECT_EQ(stream_.get()->timepoint,
            previous_timepoint + (reject_host_call ? 0 : 1));
  EXPECT_EQ(executable.get()->launch_generation, 1u);
  IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                        hrx_status_to_iree(hrx_graph_exec_launch(
                            executable.get(), producer.get())));
  bool complete = false;
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_ABORTED,
      hrx_status_to_iree(hrx_stream_query(stream_.get(), &complete)));
  uint64_t value = 0;
  IREE_EXPECT_OK(hrx_status_to_iree(
      hrx_semaphore_query(stream_.get()->semaphore, &value)));
  EXPECT_LT(value, previous_timepoint);
  iree_hal_semaphore_t* prefix =
      executable.get()->recording.blocks.semaphores[0];
  iree_hal_semaphore_retain(prefix);
  IREE_EXPECT_OK(iree_hal_semaphore_query(prefix, &value));
  EXPECT_EQ(value, 0u);
  EXPECT_FALSE(host_called.load());
  if (!reject_host_call) {
    EXPECT_EQ(ActiveLane(stream_.get()), lane);
    // The accepted final signal covers the graph even without the recording.
    executable.reset();
  }

  hrx_atomic_operation_t store = MakeStore(initial_values_[0] + 1);
  IREE_EXPECT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(producer.get(), 1, &store)));
  target_.reset();
  stream_.reset();
  // Only a rejected final signal leaves work for the executable to drain.
  executable.reset();
  IREE_EXPECT_OK(iree_hal_semaphore_query(prefix, &value));
  EXPECT_EQ(value, 1u);
  iree_hal_semaphore_release(prefix);
  EXPECT_EQ(host_called.load(), !reject_host_call);
  EXPECT_EQ(queue.target, nullptr);
  EXPECT_EQ(lane->queue, nullptr);
  EXPECT_EQ(lane->state, HRX_STREAM_LANE_STATE_EMPTY);
  EXPECT_EQ(lane->family->standby, nullptr);
}

TEST_F(GraphAtomicTest, PublicationFailureMakesAcceptedWaitGraphTerminal) {
  CheckTerminalGraph(/*reject_host_call=*/false);
}

TEST_F(GraphAtomicTest, RejectedSuffixPreservesPendingPredecessorAndPrefix) {
  CheckTerminalGraph(/*reject_host_call=*/true);
}

}  // namespace
