// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <atomic>
#include <memory>
#include <semaphore>
#include <thread>
#include <vector>

#include "executable.h"
#include "hrx_internal.h"
#include "hrx_runtime_cxx.h"
#include "iree/hal/driver/task/executable/executable.h"
#include "iree/hal/driver/task/executable/library/abi.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "stream_lane.h"

namespace {

// Pauses a real allocator dependency without putting a hook in the executor.
struct AllocationGate {
  // Notifies the test that replacement preparation has reached allocation.
  std::binary_semaphore entered{0};
  // Releases that allocation after an old-recording launch has completed.
  std::binary_semaphore resume{0};
};

// Controls only this thread's allocations through the runtime host allocator.
// Task workers and concurrent launches continue using the underlying allocator.
class AllocationScope {
 public:
  explicit AllocationScope(size_t fail_index = SIZE_MAX,
                           AllocationGate* gate = nullptr)
      : fail_index_(fail_index), gate_(gate) {
    current_ = this;
  }
  ~AllocationScope() { current_ = nullptr; }
  AllocationScope(const AllocationScope&) = delete;
  AllocationScope& operator=(const AllocationScope&) = delete;

  static hrx_host_allocator_t HostAllocator() {
    const iree_allocator_t allocator = {nullptr, Control};
    hrx_host_allocator_t result;
    memcpy(&result, &allocator, sizeof(result));
    return result;
  }

 private:
  static iree_status_t Control(void*, iree_allocator_command_t command,
                               const void* parameters, void** pointer) {
    if (current_ && command != IREE_ALLOCATOR_COMMAND_FREE) {
      const size_t index = current_->allocation_count_++;
      if (index == 0 && current_->gate_) {
        current_->gate_->entered.release();
        current_->gate_->resume.acquire();
      }
      if (index == current_->fail_index_) {
        return iree_status_from_code(IREE_STATUS_RESOURCE_EXHAUSTED);
      }
    }
    const auto system = iree_allocator_system();
    return system.ctl(system.self, command, parameters, pointer);
  }

  // Active test scope on this thread; null for ordinary runtime allocations.
  static thread_local AllocationScope* current_;
  // Allocation ordinal within this scope.
  size_t allocation_count_ = 0;
  // Ordinal to reject, or SIZE_MAX to keep normal behavior.
  size_t fail_index_;
  // Borrowed gate for the first allocation, or null for no pause.
  AllocationGate* gate_;
};
thread_local AllocationScope* AllocationScope::current_ = nullptr;

using Graph =
    hrx::runtime::hrx_ptr<hrx_graph_t, hrx_graph_retain, hrx_graph_release>;
using Semaphore = hrx::runtime::hrx_ptr<hrx_semaphore_t, hrx_semaphore_retain,
                                        hrx_semaphore_release>;

class GraphExecSemaphoreTest : public ::testing::Test {
 protected:
  // Owns the task device and its runtime through fixture cleanup.
  hrx_device_group_t group_ = nullptr;

  void SetUp() override {
    hrx_runtime_t runtime = nullptr;
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_runtime_create(
        nullptr, AllocationScope::HostAllocator(), &runtime)));
    const hrx_device_create_params_t params = {.uri = "task://"};
    hrx_status_t status = hrx_device_group_create(runtime, 1, &params, &group_);
    hrx_runtime_release(runtime);
    IREE_ASSERT_OK(hrx_status_to_iree(status));
    device_ = hrx_device_group_get_device(group_, 0);
  }

  void TearDown() override {
    hrx_device_group_release(group_);
    group_ = nullptr;
  }

  hrx_device_t device_ = nullptr;
};

// Instantiation creates the semaphores that join consecutive partitions and
// hands ownership of them to the executable resource set. Destroying the
// executable must therefore drop every reference it took on them. Multiple
// host partitions exercise the recording resource set independently of command
// buffer resource retention.
TEST_F(GraphExecSemaphoreTest,
       InstantiationLeavesSemaphoresOwnedOnlyByExecutable) {
  hrx_graph_t graph = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_create(device_, 0, &graph)));

  // Host calls are not recordable so each one forms its own partition; a chain
  // of three yields two internal semaphores.
  const hrx_graph_host_call_node_attrs_t attrs = {
      .fn = [](void* user_data) -> hrx_status_t { return hrx_ok_status(); },
      .user_data = nullptr,
  };
  hrx_graph_node_t previous_node = nullptr;
  for (int i = 0; i < 3; ++i) {
    hrx_graph_node_t node = nullptr;
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_host_call_node(
        graph, previous_node ? &previous_node : nullptr, previous_node ? 1 : 0,
        &attrs, &node)));
    previous_node = node;
  }

  hrx_graph_exec_t exec = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_instantiate(
      graph, hrx_device_get_queue(device_, 0, 0), 0, &exec)));
  ASSERT_EQ(exec->recording.blocks.semaphore_count, 2u);

  // Take an independent reference on each semaphore so the reference counts
  // stay observable once the executable is gone.
  std::vector<iree_hal_semaphore_t*> semaphores;
  for (uint32_t i = 0; i < exec->recording.blocks.semaphore_count; ++i) {
    ASSERT_NE(exec->recording.blocks.semaphores[i], nullptr);
    iree_hal_semaphore_retain(exec->recording.blocks.semaphores[i]);
    semaphores.push_back(exec->recording.blocks.semaphores[i]);
  }

  hrx_graph_exec_release(exec);
  hrx_graph_release(graph);

  for (iree_hal_semaphore_t* semaphore : semaphores) {
    // Every HAL object begins with an iree_hal_resource_t, which is what makes
    // its reference count reachable from an opaque handle.
    EXPECT_EQ(
        iree_atomic_ref_count_load(
            &reinterpret_cast<iree_hal_resource_t*>(semaphore)->ref_count),
        1);
    iree_hal_semaphore_release(semaphore);
  }
}

TEST_F(GraphExecSemaphoreTest, UnrepresentableDependenciesLeaveGraphUnchanged) {
  Graph graph;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_graph_create(device_, 0, graph.for_output())));
  hrx_graph_node_t dependency = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_empty_node(graph, nullptr, 0, &dependency)));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                        hrx_status_to_iree(hrx_graph_add_empty_node(
                            graph, &dependency, SIZE_MAX, nullptr)));
  size_t count = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_size(graph, &count)));
  EXPECT_EQ(count, 1u);
}

// A normal task executable may receive pointers in its constant bytes without
// changing to a custom argument ABI or declaring any buffer bindings.
struct KernelArguments {
  // Fixture-owned result storage, valid until stream completion.
  uint32_t* result;
  // Value the dispatch writes to |result|.
  uint32_t value;
  // Optional earlier producer read by this dispatch.
  const uint32_t* input = nullptr;
};

static int WriteResult(
    const iree_hal_executable_environment_v0_t* environment,
    const iree_hal_executable_dispatch_state_v0_t* dispatch_state,
    const iree_hal_executable_workgroup_state_v0_t* workgroup_state) {
  KernelArguments arguments;
  memcpy(&arguments, dispatch_state->constants.data, sizeof(arguments));
  *arguments.result =
      (arguments.input ? *arguments.input : 0) + arguments.value;
  return 0;
}

struct TestTaskExecutable {
  // Ordinary Task executable consumed by the real command buffer.
  iree_hal_task_executable_t base = {};
  // Observes destruction even when no HRX template or executable remains.
  std::atomic<bool> destroyed{false};
  // Optional fixture callback exercising resource-release reentrancy.
  void (*on_destroy)(void*) = nullptr;
  // Borrowed state passed to |on_destroy|.
  void* destroy_data = nullptr;
};

// Observes a direct dispatch while forwarding it to a real exact queue. The
// wrapper copies immutable queue properties and retains their backing storage
// through |target|.
struct ObservedDispatchQueue {
  // Releases the initialized native wrapper and its retained target.
  ~ObservedDispatchQueue() {
    if (target) {
      iree_hal_queue_release(&base);
    }
  }

  // Native queue identity supplied to the HRX alternate-queue boundary.
  iree_hal_queue_t base;
  // Retained exact queue receiving accepted dispatches.
  iree_hal_queue_t* target = nullptr;
  // Number of direct dispatches observed by the wrapper.
  size_t dispatch_count = 0;
  // Whether the observed dispatch carried canonical stream visibility.
  bool saw_stream_boundaries = false;
  // Whether the last observed dispatch had no barrier wrapper.
  bool dispatch_barriers_null = false;
  // Record counts and first flags at the last observed dispatch's boundaries.
  size_t dispatch_before_count = 0;
  size_t dispatch_after_count = 0;
  uint64_t dispatch_before_flags = 0;
  // Number of transfer transactions observed by the wrapper.
  size_t transfer_count = 0;
  // Operation count of the last observed transfer transaction.
  size_t transfer_operation_count = 0;
  // Whether the last observed transfer had no barrier wrapper.
  bool transfer_barriers_null = false;

  static ObservedDispatchQueue* Cast(iree_hal_queue_t* queue) {
    return reinterpret_cast<ObservedDispatchQueue*>(queue);
  }

  static void Destroy(iree_hal_queue_t* queue) {
    ObservedDispatchQueue* self = Cast(queue);
    iree_hal_queue_release(self->target);
    self->target = nullptr;
  }

  static iree_status_t Dispatch(
      iree_hal_queue_t* queue, const iree_hal_semaphore_list_t wait_semaphores,
      const iree_hal_semaphore_list_t signal_semaphores,
      iree_hal_executable_t* executable,
      iree_hal_executable_function_t function,
      const iree_hal_dispatch_config_t config, iree_const_byte_span_t constants,
      const iree_hal_buffer_ref_list_t bindings,
      const iree_hal_queue_barriers_t* barriers,
      iree_hal_dispatch_flags_t flags) {
    ObservedDispatchQueue* self = Cast(queue);
    ++self->dispatch_count;
    self->saw_stream_boundaries =
        barriers && barriers->before && barriers->before->count == 1 &&
        iree_all_bits_set(barriers->before->values[0].flags,
                          IREE_HAL_BARRIER_FLAG_ACQUIRE_SYSTEM_SCOPE) &&
        barriers->after && barriers->after->count == 1 &&
        iree_all_bits_set(barriers->after->values[0].flags,
                          IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE);
    self->dispatch_barriers_null = barriers == nullptr;
    self->dispatch_before_count =
        barriers && barriers->before ? barriers->before->count : 0;
    self->dispatch_after_count =
        barriers && barriers->after ? barriers->after->count : 0;
    self->dispatch_before_flags =
        self->dispatch_before_count ? barriers->before->values[0].flags : 0;
    return iree_hal_queue_dispatch(
        self->target, wait_semaphores, signal_semaphores, executable, function,
        config, constants, bindings, barriers, flags);
  }

  static iree_status_t Transfer(
      iree_hal_queue_t* queue, const iree_hal_semaphore_list_t wait_semaphores,
      const iree_hal_semaphore_list_t signal_semaphores,
      iree_host_size_t operation_count,
      const iree_hal_transfer_operation_t* operations,
      const iree_hal_queue_barriers_t* barriers) {
    ObservedDispatchQueue* self = Cast(queue);
    ++self->transfer_count;
    self->transfer_operation_count = operation_count;
    self->transfer_barriers_null = barriers == nullptr;
    return iree_hal_queue_transfer(self->target, wait_semaphores,
                                   signal_semaphores, operation_count,
                                   operations, barriers);
  }

  static iree_status_t Flush(iree_hal_queue_t* queue) {
    return iree_hal_queue_flush(Cast(queue)->target);
  }

  void Initialize(iree_hal_queue_t* exact_queue, bool change_priority = false) {
    static const iree_hal_queue_vtable_t vtable = {
        .destroy = Destroy,
        .dispatch = Dispatch,
        .flush = Flush,
        .transfer = Transfer,
    };
    target = exact_queue;
    iree_hal_queue_retain(target);
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    params.priority = iree_hal_queue_priority(target);
    if (change_priority) {
      params.priority = params.priority == 0 ? 1 : 0;
    }
    params.placement = iree_hal_queue_placement(target);
    params.features = iree_hal_queue_features(target);
    params.execution_resources = iree_hal_queue_execution_resources(target);
    iree_hal_queue_initialize(iree_hal_queue_family(target), &params, &vtable,
                              &base);
  }
};

static hrx_stream_lane_t* ActiveLane(hrx_stream_t stream) {
  return reinterpret_cast<hrx_stream_lane_t*>(
      iree_atomic_load(&stream->lane, iree_memory_order_acquire));
}

class GraphKernelTest : public GraphExecSemaphoreTest,
                        public ::testing::WithParamInterface<uint32_t> {
 protected:
  void SetUp() override {
    GraphExecSemaphoreTest::SetUp();
    ASSERT_FALSE(HasFatalFailure());
    const auto queue = hrx_device_get_queue(device_, 0, 0);
    static const iree_hal_task_executable_vtable_t vtable = {
        .base = {
            .destroy =
                [](iree_hal_executable_t* executable) {
                  iree_hal_task_executable_deinitialize(
                      iree_hal_task_executable_cast(executable));
                  auto* resource =
                      reinterpret_cast<TestTaskExecutable*>(executable);
                  resource->destroyed.store(true);
                  if (resource->on_destroy) {
                    resource->on_destroy(resource->destroy_data);
                  }
                },
            .function_count = [](iree_hal_executable_t*) -> iree_host_size_t {
              return 1;
            },
            .function_info =
                [](iree_hal_executable_t*,
                   iree_hal_executable_function_t function,
                   iree_hal_executable_function_info_t* out_info) {
                  if (!iree_hal_executable_function_is_index_in_range(function,
                                                                      1)) {
                    return iree_make_status(IREE_STATUS_OUT_OF_RANGE);
                  }
                  *out_info = {
                      .name = IREE_SV("test_kernel"),
                      .constant_byte_length = sizeof(KernelArguments),
                      .workgroup_size = {1, 1, 1},
                  };
                  return iree_ok_status();
                },
        },
        .issue_call =
            [](iree_hal_task_executable_t* executable, iree_host_size_t ordinal,
               const iree_hal_executable_dispatch_state_v0_t* state,
               const iree_hal_executable_workgroup_state_v0_t* group,
               uint32_t worker_id) {
              WriteResult(&executable->environment, state, group);
              return iree_ok_status();
            },
    };
    iree_hal_task_executable_initialize(iree_hal_queue_family(queue->hal_queue),
                                        &vtable, iree_allocator_system(),
                                        &task_executable_.base);
    task_executable_.base.dispatch_attrs = &dispatch_attrs_;
    task_executable_.base.dispatch_ptrs = &dispatch_;
    task_executable_.base.export_count = 1;
    IREE_ASSERT_OK(hrx_executable_create_from_hal(
        device_, &task_executable_.base.base, &executable_));
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_create(queue, 0, &stream_)));
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_create(device_, 0, &graph_)));
  }

  void TearDown() override {
    if (stream_) {
      IREE_EXPECT_OK(hrx_status_to_iree(
          hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
    }
    hrx_graph_exec_release(exec_);
    hrx_graph_release(graph_);
    hrx_stream_release(stream_);
    hrx_executable_release(executable_);
    GraphExecSemaphoreTest::TearDown();
  }

  hrx_graph_kernel_node_attrs_t KernelAttrs(uint32_t flags) {
    return {
        .executable = executable_,
        .config = {.workgroup_count = {1, 1, 1}, .workgroup_size = {1, 1, 1}},
        .constants = &arguments_,
        .constants_size = sizeof(arguments_),
        .flags = flags,
    };
  }

  Graph MakeKernelGraph(uint32_t* result, uint32_t value) {
    Graph graph;
    IREE_EXPECT_OK(
        hrx_status_to_iree(hrx_graph_create(device_, 0, graph.for_output())));
    KernelArguments arguments = {result, value};
    auto attrs = KernelAttrs(GetParam());
    attrs.constants = &arguments;
    IREE_EXPECT_OK(hrx_status_to_iree(
        hrx_graph_add_kernel_node(graph, nullptr, 0, &attrs, nullptr)));
    return graph;
  }

  void InstantiateOriginal() {
    auto attrs = KernelAttrs(GetParam());
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, nullptr)));
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_instantiate(
        graph_, hrx_stream_get_queue(stream_), 0, &exec_)));
  }

  // Fixture-owned native executable loaded into the HRX owner below.
  TestTaskExecutable task_executable_;
  // HRX executable retained directly by captured native graph nodes.
  hrx_executable_t executable_ = nullptr;
  // Normal task ABI: constants only, with no buffer bindings.
  const iree_hal_executable_dispatch_attrs_v0_t dispatch_attrs_ = {
      .constant_byte_length = sizeof(KernelArguments),
  };
  // Entry point baked into the task command buffer at recording time.
  const iree_hal_executable_dispatch_v0_t dispatch_ = WriteResult;
  // Host result observed only after the stream completes.
  uint32_t result_ = 0;
  // Results carried through a device fork/join, host call, and device consumer.
  std::array<uint32_t, 5> pipeline_results_ = {};
  // Arguments copied by graph insertion; their pointee remains fixture-owned.
  KernelArguments arguments_ = {&result_, 0x12345678u};
  // Owned stream used for both immediate work and graph replay.
  hrx_stream_t stream_ = nullptr;
  // Owned graph template.
  hrx_graph_t graph_ = nullptr;
  // Owned instantiated graph, released after stream completion.
  hrx_graph_exec_t exec_ = nullptr;
};

TEST_P(GraphKernelTest, ConstantsWithoutBindingsUseNormalArguments) {
  auto attrs = KernelAttrs(GetParam());
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_dispatch(
      stream_, attrs.executable, attrs.export_ordinal, &attrs.config,
      attrs.constants, attrs.constants_size, nullptr, 0, attrs.flags)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);

  result_ = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, nullptr)));
  // The graph retains the HRX owner itself, not only its native executable.
  // Drop the application reference before compilation exercises the payload.
  hrx_executable_release(executable_);
  executable_ = nullptr;
  EXPECT_FALSE(task_executable_.destroyed.load());
  // The graph snapshots constants, just as immediate recording does.
  const uint32_t expected = arguments_.value;
  arguments_.value = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_instantiate(graph_, hrx_stream_get_queue(stream_), 0, &exec_)));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, expected);
}

TEST_P(GraphKernelTest, AlternateQueueDispatchPreservesCanonicalOrder) {
  hrx::runtime::queue_ptr exact_queue;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_queue_acquire(device_, 0, nullptr, exact_queue.for_output())));
  ObservedDispatchQueue observed_queue;
  observed_queue.Initialize(exact_queue.get()->hal_queue);
  hrx_queue_s alternate = {
      .device = device_,
      .hal_queue = &observed_queue.base,
  };

  pipeline_results_[0] = 0;
  KernelArguments first_arguments = {&pipeline_results_[0], 5};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &first_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));

  pipeline_results_[1] = 0;
  KernelArguments second_arguments = {&pipeline_results_[1], 7,
                                      &pipeline_results_[0]};
  attrs.constants = &second_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_dispatch_on_queue(
      stream_, &alternate, attrs.executable, attrs.export_ordinal,
      &attrs.config, attrs.constants, attrs.constants_size, attrs.bindings,
      attrs.binding_count, attrs.flags)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));

  EXPECT_EQ(observed_queue.dispatch_count, 1u);
  EXPECT_TRUE(observed_queue.saw_stream_boundaries);
  EXPECT_EQ(pipeline_results_[0], 5u);
  EXPECT_EQ(pipeline_results_[1], 12u);
}

TEST_P(GraphKernelTest, AlternateQueueDispatchPreservesAttachedLaneOrder) {
  hrx::runtime::buffer_ptr wait_target;
  const uint32_t ready = 1;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_buffer_allocate(stream_, sizeof(ready), HRX_MEMORY_TYPE_DEVICE_LOCAL,
                          HRX_BUFFER_USAGE_DEFAULT, wait_target.for_output())));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_h2d_linear(
      stream_, &ready, wait_target.get(), 0, sizeof(ready))));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));

  hrx::runtime::queue_ptr exact_queue;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_queue_acquire(device_, 0, nullptr, exact_queue.for_output())));
  ObservedDispatchQueue observed_queue;
  observed_queue.Initialize(exact_queue.get()->hal_queue);
  hrx_queue_s alternate = {
      .device = device_,
      .hal_queue = &observed_queue.base,
  };

  const hrx_atomic_operation_t wait = {
      .kind = HRX_ATOMIC_OPERATION_WAIT,
      .width = HRX_ATOMIC_WIDTH_32,
      .target = wait_target.get(),
      .params =
          {
              .wait =
                  {
                      .value = ready,
                      .mask = UINT32_MAX,
                      .condition = HRX_ATOMIC_WAIT_CONDITION_EQUAL,
                  },
          },
  };
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_atomic_batch(stream_, 1, &wait)));
  hrx_stream_lane_t* lane = ActiveLane(stream_);
  ASSERT_NE(lane, nullptr);
  ASSERT_NE(lane->queue, nullptr);
  EXPECT_NE(lane->queue, observed_queue.target);
  EXPECT_EQ(lane->tail, stream_->timepoint);

  pipeline_results_[0] = 0;
  KernelArguments alternate_arguments = {&pipeline_results_[0], 5};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &alternate_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_dispatch_on_queue(
      stream_, &alternate, attrs.executable, attrs.export_ordinal,
      &attrs.config, attrs.constants, attrs.constants_size, attrs.bindings,
      attrs.binding_count, attrs.flags)));
  EXPECT_EQ(ActiveLane(stream_), lane);
  EXPECT_EQ(lane->tail, stream_->timepoint);

  pipeline_results_[1] = 0;
  KernelArguments lane_arguments = {&pipeline_results_[1], 7,
                                    &pipeline_results_[0]};
  attrs.constants = &lane_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));
  EXPECT_EQ(ActiveLane(stream_), lane);
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));

  EXPECT_EQ(ActiveLane(stream_), nullptr);
  EXPECT_EQ(observed_queue.dispatch_count, 1u);
  EXPECT_TRUE(observed_queue.saw_stream_boundaries);
  EXPECT_EQ(pipeline_results_[0], 5u);
  EXPECT_EQ(pipeline_results_[1], 12u);
}

TEST_P(GraphKernelTest, RejectedAlternateDispatchPreservesPendingBatch) {
  hrx::runtime::queue_ptr exact_queue;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_queue_acquire(device_, 0, nullptr, exact_queue.for_output())));
  ObservedDispatchQueue observed_queue;
  observed_queue.Initialize(exact_queue.get()->hal_queue);
  hrx_queue_s alternate = {
      .device = device_,
      .hal_queue = &observed_queue.base,
  };

  pipeline_results_[0] = 0;
  KernelArguments pending_arguments = {&pipeline_results_[0], 19};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &pending_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));
  iree_hal_command_buffer_t* pending_command_buffer = stream_->pending_cb;
  ASSERT_NE(pending_command_buffer, nullptr);
  const uint64_t pending_timepoint = stream_->timepoint;
  const auto expect_pending_unchanged = [&] {
    EXPECT_EQ(stream_->pending_cb, pending_command_buffer);
    EXPECT_EQ(stream_->timepoint, pending_timepoint);
  };

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      hrx_status_to_iree(hrx_stream_dispatch_on_queue(
          stream_, &alternate, attrs.executable, UINT32_MAX, &attrs.config,
          attrs.constants, attrs.constants_size, attrs.bindings,
          attrs.binding_count, attrs.flags)));
  expect_pending_unchanged();

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_dispatch_on_queue(
          stream_, &alternate, attrs.executable, attrs.export_ordinal,
          &attrs.config, attrs.constants, attrs.constants_size - 1,
          attrs.bindings, attrs.binding_count, attrs.flags)));
  expect_pending_unchanged();

  const hrx_buffer_ref_t invalid_binding = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_dispatch_on_queue(
          stream_, &alternate, attrs.executable, attrs.export_ordinal,
          &attrs.config, attrs.constants, attrs.constants_size,
          &invalid_binding, 1, attrs.flags)));
  expect_pending_unchanged();
  EXPECT_EQ(observed_queue.dispatch_count, 0u);

  ObservedDispatchQueue incompatible_queue;
  incompatible_queue.Initialize(exact_queue.get()->hal_queue,
                                /*change_priority=*/true);
  hrx_queue_s incompatible = {
      .device = device_,
      .hal_queue = &incompatible_queue.base,
  };
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_dispatch_on_queue(
          stream_, &incompatible, attrs.executable, attrs.export_ordinal,
          &attrs.config, attrs.constants, attrs.constants_size, attrs.bindings,
          attrs.binding_count, attrs.flags)));
  expect_pending_unchanged();
  EXPECT_EQ(incompatible_queue.dispatch_count, 0u);

  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(pipeline_results_[0], 19u);
}

TEST_P(GraphKernelTest, AlternateQueueDispatchTakesCallerBarriers) {
  hrx::runtime::queue_ptr exact_queue;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_queue_acquire(device_, 0, nullptr, exact_queue.for_output())));
  ObservedDispatchQueue observed_queue;
  observed_queue.Initialize(exact_queue.get()->hal_queue);
  hrx_queue_s alternate = {
      .device = device_,
      .hal_queue = &observed_queue.base,
  };

  pipeline_results_[0] = 0;
  KernelArguments first_arguments = {&pipeline_results_[0], 5};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &first_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));

  // NULL keeps the queue's conservative defaults rather than the stream pair.
  pipeline_results_[1] = 0;
  KernelArguments second_arguments = {&pipeline_results_[1], 7,
                                      &pipeline_results_[0]};
  attrs.constants = &second_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_dispatch_on_queue_with_barriers(
      stream_, &alternate, attrs.executable, attrs.export_ordinal,
      &attrs.config, attrs.constants, attrs.constants_size, attrs.bindings,
      attrs.binding_count, /*barriers=*/nullptr, attrs.flags)));
  EXPECT_EQ(observed_queue.dispatch_count, 1u);
  EXPECT_TRUE(observed_queue.dispatch_barriers_null);
  EXPECT_FALSE(observed_queue.saw_stream_boundaries);

  // A caller list replaces the before boundary; an empty after list requests
  // no extra payload barriers.
  const hrx_memory_barrier_t memory = {
      .source_scope = HRX_ACCESS_SCOPE_DISPATCH_WRITE,
      .target_scope = HRX_ACCESS_SCOPE_DISPATCH_WRITE,
  };
  const hrx_barrier_t release = {
      .source_stage_mask = HRX_EXECUTION_STAGE_DISPATCH,
      .target_stage_mask = HRX_EXECUTION_STAGE_DISPATCH,
      .flags = HRX_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE,
      .memory_barrier_count = 1,
      .memory_barriers = &memory,
  };
  const hrx_barrier_list_t before = {.count = 1, .values = &release};
  const hrx_barrier_list_t after = {.count = 0, .values = nullptr};
  const hrx_queue_barriers_t barriers = {.before = &before, .after = &after};
  pipeline_results_[2] = 0;
  KernelArguments third_arguments = {&pipeline_results_[2], 11,
                                     &pipeline_results_[1]};
  attrs.constants = &third_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_dispatch_on_queue_with_barriers(
      stream_, &alternate, attrs.executable, attrs.export_ordinal,
      &attrs.config, attrs.constants, attrs.constants_size, attrs.bindings,
      attrs.binding_count, &barriers, attrs.flags)));
  EXPECT_EQ(observed_queue.dispatch_count, 2u);
  EXPECT_FALSE(observed_queue.dispatch_barriers_null);
  EXPECT_EQ(observed_queue.dispatch_before_count, 1u);
  EXPECT_EQ(observed_queue.dispatch_after_count, 0u);
  EXPECT_TRUE(iree_all_bits_set(observed_queue.dispatch_before_flags,
                                IREE_HAL_BARRIER_FLAG_RELEASE_SYSTEM_SCOPE));

  // Both dispatches published the stream timeline: a later stream dispatch
  // observes their results.
  pipeline_results_[3] = 0;
  KernelArguments last_arguments = {&pipeline_results_[3], 13,
                                    &pipeline_results_[2]};
  attrs.constants = &last_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(pipeline_results_[0], 5u);
  EXPECT_EQ(pipeline_results_[1], 12u);
  EXPECT_EQ(pipeline_results_[2], 23u);
  EXPECT_EQ(pipeline_results_[3], 36u);
}

TEST_P(GraphKernelTest, AlternateQueueCopyPreservesCanonicalOrder) {
  hrx::runtime::queue_ptr exact_queue;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_queue_acquire(device_, 0, nullptr, exact_queue.for_output())));
  ObservedDispatchQueue observed_queue;
  observed_queue.Initialize(exact_queue.get()->hal_queue);
  hrx_queue_s alternate = {
      .device = device_,
      .hal_queue = &observed_queue.base,
  };

  const std::array<uint32_t, 4> source = {3, 5, 7, 11};
  const size_t bytes = sizeof(source);
  hrx::runtime::buffer_ptr src;
  hrx::runtime::buffer_ptr dst;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_buffer_allocate(stream_, bytes, HRX_MEMORY_TYPE_DEVICE_LOCAL,
                          HRX_BUFFER_USAGE_DEFAULT, src.for_output())));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_buffer_allocate(stream_, bytes, HRX_MEMORY_TYPE_DEVICE_LOCAL,
                          HRX_BUFFER_USAGE_DEFAULT, dst.for_output())));
  const std::array<uint32_t, 4> zeros = {};
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_copy_h2d_linear(stream_, zeros.data(), dst.get(), 0, bytes)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));

  // Pending stream work (the upload) precedes the copy, and the download
  // recorded after the copy observes it.
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_copy_h2d_linear(stream_, source.data(), src.get(), 0, bytes)));
  const uint64_t before_copy = stream_->timepoint;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_stream_copy_on_queue(
      stream_, &alternate, src.get(), 0, dst.get(), 0, bytes)));
  EXPECT_GT(stream_->timepoint, before_copy);
  std::array<uint32_t, 4> result = {};
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_copy_d2h_linear(stream_, dst.get(), 0, result.data(), bytes)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));

  EXPECT_EQ(observed_queue.transfer_count, 1u);
  EXPECT_EQ(observed_queue.transfer_operation_count, 1u);
  EXPECT_TRUE(observed_queue.transfer_barriers_null);
  EXPECT_EQ(result, source);
}

TEST_P(GraphKernelTest, RejectedAlternateCopyPreservesPendingBatch) {
  hrx::runtime::queue_ptr exact_queue;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_queue_acquire(device_, 0, nullptr, exact_queue.for_output())));
  ObservedDispatchQueue incompatible_queue;
  incompatible_queue.Initialize(exact_queue.get()->hal_queue,
                                /*change_priority=*/true);
  hrx_queue_s incompatible = {
      .device = device_,
      .hal_queue = &incompatible_queue.base,
  };
  ObservedDispatchQueue observed_queue;
  observed_queue.Initialize(exact_queue.get()->hal_queue);
  hrx_queue_s alternate = {
      .device = device_,
      .hal_queue = &observed_queue.base,
  };

  const size_t bytes = 16;
  hrx::runtime::buffer_ptr src;
  hrx::runtime::buffer_ptr dst;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_buffer_allocate(stream_, bytes, HRX_MEMORY_TYPE_DEVICE_LOCAL,
                          HRX_BUFFER_USAGE_DEFAULT, src.for_output())));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_buffer_allocate(stream_, bytes, HRX_MEMORY_TYPE_DEVICE_LOCAL,
                          HRX_BUFFER_USAGE_DEFAULT, dst.for_output())));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));

  pipeline_results_[0] = 0;
  KernelArguments pending_arguments = {&pipeline_results_[0], 29};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &pending_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));
  iree_hal_command_buffer_t* pending_command_buffer = stream_->pending_cb;
  ASSERT_NE(pending_command_buffer, nullptr);
  const uint64_t pending_timepoint = stream_->timepoint;
  const auto expect_pending_unchanged = [&] {
    EXPECT_EQ(stream_->pending_cb, pending_command_buffer);
    EXPECT_EQ(stream_->timepoint, pending_timepoint);
  };

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_OUT_OF_RANGE,
      hrx_status_to_iree(hrx_stream_copy_on_queue(
          stream_, &alternate, src.get(), 0, dst.get(), 1, bytes)));
  expect_pending_unchanged();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_copy_on_queue(stream_, &alternate, nullptr,
                                                  0, dst.get(), 0, bytes)));
  expect_pending_unchanged();
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_copy_on_queue(
          stream_, &incompatible, src.get(), 0, dst.get(), 0, bytes)));
  expect_pending_unchanged();
  EXPECT_EQ(observed_queue.transfer_count, 0u);
  EXPECT_EQ(incompatible_queue.transfer_count, 0u);

  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(pipeline_results_[0], 29u);
}

TEST_P(GraphKernelTest, RejectedPrimaryDispatchPreservesPendingBatch) {
  pipeline_results_[0] = 0;
  KernelArguments pending_arguments = {&pipeline_results_[0], 23};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &pending_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_stream_dispatch(stream_, attrs.executable, attrs.export_ordinal,
                          &attrs.config, attrs.constants, attrs.constants_size,
                          attrs.bindings, attrs.binding_count, attrs.flags)));
  iree_hal_command_buffer_t* pending_command_buffer = stream_->pending_cb;
  ASSERT_NE(pending_command_buffer, nullptr);
  const uint64_t pending_timepoint = stream_->timepoint;

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_dispatch(
          stream_, attrs.executable, attrs.export_ordinal, &attrs.config,
          attrs.constants, attrs.constants_size - 1, attrs.bindings,
          attrs.binding_count, attrs.flags)));
  EXPECT_EQ(stream_->pending_cb, pending_command_buffer);
  EXPECT_EQ(stream_->timepoint, pending_timepoint);

  const hrx_buffer_ref_t invalid_binding = {};
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_stream_dispatch(
          stream_, attrs.executable, attrs.export_ordinal, &attrs.config,
          attrs.constants, attrs.constants_size, &invalid_binding, 1,
          attrs.flags)));
  EXPECT_EQ(stream_->pending_cb, pending_command_buffer);
  EXPECT_EQ(stream_->timepoint, pending_timepoint);

  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(pipeline_results_[0], 23u);
}

TEST_P(GraphKernelTest, ExtendedGeometryDoesNotEnlargeOrdinaryNodes) {
  auto ordinary_attrs = KernelAttrs(GetParam());
  hrx_graph_node_t ordinary_node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_kernel_node(
      graph_, nullptr, 0, &ordinary_attrs, &ordinary_node)));
  ASSERT_NE(ordinary_node, nullptr);
  EXPECT_EQ(ordinary_node->payload_size, sizeof(hrx_command_dispatch_t));
  const auto* ordinary_dispatch =
      reinterpret_cast<const hrx_command_dispatch_t*>(ordinary_node->payload);
  EXPECT_FALSE(ordinary_dispatch->extended_geometry);
  EXPECT_FALSE(iree_any_bit_set(ordinary_dispatch->flags,
                                IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT));

  auto dynamic_attrs = KernelAttrs(GetParam());
  dynamic_attrs.config.dynamic_workgroup_local_memory_bytes = 384;
  hrx_graph_node_t dynamic_node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_kernel_node(
      graph_, nullptr, 0, &dynamic_attrs, &dynamic_node)));
  ASSERT_NE(dynamic_node, nullptr);
  EXPECT_EQ(dynamic_node->payload_size,
            sizeof(hrx_command_dispatch_extended_t));
  const auto* dynamic_dispatch =
      reinterpret_cast<const hrx_command_dispatch_t*>(dynamic_node->payload);
  EXPECT_TRUE(dynamic_dispatch->extended_geometry);
  const iree_hal_dispatch_config_t dynamic_config =
      hrx_command_dispatch_config(dynamic_dispatch);
  EXPECT_EQ(dynamic_config.dynamic_workgroup_local_memory, 384u);
  EXPECT_EQ(dynamic_config.workitem_count[0], 0u);
  EXPECT_FALSE(iree_any_bit_set(dynamic_dispatch->flags,
                                IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT));

  auto exact_attrs = KernelAttrs(GetParam());
  exact_attrs.config.workitem_count[0] = 65;
  exact_attrs.config.workitem_count[1] = 1;
  exact_attrs.config.workitem_count[2] = 1;
  hrx_graph_node_t exact_node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_kernel_node(
      graph_, nullptr, 0, &exact_attrs, &exact_node)));
  ASSERT_NE(exact_node, nullptr);
  EXPECT_EQ(exact_node->payload_size, sizeof(hrx_command_dispatch_extended_t));
  const auto* exact_dispatch =
      reinterpret_cast<const hrx_command_dispatch_t*>(exact_node->payload);
  EXPECT_TRUE(exact_dispatch->extended_geometry);
  const iree_hal_dispatch_config_t exact_config =
      hrx_command_dispatch_config(exact_dispatch);
  EXPECT_EQ(exact_config.workitem_count[0], 65u);
  EXPECT_EQ(exact_config.workitem_count[1], 1u);
  EXPECT_EQ(exact_config.workitem_count[2], 1u);
  EXPECT_TRUE(iree_all_bits_set(exact_dispatch->flags,
                                IREE_HAL_DISPATCH_FLAG_EXACT_WORKITEM_COUNT));
}

TEST_P(GraphKernelTest, CooperativeDispatchRejectsUnsupportedQueue) {
  auto attrs = KernelAttrs(GetParam() | HRX_DISPATCH_FLAG_COOPERATIVE);
  hrx_queue_t queue = hrx_stream_get_queue(stream_);

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      hrx_status_to_iree(hrx_stream_dispatch(
          stream_, attrs.executable, attrs.export_ordinal, &attrs.config,
          attrs.constants, attrs.constants_size, attrs.bindings,
          attrs.binding_count, attrs.flags)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      hrx_status_to_iree(hrx_queue_dispatch(
          queue, nullptr, nullptr, attrs.executable, attrs.export_ordinal,
          &attrs.config, attrs.constants, attrs.constants_size, attrs.bindings,
          attrs.binding_count, nullptr, attrs.flags)));

  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, nullptr)));
  EXPECT_EQ(graph_->required_queue_features,
            IREE_HAL_QUEUE_FEATURE_FLAG_COOPERATIVE_DISPATCH);
  hrx_graph_exec_t rejected_exec = nullptr;
  IREE_EXPECT_STATUS_IS(IREE_STATUS_FAILED_PRECONDITION,
                        hrx_status_to_iree(hrx_graph_instantiate(
                            graph_, queue, 0, &rejected_exec)));
  EXPECT_EQ(rejected_exec, nullptr);
}

TEST_P(GraphKernelTest, GraphUpdateRejectsUnsupportedCooperativeRequirement) {
  InstantiateOriginal();
  Graph replacement;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_create(device_, 0, replacement.for_output())));
  auto attrs = KernelAttrs(GetParam() | HRX_DISPATCH_FLAG_COOPERATIVE);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(replacement, nullptr, 0, &attrs, nullptr)));

  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_FAILED_PRECONDITION,
      hrx_status_to_iree(hrx_graph_exec_update(exec_, replacement)));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
}

TEST_P(GraphKernelTest, ReorderedBranchesJoinAcrossHostAndDeviceOperations) {
  // Create consumers before their producers; all edges are attached afterward.
  hrx_graph_node_t tail = nullptr;
  KernelArguments tail_arguments = {&pipeline_results_[4], 1,
                                    &pipeline_results_[3]};
  auto attrs = KernelAttrs(GetParam());
  attrs.constants = &tail_arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, &tail)));
  const hrx_graph_host_call_node_attrs_t host_attrs = {
      .fn = [](void* user_data) -> hrx_status_t {
        auto* values = static_cast<uint32_t*>(user_data);
        values[3] = values[1] + values[2];
        return hrx_ok_status();
      },
      .user_data = pipeline_results_.data(),
  };
  hrx_graph_node_t host = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_host_call_node(graph_, nullptr, 0, &host_attrs, &host)));
  hrx_graph_node_t branches[2] = {};
  for (size_t i = 0; i < 2; ++i) {
    KernelArguments arguments = {&pipeline_results_[i + 1],
                                 static_cast<uint32_t>(17 + i * 12),
                                 &pipeline_results_[0]};
    attrs.constants = &arguments;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, &branches[i])));
  }
  KernelArguments root_arguments = {&pipeline_results_[0], 3};
  attrs.constants = &root_arguments;
  hrx_graph_node_t root = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, &root)));
  hrx_graph_node_t join = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_empty_node(
      graph_, branches, IREE_ARRAYSIZE(branches), &join)));
  const hrx_graph_node_t from[] = {root, root, join, host};
  const hrx_graph_node_t to[] = {branches[0], branches[1], host, tail};
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_dependencies(graph_, from, to, IREE_ARRAYSIZE(from))));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_instantiate(graph_, hrx_stream_get_queue(stream_), 0, &exec_)));
  for (int replay = 0; replay < 3; ++replay) {
    pipeline_results_.fill(0xDEADBEEFu);
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
    EXPECT_EQ(pipeline_results_, (std::array<uint32_t, 5>{3, 20, 32, 52, 53}));
  }
}

TEST_P(GraphKernelTest, ForeignDependencyRejectsReplacement) {
  InstantiateOriginal();
  Graph foreign;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_graph_create(device_, 0, foreign.for_output())));
  hrx_graph_node_t foreign_node = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_empty_node(foreign, nullptr, 0, &foreign_node)));
  for (bool additional : {false, true}) {
    Graph invalid;
    IREE_ASSERT_OK(
        hrx_status_to_iree(hrx_graph_create(device_, 0, invalid.for_output())));
    hrx_graph_node_t node = nullptr;
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_graph_add_empty_node(invalid, additional ? nullptr : &foreign_node,
                                 additional ? 0 : 1, &node)));
    if (additional) {
      IREE_ASSERT_OK(hrx_status_to_iree(
          hrx_graph_add_dependencies(invalid, &foreign_node, &node, 1)));
    }
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_INVALID_ARGUMENT,
        hrx_status_to_iree(hrx_graph_exec_update(exec_, invalid)));
    result_ = 0;
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
    EXPECT_EQ(result_, arguments_.value);
  }
}

TEST_P(GraphKernelTest, CustomArgumentsRemainAnExplicitBackendRequirement) {
  auto attrs =
      KernelAttrs(GetParam() | HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(graph_, nullptr, 0, &attrs, nullptr)));
  // Task dispatch does not support custom arguments; preserve that contract
  // rather than silently treating custom argument bytes as task ABI constants.
  IREE_EXPECT_STATUS_IS(IREE_STATUS_UNIMPLEMENTED,
                        hrx_status_to_iree(hrx_graph_instantiate(
                            graph_, hrx_stream_get_queue(stream_), 0, &exec_)));
  EXPECT_EQ(exec_, nullptr);
}

TEST_P(GraphKernelTest, UnsupportedFlagsLeaveTheGraphUnchanged) {
  auto attrs = KernelAttrs(GetParam() | (1u << 31));
  IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                        hrx_status_to_iree(hrx_graph_add_kernel_node(
                            graph_, nullptr, 0, &attrs, nullptr)));
  size_t node_count = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_size(graph_, &node_count)));
  EXPECT_EQ(node_count, 0u);
}

TEST_P(GraphKernelTest, MissingArgumentStorageLeavesTheGraphUsable) {
  for (bool bindings : {false, true}) {
    auto attrs = KernelAttrs(GetParam());
    if (bindings) {
      attrs.binding_count = 1;
      attrs.bindings = nullptr;
    } else {
      attrs.constants = nullptr;
    }
    IREE_EXPECT_STATUS_IS(IREE_STATUS_INVALID_ARGUMENT,
                          hrx_status_to_iree(hrx_graph_add_kernel_node(
                              graph_, nullptr, 0, &attrs, nullptr)));
  }
  size_t node_count = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_size(graph_, &node_count)));
  EXPECT_EQ(node_count, 0u);
  InstantiateOriginal();
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
}

TEST_P(GraphKernelTest, UnrepresentableArgumentStorageLeavesTheGraphUsable) {
  const hrx_buffer_ref_t binding = {};
  for (int layout = 0; layout < 3; ++layout) {
    auto attrs = KernelAttrs(GetParam());
    attrs.bindings = &binding;
    if (layout == 0) {
      // Rounding the constant span to its required alignment overflows.
      attrs.constants_size = SIZE_MAX;
    } else if (layout == 1) {
      // The binding array's byte length cannot be represented.
      attrs.binding_count = SIZE_MAX / sizeof(iree_hal_buffer_ref_t) + 1;
    } else {
      // Both arrays fit independently, but their combined storage does not.
      attrs.constants_size = SIZE_MAX & ~(size_t)(iree_max_align_t - 1);
      attrs.binding_count = 1;
    }
    IREE_EXPECT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          hrx_status_to_iree(hrx_graph_add_kernel_node(
                              graph_, nullptr, 0, &attrs, nullptr)));
  }
  size_t node_count = 0;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_size(graph_, &node_count)));
  EXPECT_EQ(node_count, 0u);
  InstantiateOriginal();
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
}

TEST_P(GraphKernelTest, ReplacementPreservesPendingArgumentsAndResources) {
  InstantiateOriginal();
  Semaphore gate;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_semaphore_create(device_, 0, gate.for_output())));
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_stream_wait_on(stream_, {gate, 1})));
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));

  uint32_t replacement_result = 0;
  auto replacement = MakeKernelGraph(&replacement_result, 31);
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_update(exec_, replacement)));
  hrx_graph_release(graph_);
  graph_ = nullptr;
  replacement.reset();
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  hrx_graph_exec_release(exec_);
  exec_ = nullptr;
  hrx_executable_release(executable_);
  executable_ = nullptr;
  EXPECT_FALSE(task_executable_.destroyed.load());
  EXPECT_EQ(result_, 0u);
  EXPECT_EQ(replacement_result, 0u);

  IREE_ASSERT_OK(hrx_status_to_iree(hrx_semaphore_signal(gate, 1)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
  EXPECT_EQ(replacement_result, 31u);
}

TEST_P(GraphKernelTest,
       ReplacementCanChangeCommandClassesWhileLaunchIsPending) {
  hrx::runtime::buffer_ptr buffer;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_allocate(
      stream_, sizeof(uint32_t),
      HRX_MEMORY_TYPE_HOST_LOCAL | HRX_MEMORY_TYPE_HOST_COHERENT |
          HRX_MEMORY_TYPE_DEVICE_VISIBLE,
      HRX_BUFFER_USAGE_DEFAULT | HRX_BUFFER_USAGE_MAPPING_PERSISTENT,
      buffer.for_output())));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  void* mapping = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_map(
      buffer, HRX_MAP_READ | HRX_MAP_WRITE, 0, sizeof(uint32_t), &mapping)));
  *static_cast<uint32_t*>(mapping) = 0;
  InstantiateOriginal();
  Graph replacement;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_create(device_, 0, replacement.for_output())));
  const hrx_graph_fill_buffer_node_attrs_t fill = {
      .dst = {buffer, 0, sizeof(uint32_t)},
      .pattern = 41,
      .pattern_size = sizeof(uint32_t),
      .region =
          {
              .row_length = sizeof(uint32_t),
              .row_count = 1,
              .slice_count = 1,
          },
  };
  hrx_graph_node_t producer = nullptr;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_fill_buffer_node(
      replacement, nullptr, 0, &fill, &producer)));
  uint32_t replacement_result = 0;
  KernelArguments arguments = {&replacement_result, 1,
                               static_cast<const uint32_t*>(mapping)};
  auto dispatch = KernelAttrs(GetParam());
  dispatch.constants = &arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_kernel_node(
      replacement, &producer, 1, &dispatch, nullptr)));
  Semaphore gate;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_semaphore_create(device_, 0, gate.for_output())));
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_stream_wait_on(stream_, {gate, 1})));
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_update(exec_, replacement)));
  replacement.reset();
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  EXPECT_EQ(result_, 0u);
  EXPECT_EQ(replacement_result, 0u);
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_semaphore_signal(gate, 1)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
  EXPECT_EQ(replacement_result, 42u);
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_buffer_unmap(buffer)));
}

TEST_P(GraphKernelTest, LaunchCompletesWhileReplacementAllocationIsPaused) {
  InstantiateOriginal();
  auto replacement = MakeKernelGraph(&result_, 31);
  // Retire cached scratch so the candidate must call the actual allocator.
  iree_arena_block_pool_trim(&device_->block_pool);
  AllocationGate gate;
  hrx_status_t update_status = hrx_ok_status();
  std::thread editor([&] {
    AllocationScope scope(SIZE_MAX, &gate);
    update_status = hrx_graph_exec_update(exec_, replacement);
  });
  gate.entered.acquire();
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_EXPECT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
  gate.resume.release();
  editor.join();
  IREE_ASSERT_OK(hrx_status_to_iree(update_status));

  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, 31u);
}

TEST_P(GraphKernelTest, LaterEditCannotBeOverwrittenByPausedPreparation) {
  InstantiateOriginal();
  auto first = MakeKernelGraph(&result_, 31);
  auto second = MakeKernelGraph(&result_, 47);
  iree_arena_block_pool_trim(&device_->block_pool);
  AllocationGate gate;
  std::binary_semaphore second_entered{0};
  hrx_status_t first_status = hrx_ok_status();
  hrx_status_t second_status = hrx_ok_status();
  std::thread first_editor([&] {
    AllocationScope scope(SIZE_MAX, &gate);
    first_status = hrx_graph_exec_update(exec_, first);
  });
  gate.entered.acquire();
  std::thread second_editor([&] {
    second_entered.release();
    second_status = hrx_graph_exec_update(exec_, second);
  });
  second_entered.acquire();
  IREE_EXPECT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_EXPECT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
  gate.resume.release();
  first_editor.join();
  second_editor.join();
  IREE_EXPECT_OK(hrx_status_to_iree(first_status));
  IREE_ASSERT_OK(hrx_status_to_iree(second_status));

  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, 47u);
}

TEST_P(GraphKernelTest, AllocationFailureKeepsTheInstalledRecording) {
  InstantiateOriginal();
  auto replacement = MakeKernelGraph(&result_, 31);
  // Include queue operations and internal semaphores in partial construction.
  hrx_graph_node_t dependency = nullptr;
  const hrx_graph_host_call_node_attrs_t host = {
      .fn = [](void*) { return hrx_ok_status(); },
  };
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_add_host_call_node(
      replacement, nullptr, 0, &host, &dependency)));
  auto attrs = KernelAttrs(GetParam());
  KernelArguments arguments = {&result_, 31};
  attrs.constants = &arguments;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(replacement, &dependency, 1, &attrs, nullptr)));

  size_t failure_index = 0;
  for (;; ++failure_index) {
    SCOPED_TRACE(failure_index);
    iree_arena_block_pool_trim(&device_->block_pool);
    hrx_status_t status;
    {
      AllocationScope scope(failure_index);
      status = hrx_graph_exec_update(exec_, replacement);
    }
    if (hrx_status_is_ok(status)) {
      break;
    }
    IREE_ASSERT_STATUS_IS(IREE_STATUS_RESOURCE_EXHAUSTED,
                          hrx_status_to_iree(status));
    result_ = 0;
    IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
    IREE_ASSERT_OK(hrx_status_to_iree(
        hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
    EXPECT_EQ(result_, arguments_.value);
  }
  EXPECT_GT(failure_index, 0u);
  RecordProperty("rejected_allocation_count", static_cast<int>(failure_index));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, 31u);
}

TEST_P(GraphKernelTest, ResourceDestructionCanReenterLaunchAndUpdate) {
  InstantiateOriginal();
  Graph empty;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_graph_create(device_, 0, empty.for_output())));
  struct Reentry {
    // Executable under replacement, live through the callback.
    hrx_graph_exec_t executable;
    // Application-owned stream.
    hrx_stream_t stream;
    // Empty template kept live by the test.
    hrx_graph_t graph;
  } reentry = {exec_, stream_, empty};
  task_executable_.destroy_data = &reentry;
  task_executable_.on_destroy = [](void* data) {
    auto& reentry = *static_cast<Reentry*>(data);
    IREE_EXPECT_OK(hrx_status_to_iree(
        hrx_graph_exec_launch(reentry.executable, reentry.stream)));
    IREE_EXPECT_OK(hrx_status_to_iree(
        hrx_graph_exec_update(reentry.executable, reentry.graph)));
  };
  hrx_graph_release(graph_);
  graph_ = nullptr;
  hrx_executable_release(executable_);
  executable_ = nullptr;
  EXPECT_FALSE(task_executable_.destroyed.load());
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_update(exec_, empty)));
  EXPECT_TRUE(task_executable_.destroyed.load());
}

TEST_P(GraphKernelTest, InvalidTopologyKeepsTheInstalledRecording) {
  InstantiateOriginal();
  Graph cycle;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_graph_create(device_, 0, cycle.for_output())));
  hrx_graph_node_t first = nullptr;
  hrx_graph_node_t second = nullptr;
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_graph_add_empty_node(cycle, nullptr, 0, &first)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_graph_add_empty_node(cycle, &first, 1, &second)));
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_dependencies(cycle, &second, &first, 1)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_INVALID_ARGUMENT,
      hrx_status_to_iree(hrx_graph_exec_update(exec_, cycle)));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
}

TEST_P(GraphKernelTest, UnsupportedRecordingKeepsTheInstalledRecording) {
  InstantiateOriginal();
  Graph replacement;
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_create(device_, 0, replacement.for_output())));
  auto attrs =
      KernelAttrs(GetParam() | HRX_DISPATCH_FLAG_CUSTOM_DIRECT_ARGUMENTS);
  IREE_ASSERT_OK(hrx_status_to_iree(
      hrx_graph_add_kernel_node(replacement, nullptr, 0, &attrs, nullptr)));
  IREE_EXPECT_STATUS_IS(
      IREE_STATUS_UNIMPLEMENTED,
      hrx_status_to_iree(hrx_graph_exec_update(exec_, replacement)));
  IREE_ASSERT_OK(hrx_status_to_iree(hrx_graph_exec_launch(exec_, stream_)));
  IREE_ASSERT_OK(
      hrx_status_to_iree(hrx_stream_synchronize(stream_, HRX_WAIT_FLAG_NONE)));
  EXPECT_EQ(result_, arguments_.value);
}

INSTANTIATE_TEST_SUITE_P(
    DispatchFlags, GraphKernelTest,
    ::testing::Values(HRX_DISPATCH_FLAG_NONE,
                      HRX_DISPATCH_FLAG_ALLOW_INLINE_EXECUTION));

}  // namespace
