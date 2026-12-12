// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include "common/context.h"
#include "common/device.h"
#include "common/graph.h"
#include "common/graph_memory.h"
#include "common/hrx_bridge.h"
#include "common/init.h"
#include "common/stream.h"
#include "iree/hal/queue.h"
#include "iree/testing/gtest.h"
#include "iree/testing/status_matchers.h"
#include "libhrx/src/libhrx/stream.h"

namespace {

// Accepts allocation and unmap on the real queue. Rejects only the bind
// that would have signaled the launch stream.
struct RejectBindQueue {
  // Boundary temporarily installed on the launch stream.
  iree_hal_queue_t base;
  // Native queue borrowed from the stream's primary.
  iree_hal_queue_t* target;

  static iree_hal_queue_t* Target(iree_hal_queue_t* queue) {
    return reinterpret_cast<RejectBindQueue*>(queue)->target;
  }

  static iree_status_t Allocate(
      iree_hal_queue_t* queue, iree_hal_semaphore_list_t waits,
      iree_hal_semaphore_list_t signals, iree_hal_pool_t* pool,
      iree_host_size_t count,
      const iree_hal_pool_reservation_request_t* requests,
      iree_hal_buffer_t** buffers) {
    return iree_hal_queue_alloca(Target(queue), waits, signals, pool, count,
                                 requests, buffers);
  }

  static iree_status_t Map(iree_hal_queue_t* queue,
                           iree_hal_semaphore_list_t waits,
                           iree_hal_semaphore_list_t signals,
                           iree_host_size_t count,
                           const iree_hal_memory_mapping_t* mappings,
                           iree_hal_queue_map_flags_t flags) {
    if (mappings[0].source) {
      return iree_status_from_code(IREE_STATUS_ABORTED);
    }
    return iree_hal_queue_map(Target(queue), waits, signals, count, mappings,
                              flags);
  }

  explicit RejectBindQueue(iree_hal_queue_t* queue) : target(queue) {
    static const iree_hal_queue_vtable_t vtable = {
        .destroy = [](iree_hal_queue_t*) {},
        .flush =
            [](iree_hal_queue_t* queue) {
              return iree_hal_queue_flush(Target(queue));
            },
        .alloca = Allocate,
        .map = Map,
    };
    iree_hal_queue_params_t params;
    iree_hal_queue_params_initialize(&params);
    iree_hal_queue_initialize(iree_hal_queue_family(queue), &params, &vtable,
                              &base);
  }

  ~RejectBindQueue() { iree_hal_queue_release(&base); }
};

class GraphMemoryGpuTest : public testing::Test {
 protected:
  void SetUp() override {
    const iree_hal_streaming_init_options_t options = {};
    IREE_ASSERT_OK(
        iree_hal_streaming_init_global(&options, iree_allocator_system()));
    device_ = iree_hal_streaming_device_entry(0);
    IREE_ASSERT_OK(iree_hal_streaming_context_create(
        device_, {}, iree_allocator_system(), &context_));
    IREE_ASSERT_OK(iree_hal_streaming_stream_create(
        context_, nullptr, IREE_HAL_STREAMING_STREAM_FLAG_NONE, 0,
        iree_allocator_system(), &stream_));
    IREE_ASSERT_OK(iree_hal_streaming_graph_create(
        context_, IREE_HAL_STREAMING_GRAPH_FLAG_NONE, iree_allocator_system(),
        &graph_));
    const iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_ALL;
    iree_hal_streaming_graph_mem_alloc_node_attrs_t attrs = {.bytesize = 64};
    IREE_ASSERT_OK(iree_hal_streaming_graph_allocation_create(
        context_, attrs.bytesize, 1, &device_->hrx_device, &access,
        &attrs.allocation, &attrs.dptr));
    iree_hal_streaming_graph_node_t* node = nullptr;
    iree_status_t status = iree_hal_streaming_graph_add_mem_alloc_node(
        graph_, nullptr, 0, &attrs, &node);
    if (!iree_status_is_ok(status)) {
      iree_hal_streaming_graph_allocation_release(attrs.allocation);
    }
    IREE_ASSERT_OK(status);
    IREE_ASSERT_OK(iree_hal_streaming_graph_instantiate(
        graph_, IREE_HAL_STREAMING_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        &exec_));
  }

  void TearDown() override {
    iree_hal_streaming_graph_exec_release(exec_);
    iree_hal_streaming_graph_release(graph_);
    iree_hal_streaming_context_unregister_stream(context_, stream_);
    iree_hal_streaming_stream_release(stream_);
    iree_hal_streaming_context_release(context_);
    iree_hal_streaming_cleanup_global();
  }

  void RejectBind() {
    hrx_stream_t stream = stream_->hrx_stream;
    hrx_semaphore_t gate = nullptr;
    IREE_ASSERT_OK(
        HRX_CALL(hrx_semaphore_create(device_->hrx_device, 0, &gate)));
    IREE_EXPECT_OK(HRX_CALL(hrx_stream_wait_on(stream, {gate, 1})));
    const uint64_t predecessor = stream->timepoint;

    RejectBindQueue queue(stream->hal_queue);
    stream->hal_queue = &queue.base;
    iree_hal_streaming_graph_exec_launch_result_t result;
    IREE_EXPECT_STATUS_IS(
        IREE_STATUS_ABORTED,
        iree_hal_streaming_graph_exec_launch(exec_, stream_, &result));
    stream->hal_queue = queue.target;
    EXPECT_EQ(stream->timepoint, predecessor);
    IREE_EXPECT_STATUS_IS(IREE_STATUS_ABORTED,
                          HRX_CALL(hrx_stream_flush(stream)));
    EXPECT_EQ(iree_hal_streaming_graph_memory_used_current(device_), 0u);
    IREE_EXPECT_OK(iree_hal_streaming_graph_memory_trim(device_));
    EXPECT_GT(iree_hal_streaming_graph_memory_reserved_current(device_), 0u);

    IREE_EXPECT_OK(HRX_CALL(hrx_semaphore_signal(gate, 1)));
    hrx_semaphore_release(gate);
    IREE_ASSERT_OK(iree_hal_streaming_graph_exec_destroy_handle(exec_));
    exec_ = nullptr;
    // Trim is nonblocking. Releasing the executable must have joined the
    // private memory point even though no graph block signaled its output.
    IREE_ASSERT_OK(iree_hal_streaming_graph_memory_trim(device_));
    EXPECT_EQ(iree_hal_streaming_graph_memory_reserved_current(device_), 0u);
  }

  // Registered device owning the graph memory cache.
  iree_hal_streaming_device_t* device_ = nullptr;
  // Context owning the stable virtual address.
  iree_hal_streaming_context_t* context_ = nullptr;
  // Launch stream whose preceding work gates allocation and unmap.
  iree_hal_streaming_stream_t* stream_ = nullptr;
  // Template with a single allocation node.
  iree_hal_streaming_graph_t* graph_ = nullptr;
  // Replay automatically unmaps any previous allocation before rebinding.
  iree_hal_streaming_graph_exec_t* exec_ = nullptr;
};

TEST_F(GraphMemoryGpuTest, RejectedFirstBindDrainsAllocation) { RejectBind(); }

TEST_F(GraphMemoryGpuTest, RejectedReplayBindDrainsUnmap) {
  iree_hal_streaming_graph_exec_launch_result_t result;
  IREE_ASSERT_OK(iree_hal_streaming_graph_exec_launch(exec_, stream_, &result));
  EXPECT_GT(iree_hal_streaming_graph_memory_used_current(device_), 0u);
  RejectBind();
}

}  // namespace
