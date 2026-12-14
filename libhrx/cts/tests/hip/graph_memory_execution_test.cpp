// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>

#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "iree/testing/gtest.h"
#include "libhrx/cts/core/amdgpu_executable_test_data.hpp"

namespace {

#define RESOLVE(name)                                           \
  const auto name = library_.Resolve<decltype(&::name)>(#name); \
  ASSERT_NE(nullptr, name)

class HipGraphMemoryExecutionTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(library_.Open()) << library_.error();
    const auto initialize = library_.Resolve<decltype(&hipInit)>("hipInit");
    ASSERT_NE(nullptr, initialize);
    ASSERT_EQ(hipSuccess, initialize(0));
  }

  static void TearDownTestSuite() {
    if (library_.is_open()) {
      const auto deinitialize =
          library_.Resolve<hipError_t (*)()>("hipHALDeinit");
      ASSERT_NE(nullptr, deinitialize);
      EXPECT_EQ(hipSuccess, deinitialize());
      EXPECT_TRUE(library_.Close()) << library_.error();
    }
  }

  void SetUp() override {
    RESOLVE(hipGetDevice);
    RESOLVE(hipGetDevicePropertiesR0600);
    RESOLVE(hipModuleLoadData);
    ASSERT_EQ(hipSuccess, hipGetDevice(&device_));
    hipDeviceProp_t properties = {};
    ASSERT_EQ(hipSuccess, hipGetDevicePropertiesR0600(&properties, device_));
    const auto image =
        hrx_cts::FindAmdgpuExecutableTestImage(properties.gcnArchName);
    ASSERT_NE(nullptr, image.file)
        << "no embedded HSACO for " << properties.gcnArchName;
    ASSERT_EQ(hipSuccess, hipModuleLoadData(&module_, image.file->data));
  }

  void TearDown() override {
    if (stream_) {
      EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipStreamSynchronize)>(
                                "hipStreamSynchronize")(stream_));
    }
    if (executable_) {
      EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipGraphExecDestroy)>(
                                "hipGraphExecDestroy")(executable_));
    }
    if (graph_) {
      EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipGraphDestroy)>(
                                "hipGraphDestroy")(graph_));
    }
    for (auto graph : templates_) {
      if (graph) {
        EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipGraphDestroy)>(
                                  "hipGraphDestroy")(graph));
      }
    }
    if (event_) {
      EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipEventDestroy)>(
                                "hipEventDestroy")(event_));
    }
    if (buffer_) {
      EXPECT_EQ(hipSuccess,
                library_.Resolve<decltype(&hipFree)>("hipFree")(buffer_));
    }
    if (module_) {
      EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipModuleUnload)>(
                                "hipModuleUnload")(module_));
    }
    if (stream_) {
      EXPECT_EQ(hipSuccess, library_.Resolve<decltype(&hipStreamDestroy)>(
                                "hipStreamDestroy")(stream_));
    }
  }

  // One public HIP runtime shared through synchronous suite teardown.
  static inline hrx::hip::testing::HipDso library_;
  // Device selected for the loaded executable and graph allocations.
  int device_ = -1;
  // Event referenced by record and wait nodes.
  hipEvent_t event_ = nullptr;
  // Device operand owned through all executable and template destruction.
  hipDeviceptr_t buffer_ = nullptr;
  // One independently owned description per public operation.
  std::array<hipGraph_t, hipGraphNodeTypeCount> templates_ = {};
  // Stream joined before any graph, module, or host storage is released.
  hipStream_t stream_ = nullptr;
  // Template retaining the stable virtual address.
  hipGraph_t graph_ = nullptr;
  // Compiled replay, including copied opaque kernel arguments.
  hipGraphExec_t executable_ = nullptr;
  // Native executable providing the numeric kernel.
  hipModule_t module_ = nullptr;
  // Host input remains alive through teardown on assertion failures.
  std::array<uint32_t, 4> input_ = {1, 2, 3, 4};
  // Host output remains alive through teardown on assertion failures.
  std::array<uint32_t, 4> output_ = {};
};

TEST_F(HipGraphMemoryExecutionTest, OpaqueKernelArgumentsSurviveTrimAndReplay) {
  RESOLVE(hipModuleGetFunction);
  RESOLVE(hipStreamCreateWithFlags);
  RESOLVE(hipStreamSynchronize);
  RESOLVE(hipGraphCreate);
  RESOLVE(hipGraphAddMemAllocNode);
  RESOLVE(hipGraphAddMemcpyNode1D);
  RESOLVE(hipGraphAddKernelNode);
  RESOLVE(hipGraphAddMemFreeNode);
  RESOLVE(hipGraphInstantiateWithFlags);
  RESOLVE(hipGraphLaunch);
  RESOLVE(hipDeviceGraphMemTrim);

  hipFunction_t function = nullptr;
  ASSERT_EQ(hipSuccess, hipModuleGetFunction(&function, module_,
                                             "hrx_transform_nested_pointers"));
  ASSERT_EQ(hipSuccess,
            hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess, hipGraphCreate(&graph_, 0));

  hipMemAllocNodeParams allocation = {};
  allocation.poolProps.allocType = hipMemAllocationTypePinned;
  allocation.poolProps.location.type = hipMemLocationTypeDevice;
  allocation.poolProps.location.id = device_;
  allocation.bytesize = sizeof(input_) + sizeof(output_);
  hipGraphNode_t allocation_node = nullptr;
  ASSERT_EQ(hipSuccess, hipGraphAddMemAllocNode(&allocation_node, graph_,
                                                nullptr, 0, &allocation));
  auto* input = static_cast<uint32_t*>(allocation.dptr);
  auto* output = input + input_.size();
  hipGraphNode_t upload = nullptr;
  ASSERT_EQ(hipSuccess,
            hipGraphAddMemcpyNode1D(&upload, graph_, &allocation_node, 1, input,
                                    input_.data(), sizeof(input_),
                                    hipMemcpyHostToDevice));
  struct {
    // The first pointer is nested in a by-value kernel argument.
    uint32_t* input;
    // The second is an interior pointer into the same graph allocation.
    uint32_t* output;
  } pointers = {input, output};
  uint32_t scale = 5;
  uint32_t offset = 2;
  void* arguments[] = {&pointers, &scale, &offset};
  const hipKernelNodeParams parameters = {
      .blockDim = {1, 1, 1},
      .func = function,
      .gridDim = {1, 1, 1},
      .kernelParams = arguments,
  };
  hipGraphNode_t kernel = nullptr;
  ASSERT_EQ(hipSuccess,
            hipGraphAddKernelNode(&kernel, graph_, &upload, 1, &parameters));
  hipGraphNode_t download = nullptr;
  ASSERT_EQ(hipSuccess, hipGraphAddMemcpyNode1D(
                            &download, graph_, &kernel, 1, output_.data(),
                            output, sizeof(output_), hipMemcpyDeviceToHost));
  hipGraphNode_t free_node = nullptr;
  ASSERT_EQ(hipSuccess, hipGraphAddMemFreeNode(&free_node, graph_, &download, 1,
                                               allocation.dptr));
  ASSERT_EQ(hipSuccess, hipGraphInstantiateWithFlags(&executable_, graph_, 0));
  for (uint32_t replay = 0; replay < 3; ++replay) {
    ASSERT_EQ(hipSuccess, hipGraphLaunch(executable_, stream_));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream_));
    for (size_t i = 0; i < input_.size(); ++i) {
      EXPECT_EQ(input_[i] * scale + offset, output_[i]);
      input_[i] += 7;
    }
    // Return the actual backing while the recorded kernel keeps the same
    // opaque pointers. The next launch must remap before executing it.
    ASSERT_EQ(hipSuccess, hipDeviceGraphMemTrim(device_));
  }
}

TEST_F(HipGraphMemoryExecutionTest,
       KernelEditsAreIndependentOfArgumentHistory) {
  RESOLVE(hipModuleGetFunction);
  RESOLVE(hipStreamCreateWithFlags);
  RESOLVE(hipStreamSynchronize);
  RESOLVE(hipMalloc);
  RESOLVE(hipMemsetAsync);
  RESOLVE(hipMemcpyAsync);
  RESOLVE(hipGraphCreate);
  RESOLVE(hipGraphAddKernelNode);
  RESOLVE(hipGraphKernelNodeGetParams);
  RESOLVE(hipGraphKernelNodeSetParams);
  RESOLVE(hipGraphNodeSetParams);
  RESOLVE(hipGraphInstantiateWithFlags);
  RESOLVE(hipGraphExecUpdate);
  RESOLVE(hipGraphExecKernelNodeSetParams);
  RESOLVE(hipGraphExecNodeSetParams);
  RESOLVE(hipGraphLaunch);

  hipFunction_t store = nullptr;
  hipFunction_t report = nullptr;
  hipFunction_t noop = nullptr;
  ASSERT_EQ(hipSuccess,
            hipModuleGetFunction(&store, module_, "hrx_store_output"));
  ASSERT_EQ(hipSuccess,
            hipModuleGetFunction(&report, module_, "hrx_report_dispatch_size"));
  ASSERT_EQ(hipSuccess, hipModuleGetFunction(&noop, module_, "hrx_noop"));
  ASSERT_EQ(hipSuccess,
            hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  ASSERT_EQ(hipSuccess, hipMalloc(&buffer_, sizeof(output_)));
  ASSERT_EQ(hipSuccess, hipGraphCreate(&graph_, 0));
  uint32_t value = 37;
  void* arguments[] = {&buffer_, &value};
  const hipKernelNodeParams original = {
      .blockDim = {1, 1, 1},
      .func = store,
      .gridDim = {1, 1, 1},
      .kernelParams = arguments,
  };
  hipGraphNode_t node = nullptr;
  ASSERT_EQ(hipSuccess,
            hipGraphAddKernelNode(&node, graph_, nullptr, 0, &original));
  hipKernelNodeParams packed = {};
  ASSERT_EQ(hipSuccess, hipGraphKernelNodeGetParams(node, &packed));
  ASSERT_NE(nullptr, packed.extra);
  // The source aliases the current image, first in the arena, then owned by
  // an edit. The queried tokens belong to this template throughout.
  for (int i = 0; i < 2; ++i) {
    ASSERT_EQ(hipSuccess, hipGraphKernelNodeSetParams(node, &packed));
  }
  ASSERT_EQ(hipSuccess, hipGraphInstantiateWithFlags(&executable_, graph_, 0));
  auto check = [&](uint32_t first, uint32_t second) {
    ASSERT_EQ(hipSuccess, hipMemsetAsync(buffer_, 0, sizeof(output_), stream_));
    ASSERT_EQ(hipSuccess, hipGraphLaunch(executable_, stream_));
    ASSERT_EQ(hipSuccess,
              hipMemcpyAsync(output_.data(), buffer_, sizeof(output_),
                             hipMemcpyDeviceToHost, stream_));
    ASSERT_EQ(hipSuccess, hipStreamSynchronize(stream_));
    EXPECT_EQ((std::array<uint32_t, 4>{first, second, 0, 0}), output_);
  };
  ASSERT_NO_FATAL_FAILURE(check(37, 0));

  auto& replacement = templates_[hipGraphNodeTypeKernel];
  ASSERT_EQ(hipSuccess, hipGraphCreate(&replacement, 0));
  hipGraphNodeParams edit = {
      .type = hipGraphNodeTypeKernel,
      .kernel =
          {
              .blockDim = {1, 1, 1},
              .func = noop,
              .gridDim = {1, 1, 1},
          },
  };
  hipGraphNode_t smaller = nullptr;
  ASSERT_EQ(hipSuccess, hipGraphAddKernelNode(&smaller, replacement, nullptr, 0,
                                              &edit.kernel));
  ASSERT_EQ(hipSuccess, hipGraphKernelNodeGetParams(smaller, &edit.kernel));
  ASSERT_EQ(nullptr, edit.kernel.extra);
  ASSERT_EQ(nullptr, edit.kernel.kernelParams);
  arguments[1] = nullptr;
  for (bool empty : {true, false}) {
    SCOPED_TRACE(empty);
    if (!empty) {
      edit.kernel = {
          .blockDim = {16, 1, 1},
          .func = report,
          .gridDim = {2, 1, 1},
          .kernelParams = arguments,
          .sharedMemBytes = 128,
      };
    }
    ASSERT_EQ(hipSuccess, hipGraphNodeSetParams(smaller, &edit));
    for (bool whole : {true, false}) {
      SCOPED_TRACE(whole);
      if (whole) {
        hipGraphNode_t error_node = nullptr;
        hipGraphExecUpdateResult result = hipGraphExecUpdateError;
        ASSERT_EQ(hipSuccess, hipGraphExecUpdate(executable_, replacement,
                                                 &error_node, &result));
        EXPECT_EQ(hipGraphExecUpdateSuccess, result);
        EXPECT_EQ(nullptr, error_node);
      } else {
        ASSERT_EQ(hipSuccess,
                  hipGraphExecNodeSetParams(executable_, node, &edit));
      }
      ASSERT_EQ(hipSuccess, hipGraphExecKernelNodeSetParams(executable_, node,
                                                            &edit.kernel));
      // A missing second argument must leave the smaller image installed.
      EXPECT_EQ(hipErrorInvalidValue,
                hipGraphExecKernelNodeSetParams(executable_, node, &original));
      ASSERT_NO_FATAL_FAILURE(check(empty ? 0 : 32, empty ? 0 : 16));
      ASSERT_EQ(hipSuccess,
                hipGraphExecKernelNodeSetParams(executable_, node, &packed));
      ASSERT_NO_FATAL_FAILURE(check(37, 0));
    }
  }
}

TEST_F(HipGraphMemoryExecutionTest, UpdateRespectsEveryPublicOperationKind) {
  RESOLVE(hipModuleGetFunction);
  RESOLVE(hipMalloc);
  RESOLVE(hipCtxGetCurrent);
  RESOLVE(hipEventCreateWithFlags);
  RESOLVE(hipGraphCreate);
  RESOLVE(hipGraphAddMemAllocNode);
  RESOLVE(hipGraphAddMemFreeNode);
  RESOLVE(hipGraphAddKernelNode);
  RESOLVE(hipGraphAddMemcpyNode1D);
  RESOLVE(hipGraphAddMemsetNode);
  RESOLVE(hipGraphAddHostNode);
  RESOLVE(hipGraphAddEmptyNode);
  RESOLVE(hipGraphAddChildGraphNode);
  RESOLVE(hipGraphAddEventRecordNode);
  RESOLVE(hipGraphAddEventWaitNode);
  RESOLVE(hipGraphAddBatchMemOpNode);
  RESOLVE(hipGraphNodeGetType);
  RESOLVE(hipGraphInstantiateWithFlags);
  RESOLVE(hipGraphExecUpdate);
  RESOLVE(hipGraphExecDestroy);

  std::array<hipGraphNode_t, hipGraphNodeTypeCount> nodes = {};
  auto add = [&](hipGraphNodeType kind, auto constructor, auto... args) {
    ASSERT_EQ(hipSuccess, hipGraphCreate(&templates_[kind], 0));
    ASSERT_EQ(hipSuccess,
              constructor(&nodes[kind], templates_[kind], nullptr, 0, args...));
    hipGraphNodeType reported = hipGraphNodeTypeCount;
    ASSERT_EQ(hipSuccess, hipGraphNodeGetType(nodes[kind], &reported));
    EXPECT_EQ(kind, reported);
  };
  ASSERT_EQ(hipSuccess, hipMalloc(&buffer_, sizeof(input_)));
  hipFunction_t function = nullptr;
  ASSERT_EQ(hipSuccess, hipModuleGetFunction(&function, module_, "hrx_noop"));
  const hipKernelNodeParams kernel = {
      .blockDim = {1, 1, 1},
      .func = function,
      .gridDim = {1, 1, 1},
  };
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeKernel, hipGraphAddKernelNode, &kernel));
  const hipMemsetParams fill = {
      .dst = buffer_,
      .elementSize = 4,
      .height = 1,
      .value = 47,
      .width = 1,
  };
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeMemset, hipGraphAddMemsetNode, &fill));
  // The host copy and application function use the same execution path.
  ASSERT_NO_FATAL_FAILURE(add(hipGraphNodeTypeMemcpy, hipGraphAddMemcpyNode1D,
                              output_.data(), input_.data(), sizeof(input_),
                              hipMemcpyHostToHost));
  const hipHostNodeParams host = {.fn = +[](void*) {}};
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeHost, hipGraphAddHostNode, &host));
  ASSERT_NO_FATAL_FAILURE(add(hipGraphNodeTypeEmpty, hipGraphAddEmptyNode));
  ASSERT_NO_FATAL_FAILURE(add(hipGraphNodeTypeGraph, hipGraphAddChildGraphNode,
                              templates_[hipGraphNodeTypeEmpty]));
  ASSERT_EQ(hipSuccess,
            hipEventCreateWithFlags(&event_, hipEventDisableTiming));
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeWaitEvent, hipGraphAddEventWaitNode, event_));
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeEventRecord, hipGraphAddEventRecordNode, event_));

  hipMemAllocNodeParams allocation = {};
  allocation.poolProps.allocType = hipMemAllocationTypePinned;
  allocation.poolProps.location.type = hipMemLocationTypeDevice;
  allocation.poolProps.location.id = device_;
  allocation.bytesize = sizeof(input_);
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeMemAlloc, hipGraphAddMemAllocNode, &allocation));
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeMemFree, hipGraphAddMemFreeNode, allocation.dptr));
  hipStreamBatchMemOpParams write = {};
  write.writeValue.operation = hipStreamMemOpWriteValue32;
  write.writeValue.address = buffer_;
  hipBatchMemOpNodeParams batch = {.count = 1, .paramArray = &write};
  ASSERT_EQ(hipSuccess, hipCtxGetCurrent(&batch.ctx));
  ASSERT_NO_FATAL_FAILURE(
      add(hipGraphNodeTypeBatchMemOp, hipGraphAddBatchMemOpNode, &batch));

  for (size_t i = 0; i < nodes.size(); ++i) {
    SCOPED_TRACE(i);
    // Symbol copies report Memcpy. External semaphore construction is
    // unsupported. Every other enum member needs a real node above.
    if (i == hipGraphNodeTypeMemcpyFromSymbol ||
        i == hipGraphNodeTypeMemcpyToSymbol ||
        i == hipGraphNodeTypeExtSemasSignal ||
        i == hipGraphNodeTypeExtSemasWait) {
      continue;
    }
    ASSERT_NE(nullptr, nodes[i]);
    ASSERT_EQ(hipSuccess,
              hipGraphInstantiateWithFlags(&executable_, templates_[i], 0));
    for (size_t j = 0; j < nodes.size(); ++j) {
      if (!nodes[j]) {
        continue;
      }
      SCOPED_TRACE(j);
      hipGraphNode_t error_node = nullptr;
      hipGraphExecUpdateResult result = hipGraphExecUpdateError;
      EXPECT_EQ(
          i == j ? hipSuccess : hipErrorGraphExecUpdateFailure,
          hipGraphExecUpdate(executable_, templates_[j], &error_node, &result));
      EXPECT_EQ(i == j ? hipGraphExecUpdateSuccess
                       : hipGraphExecUpdateErrorNodeTypeChanged,
                result);
      EXPECT_EQ(i == j ? nullptr : nodes[j], error_node);
    }
    ASSERT_EQ(hipSuccess, hipGraphExecDestroy(executable_));
    executable_ = nullptr;
  }
}

#undef RESOLVE

}  // namespace
