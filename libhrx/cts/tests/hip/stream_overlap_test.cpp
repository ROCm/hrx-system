// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>

#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "iree/testing/gtest.h"
#include "libhrx/cts/core/amdgpu_executable_test_data.hpp"

namespace {

struct StreamOverlapProbe {
  // Entry publication for each participating stream.
  uint32_t entered[2];
  // Whether each stream observed its peer before its finite probe retired.
  uint32_t observed_peer[2];
};

class HipStreamOverlapTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_TRUE(library_.Open()) << library_.error();
    ASSERT_EQ(hipSuccess, Resolve<decltype(&hipInit)>("hipInit")(0));
  }

  static void TearDownTestSuite() {
    if (!library_.is_open()) {
      return;
    }
    EXPECT_EQ(hipSuccess, Resolve<decltype(&hipHALDeinit)>("hipHALDeinit")());
    EXPECT_TRUE(library_.Close()) << library_.error();
  }

  void SetUp() override {
    hipDeviceProp_t properties = {};
    ASSERT_EQ(hipSuccess,
              Resolve<decltype(&hipGetDevicePropertiesR0600)>(
                  "hipGetDevicePropertiesR0600")(&properties, /*device=*/0));
    const auto image =
        hrx_cts::FindAmdgpuExecutableTestImage(properties.gcnArchName);
    ASSERT_NE(nullptr, image.file);
    ASSERT_EQ(hipSuccess, Resolve<decltype(&hipModuleLoadData)>(
                              "hipModuleLoadData")(&module_, image.file->data));
    ASSERT_EQ(hipSuccess,
              Resolve<decltype(&hipModuleGetFunction)>("hipModuleGetFunction")(
                  &overlap_function_, module_, "hrx_probe_stream_overlap"));
    ASSERT_EQ(hipSuccess,
              Resolve<decltype(&hipModuleGetFunction)>("hipModuleGetFunction")(
                  &store_function_, module_, "hrx_store_output"));

    ASSERT_EQ(hipSuccess, Resolve<decltype(&hipMalloc)>("hipMalloc")(
                              &device_probe_, sizeof(StreamOverlapProbe)));
    ASSERT_EQ(hipSuccess, Resolve<decltype(&hipMemset)>("hipMemset")(
                              device_probe_, 0, sizeof(StreamOverlapProbe)));
    ASSERT_EQ(hipSuccess, Resolve<decltype(&hipMalloc)>("hipMalloc")(
                              &output_, sizeof(uint32_t)));

    const auto create_stream = Resolve<decltype(&hipStreamCreateWithFlags)>(
        "hipStreamCreateWithFlags");
    for (hipStream_t& stream : streams_) {
      ASSERT_EQ(hipSuccess, create_stream(&stream, hipStreamNonBlocking));
    }
  }

  void TearDown() override {
    const auto destroy_stream =
        Resolve<decltype(&hipStreamDestroy)>("hipStreamDestroy");
    for (hipStream_t& stream : streams_) {
      if (stream) {
        EXPECT_EQ(hipSuccess, destroy_stream(stream));
        stream = nullptr;
      }
    }
    if (output_) {
      EXPECT_EQ(hipSuccess, Resolve<decltype(&hipFree)>("hipFree")(output_));
      output_ = nullptr;
    }
    if (device_probe_) {
      EXPECT_EQ(hipSuccess,
                Resolve<decltype(&hipFree)>("hipFree")(device_probe_));
      device_probe_ = nullptr;
    }
    if (module_) {
      EXPECT_EQ(hipSuccess, Resolve<decltype(&hipModuleUnload)>(
                                "hipModuleUnload")(module_));
      module_ = nullptr;
    }
  }

  template <typename T>
  static T Resolve(const char* name) {
    T function = library_.Resolve<T>(name);
    EXPECT_NE(nullptr, function) << name << ": " << library_.error();
    return function;
  }

  static inline hrx::hip::testing::HipDso library_;
  // Loaded module containing the finite overlap and store probes.
  hipModule_t module_ = nullptr;
  // Device function publishing and observing cross-stream entry.
  hipFunction_t overlap_function_ = nullptr;
  // Device function used to verify same-stream FIFO order.
  hipFunction_t store_function_ = nullptr;
  // Device-visible overlap observation storage.
  hipDeviceptr_t device_probe_ = nullptr;
  // Device output used to verify same-stream FIFO order.
  hipDeviceptr_t output_ = nullptr;
  // Two independently placed nonblocking logical streams.
  hipStream_t streams_[2] = {};
};

TEST_F(HipStreamOverlapTest, FiniteKernelsOverlapAcrossLogicalStreams) {
  // One sleep instruction delays a wave for a bounded number of device cycles.
  // This bound is deliberately generous relative to queue scheduling latency,
  // but remains a finite workload rather than a wall-clock test deadline.
  constexpr uint32_t kProbeIterationCount = 4 * 1024 * 1024;
  const auto launch =
      Resolve<decltype(&hipModuleLaunchKernel)>("hipModuleLaunchKernel");
  for (uint32_t i = 0; i < 2; ++i) {
    uint32_t stream_index = i;
    uint32_t probe_iteration_count = kProbeIterationCount;
    void* arguments[] = {&device_probe_, &stream_index, &probe_iteration_count};
    ASSERT_EQ(hipSuccess,
              launch(overlap_function_, 1, 1, 1, 1, 1, 1,
                     /*shared_memory_bytes=*/0, streams_[i], arguments,
                     /*extra=*/nullptr));
  }

  const auto synchronize =
      Resolve<decltype(&hipStreamSynchronize)>("hipStreamSynchronize");
  for (hipStream_t stream : streams_) {
    ASSERT_EQ(hipSuccess, synchronize(stream));
  }
  StreamOverlapProbe probe = {};
  ASSERT_EQ(hipSuccess,
            Resolve<decltype(&hipMemcpy)>("hipMemcpy")(
                &probe, device_probe_, sizeof(probe), hipMemcpyDeviceToHost));
  EXPECT_EQ(1u, probe.entered[0]);
  EXPECT_EQ(1u, probe.entered[1]);
  EXPECT_EQ(1u, probe.observed_peer[0]);
  EXPECT_EQ(1u, probe.observed_peer[1]);

  // Queue placement must not weaken ordinary same-stream FIFO ordering.
  constexpr std::array<uint32_t, 2> kStoreValues = {17u, 31u};
  for (uint32_t value : kStoreValues) {
    void* arguments[] = {&output_, &value};
    ASSERT_EQ(hipSuccess,
              launch(store_function_, 1, 1, 1, 1, 1, 1,
                     /*shared_memory_bytes=*/0, streams_[0], arguments,
                     /*extra=*/nullptr));
  }
  ASSERT_EQ(hipSuccess, synchronize(streams_[0]));
  uint32_t output = 0;
  ASSERT_EQ(hipSuccess,
            Resolve<decltype(&hipMemcpy)>("hipMemcpy")(
                &output, output_, sizeof(output), hipMemcpyDeviceToHost));
  EXPECT_EQ(31u, output);
}

}  // namespace
