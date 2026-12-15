// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/dxg/linux/device_status.h"

#include <sys/ioctl.h>

#include <array>
#include <atomic>
#include <cstring>
#include <thread>

#include "gtest/gtest.h"

namespace {

constexpr NTSTATUS kStatusNoMemory = static_cast<NTSTATUS>(0xC0000017u);
constexpr NTSTATUS kDeviceFailures[] = {
    static_cast<NTSTATUS>(0xC00002B6u),  // STATUS_DEVICE_REMOVED
    static_cast<NTSTATUS>(0xC0000507u),  // STATUS_DEVICE_HUNG
    // STATUS_GRAPHICS_GPU_EXCEPTION_ON_DEVICE
    static_cast<NTSTATUS>(0xC01E0200u),
};

struct FakeDeviceState {
  // Result from the execution-state query.
  NTSTATUS query_status = 0;
  // Raw execution-state ABI value returned by a successful query.
  uint32_t execution_state = D3DKMT_DEVICEEXECUTION_ACTIVE;
  // Result from the blocking native paging wait.
  NTSTATUS wait_status = 0;
  // Native diagnostics issued after ambiguous errors or paging completion.
  std::atomic<uint32_t> query_count = 0;
  // Native waits issued before the independent device-state observation.
  uint32_t wait_count = 0;
  // Mapped paging progress supplied to the production helper.
  volatile uint64_t progress = 0;
  // Progress published by a successful native wait.
  uint64_t progress_after_wait = 7;
};

FakeDeviceState* current_state = nullptr;
amdf_linux_dxg_connection_t* current_connection = nullptr;

amdf_status_t MakeExecutionStatus(uint32_t execution_state) {
  return amdf_make_status(AMDF_STATUS_DOMAIN_D3DKMT_DEVICE_EXECUTION,
                          execution_state);
}

extern "C" uint32_t __wrap_amdf_linux_dxg_connection_invoke(void* context,
                                                            uint64_t request,
                                                            void* arguments) {
  EXPECT_EQ(context, current_connection);
  switch (_IOC_NR(request)) {
    case 0x0E: {
      ++current_state->query_count;
      auto* query = static_cast<D3DKMT_GETDEVICESTATE*>(arguments);
      EXPECT_EQ(query->hDevice, 0x10u);
      EXPECT_EQ(query->StateType, D3DKMT_DEVICESTATE_EXECUTION);
      static_assert(sizeof(query->ExecutionState) == sizeof(uint32_t));
      std::memcpy(&query->ExecutionState, &current_state->execution_state,
                  sizeof(query->ExecutionState));
      return static_cast<uint32_t>(current_state->query_status);
    }
    case 0x3A: {
      ++current_state->wait_count;
      const auto* wait =
          static_cast<D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU*>(arguments);
      EXPECT_EQ(wait->hDevice, 0x10u);
      EXPECT_EQ(wait->ObjectCount, 1u);
      EXPECT_EQ(wait->ObjectHandleArray[0], 0x20u);
      EXPECT_EQ(wait->FenceValueArray[0], 7u);
      if (current_state->wait_status == 0) {
        current_state->progress = current_state->progress_after_wait;
      }
      return static_cast<uint32_t>(current_state->wait_status);
    }
    default:
      ADD_FAILURE() << "unexpected DXG operation " << _IOC_NR(request);
      return static_cast<uint32_t>(kStatusNoMemory);
  }
}

class LinuxDxgDeviceStatusTest : public ::testing::Test {
 protected:
  void SetUp() override {
    current_state = &state_;
    current_connection = reinterpret_cast<amdf_linux_dxg_connection_t*>(this);
    kmt_.connection = current_connection;
    amdf_gpu_linux_dxg_device_status_initialize(&status_);
  }

  void TearDown() override {
    current_connection = nullptr;
    current_state = nullptr;
  }

  amdf_status_t Observe(NTSTATUS status) {
    return amdf_gpu_linux_dxg_device_status_observe_error(
        &status_, &kmt_, 0x10, amdf_linux_dxg_kmt_make_status(status));
  }

  FakeDeviceState state_;
  amdf_linux_dxg_kmt_t kmt_ = {};
  amdf_gpu_linux_dxg_device_status_t status_ = {};
};

TEST_F(LinuxDxgDeviceStatusTest, RejectedOperationDoesNotFailActiveDevice) {
  EXPECT_EQ(Observe(kStatusNoMemory),
            amdf_linux_dxg_kmt_make_status(kStatusNoMemory));
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), AMDF_STATUS_OK);
  EXPECT_EQ(state_.query_count.load(), 1u);
}

TEST_F(LinuxDxgDeviceStatusTest, ExplicitDeviceLossNeedsNoDiagnostics) {
  for (NTSTATUS failure : kDeviceFailures) {
    amdf_gpu_linux_dxg_device_status_initialize(&status_);
    const amdf_status_t lost = amdf_linux_dxg_kmt_make_status(failure);
    EXPECT_EQ(Observe(failure), lost);
    EXPECT_EQ(Observe(kStatusNoMemory), lost);
    EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), lost);
    EXPECT_EQ(state_.query_count.load(), 0u);
  }
}

TEST_F(LinuxDxgDeviceStatusTest, DiagnosticsCanReportDeviceLossDirectly) {
  for (NTSTATUS failure : kDeviceFailures) {
    amdf_gpu_linux_dxg_device_status_initialize(&status_);
    state_.query_status = failure;
    const amdf_status_t lost = amdf_linux_dxg_kmt_make_status(failure);
    EXPECT_EQ(Observe(kStatusNoMemory), lost);
    EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), lost);
  }
}

TEST_F(LinuxDxgDeviceStatusTest, TerminalExecutionStatesAreSticky) {
  const D3DKMT_DEVICEEXECUTION_STATE states[] = {
      D3DKMT_DEVICEEXECUTION_RESET,
      D3DKMT_DEVICEEXECUTION_HUNG,
      D3DKMT_DEVICEEXECUTION_STOPPED,
      D3DKMT_DEVICEEXECUTION_ERROR_OUTOFMEMORY,
      D3DKMT_DEVICEEXECUTION_ERROR_DMAFAULT,
      D3DKMT_DEVICEEXECUTION_ERROR_DMAPAGEFAULT,
  };
  for (D3DKMT_DEVICEEXECUTION_STATE execution_state : states) {
    amdf_gpu_linux_dxg_device_status_initialize(&status_);
    state_.execution_state = execution_state;
    const uint32_t previous_query_count = state_.query_count.load();
    const amdf_status_t lost = MakeExecutionStatus(execution_state);
    EXPECT_EQ(Observe(kStatusNoMemory), lost);
    state_.execution_state = D3DKMT_DEVICEEXECUTION_ACTIVE;
    EXPECT_EQ(Observe(kStatusNoMemory), lost);
    EXPECT_EQ(state_.query_count.load(), previous_query_count + 1);
  }
}

TEST_F(LinuxDxgDeviceStatusTest, FailedDiagnosticDoesNotInventDeviceLoss) {
  state_.query_status = kStatusNoMemory;
  EXPECT_EQ(Observe(kStatusNoMemory),
            amdf_linux_dxg_kmt_make_status(kStatusNoMemory));
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), AMDF_STATUS_OK);
}

TEST_F(LinuxDxgDeviceStatusTest,
       UnknownExecutionStateDoesNotInventTerminality) {
  state_.execution_state = 0x1000;
  EXPECT_EQ(Observe(kStatusNoMemory),
            amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), AMDF_STATUS_OK);
}

TEST_F(LinuxDxgDeviceStatusTest, ResetFenceIsFailureInsteadOfProgress) {
  state_.execution_state = D3DKMT_DEVICEEXECUTION_HUNG;
  state_.progress = UINT64_MAX;
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query_fence_progress(
                &status_, &kmt_, 0x10, &state_.progress),
            0u);
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_),
            MakeExecutionStatus(state_.execution_state));
  EXPECT_EQ(state_.query_count.load(), 1u);
}

TEST_F(LinuxDxgDeviceStatusTest, ResetFenceFallsBackWithoutATerminalDiagnosis) {
  struct Diagnostic {
    NTSTATUS query_status;
    uint32_t execution_state;
  };
  const Diagnostic diagnostics[] = {
      {0, D3DKMT_DEVICEEXECUTION_ACTIVE},
      {kStatusNoMemory, D3DKMT_DEVICEEXECUTION_ACTIVE},
      {0, 0x1000},
  };
  state_.progress = UINT64_MAX;
  for (const Diagnostic& diagnostic : diagnostics) {
    amdf_gpu_linux_dxg_device_status_initialize(&status_);
    state_.query_status = diagnostic.query_status;
    state_.execution_state = diagnostic.execution_state;
    const uint32_t previous_query_count = state_.query_count.load();
    EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query_fence_progress(
                  &status_, &kmt_, 0x10, &state_.progress),
              0u);
    EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_),
              amdf_make_api_status(AMDF_STATUS_CODE_DEVICE_LOST));
    EXPECT_EQ(state_.query_count.load(), previous_query_count + 1);
  }
}

TEST_F(LinuxDxgDeviceStatusTest,
       ConcurrentResetDiagnosisPreservesOneExactCause) {
  state_.execution_state = D3DKMT_DEVICEEXECUTION_ERROR_DMAPAGEFAULT;
  state_.progress = UINT64_MAX;
  std::array<uint64_t, 3> results;
  std::array<std::thread, 3> threads;
  for (size_t i = 0; i < threads.size(); ++i) {
    threads[i] = std::thread([&, i] {
      results[i] = amdf_gpu_linux_dxg_device_status_query_fence_progress(
          &status_, &kmt_, 0x10, &state_.progress);
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (uint64_t result : results) {
    EXPECT_EQ(result, 0u);
  }
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_),
            MakeExecutionStatus(state_.execution_state));
  EXPECT_GE(state_.query_count.load(), 1u);
  EXPECT_LE(state_.query_count.load(), threads.size());
}

TEST_F(LinuxDxgDeviceStatusTest, PagingWaitConfirmsActiveDevice) {
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_wait_for_paging(
                &status_, &kmt_, 0x10, 0x20, &state_.progress, 7),
            AMDF_STATUS_OK);
  EXPECT_EQ(state_.progress, 7u);
  EXPECT_EQ(state_.wait_count, 1u);
  EXPECT_EQ(state_.query_count.load(), 1u);
}

TEST_F(LinuxDxgDeviceStatusTest, HungDeviceCannotPublishPagingReadiness) {
  state_.execution_state = D3DKMT_DEVICEEXECUTION_HUNG;
  const amdf_status_t lost = MakeExecutionStatus(state_.execution_state);
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_wait_for_paging(
                &status_, &kmt_, 0x10, 0x20, &state_.progress, 7),
            lost);
  EXPECT_EQ(state_.progress, 7u);
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), lost);
}

TEST_F(LinuxDxgDeviceStatusTest, FailedPagingWaitPreservesRejection) {
  state_.wait_status = kStatusNoMemory;
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_wait_for_paging(
                &status_, &kmt_, 0x10, 0x20, &state_.progress, 7),
            amdf_linux_dxg_kmt_make_status(kStatusNoMemory));
  EXPECT_EQ(amdf_gpu_linux_dxg_device_status_query(&status_), AMDF_STATUS_OK);
  EXPECT_EQ(state_.query_count.load(), 1u);
}

}  // namespace
