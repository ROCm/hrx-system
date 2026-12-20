// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef LOOMC_TEST_TARGET_IREE_HAL_EXECUTION_H_
#define LOOMC_TEST_TARGET_IREE_HAL_EXECUTION_H_

#include <stdint.h>

#include <functional>
#include <string>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/testing/gtest.h"
#include "loomc/loomc.h"
#include "loomc/target/iree_hal.h"

namespace loomc::testing::target {

struct IreeHalKernelExecutionTarget;

// Creates the target environment used by a live HAL execution test.
using IreeHalTargetEnvironmentCreateFn =
    loomc_status_t (*)(loomc_allocator_t host_allocator,
                       loomc_target_environment_t** out_target_environment);

// Validates target-specific profile facts before the executable is compiled.
using IreeHalTargetProfileValidateFn = loomc_status_t (*)(
    loomc_target_profile_t* target_profile, const char** out_skip_reason);

// Target-specific inputs for the shared kernel-to-HAL execution test.
struct IreeHalKernelExecutionTarget {
  // Human-readable target name used in skip and failure messages.
  const char* label;

  // HAL device URI used to create the live device.
  iree_string_view_t device_uri;

  // Profile identifier passed to `loomc_target_select_iree_hal`.
  loomc_string_view_t target_profile_identifier;

  // Source identifier reported in parse diagnostics.
  loomc_string_view_t source_identifier;

  // Builds the kernel source once its live target profile is known.
  std::function<std::string(const loomc_target_profile_t*)> make_source;

  // Public kernel export compiled and dispatched by the test.
  loomc_string_view_t kernel_export_name;

  // Pipeline identifier reported by pipeline creation diagnostics.
  loomc_string_view_t target_pipeline_identifier;

  // Target pipeline kind used to lower the source module.
  loomc_target_pipeline_kind_t target_pipeline_kind;

  // Control-flow lowering policy used by the target pipeline.
  loomc_target_control_flow_lowering_t control_flow_lowering;

  // Maximum source-to-low errors accepted before pipeline creation fails.
  uint32_t source_to_low_max_errors;

  // Artifact format expected from the target-specific emitter.
  loomc_string_view_t artifact_format;

  // Artifact identifier reported by emission diagnostics.
  loomc_string_view_t artifact_identifier;

  // Static provider array used to select compiler-and-loader targets.
  const loomc_iree_hal_target_provider_t* const* target_providers;

  // Number of provider entries in `target_providers`.
  loomc_host_size_t target_provider_count;

  // Target environment factory for this backend.
  IreeHalTargetEnvironmentCreateFn create_target_environment;

  // Optional capability requirements beyond provider selection.
  IreeHalTargetProfileValidateFn validate_target_profile;
};

// Borrowed execution objects valid for the duration of an execution callback.
struct IreeHalKernelExecution {
  // Borrowed sealed group owning the devices and memory backend.
  iree_hal_device_group_t* device_group;
  // Live device that owns the executable and queues.
  iree_hal_device_t* device;
  // Explicit storage contract shared by dispatch and transfer operations.
  iree_hal_pool_t* pool;
  // Queue used for explicitly synchronized uploads and downloads.
  iree_hal_queue_t* transfer_queue;
  // Queue compatible with the loaded executable.
  iree_hal_queue_t* dispatch_queue;
  // Native executable compiled through the public Loom C API.
  iree_hal_executable_t* executable;
  // Evaluated launch geometry for the selected kernel.
  loomc_launch_config_t launch_config;
};

// One application driver registry spans the suite. Each kernel execution owns
// its devices, pools, and compiler state independently; native process-lifetime
// connections stay with their registry-owned driver between executions.
class IreeHalExecutionTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite();
  static void TearDownTestSuite();

  // Compiles and loads a kernel through the public Loom C API and invokes
  // |execute| while all compiler and HAL owners remain alive. The callback must
  // wait for its submitted work before returning. Device creation must succeed
  // on the test's declared hardware; explicit target capability skips are
  // handled separately after creation.
  void RunKernel(
      const IreeHalKernelExecutionTarget& target,
      const std::function<void(const IreeHalKernelExecution&)>& execute);

 private:
  // Suite-owned driver instances outlive every per-execution device.
  static iree_hal_driver_registry_t* driver_registry_;
};

// Dispatches the selected kernel with two whole-buffer bindings and the given
// push constants. Submission ordering is defined by the supplied semaphores.
iree_status_t DispatchIreeHalKernel(
    const IreeHalKernelExecution& execution, iree_const_byte_span_t constants,
    iree_hal_buffer_t* input_buffer, iree_hal_buffer_t* output_buffer,
    iree_hal_semaphore_list_t wait_semaphores,
    iree_hal_semaphore_list_t signal_semaphores);

// Uploads one input and one output buffer, dispatches the selected kernel, and
// downloads the output into |output_data|. Uses GTest assertions.
void ExecuteIreeHalKernelWithBuffers(const IreeHalKernelExecution& execution,
                                     iree_const_byte_span_t constants,
                                     iree_const_byte_span_t input_data,
                                     iree_byte_span_t output_data);

// Checks the standard two-element doubling kernel at a four-byte offset.
void RunIreeHalByteOffsetExecution(const IreeHalKernelExecution& execution);

}  // namespace loomc::testing::target

#endif  // LOOMC_TEST_TARGET_IREE_HAL_EXECUTION_H_
