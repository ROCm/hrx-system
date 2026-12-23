// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

#include "iree/hal/api.h"
#include "iree/hal/slab_pool.h"
#include "iree/testing/gtest.h"
#include "loom/binding/c/test/target/amd/xdna/testdata/wide_displacement.h"
#include "loom/target/profile.h"
#include "loomc/target/amd/xdna.h"
#include "loomc/target/amd/xdna/iree_hal.h"
#include "target.h"
#include "test/target/iree_hal_execution_test_util.h"
#include "test/target/iree_hal_sparse_test_buffer.h"
#include "test/util.h"

namespace loomc::testing::target {
namespace {

using XdnaExecutionTest = IreeHalExecutionTest;

// Address truncation or a lost carry selects another mapped word. Give
// every word its full byte offset so aliasing is visible in the result.
void CheckWideDisplacements(const IreeHalKernelExecution& execution) {
  auto* group = execution.device_group;
  auto* queue = execution.dispatch_queue;
  auto* family = iree_hal_queue_family(queue);
  const iree_hal_pool_family_access_t source_access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_MAPPING_SOURCE,
  };
  const iree_hal_pool_scope_t source_scope = {
      .family_count = 1,
      .families = &source_access,
      .host =
          {
              .access = IREE_HAL_MEMORY_ACCESS_ALL,
              .modes = IREE_HAL_MAPPING_MODE_SCOPED,
          },
  };
  iree_hal_slab_pool_options_t options;
  iree_hal_slab_pool_options_initialize(&options);
  iree_hal_pool_t* source_pool = nullptr;
  iree::Status status = iree_hal_slab_pool_create(
      group, source_scope, &options, iree_allocator_system(), &source_pool);
  if (status.code() == iree::StatusCode::kUnavailable) {
    GTEST_SKIP() << status.ToString();
  }
  IREE_ASSERT_OK(status);
  HandlePtr<iree_hal_pool_t, iree_hal_pool_release> sources(source_pool);
  const iree_hal_pool_family_access_t dma_access = {
      .family = family,
      .usage = IREE_HAL_BUFFER_USAGE_STORAGE,
      .interfaces = UINT64_C(1) << IREE_HAL_BUFFER_INTERFACE_XDNA_SHIM_DMA,
  };
  const iree_hal_pool_scope_t scope = {1, &dma_access, {}};
  iree_hal_virtual_buffer_capabilities_t capabilities;
  IREE_ASSERT_OK(iree_hal_virtual_buffer_query_capabilities(
      group, scope, {1, &source_pool}, iree_allocator_system(), &capabilities));
  constexpr size_t kPages = 3;
  SparseTestBuffer<kPages> bank;
  constexpr uint64_t kStride = decltype(bank)::kHighPageOffset;
  auto page_size = std::max(
      {capabilities.reservation_granularity, capabilities.mapping_granularity,
       iree_hal_pool_query_mapping_requirements(source_pool)
           .minimum_granularity});
  if (capabilities.max_byte_length < 2 * kStride + page_size) {
    GTEST_SKIP() << "NPU cannot reserve the required sparse range";
  }
  ASSERT_GE(page_size, 16u);
  ASSERT_EQ(kStride % page_size, 0u);
  iree_hal_memory_scope_t program_scope;
  IREE_ASSERT_OK(iree_hal_device_group_resolve_memory_scope(
      group, {IREE_HAL_MEMORY_SITE_PROGRAM, family}, &program_scope));
  IREE_ASSERT_OK(bank.Initialize(group, scope, source_pool, queue, page_size,
                                 program_scope));
  for (size_t i = 0; i < kPages; ++i) {
    const uint64_t pair[] = {i * kStride, i * kStride + 8};
    IREE_ASSERT_OK(
        iree_hal_buffer_map_write(bank.backing(i), 0, pair, sizeof(pair)));
  }

  iree_hal_pool_t* host_pool = nullptr;
  const iree_hal_pool_scope_t host_scope = {1, &dma_access, source_scope.host};
  IREE_ASSERT_OK(iree_hal_slab_pool_create(
      group, host_scope, &options, iree_allocator_system(), &host_pool));
  HandlePtr<iree_hal_pool_t, iree_hal_pool_release> host(host_pool);
  iree_hal_buffer_t* buffer = nullptr;
  IREE_ASSERT_OK(iree_hal_pool_allocate_buffer(
      host_pool, iree_hal_make_pool_reservation_request(16, 8),
      iree_infinite_timeout(), &buffer));
  HandlePtr<iree_hal_buffer_t, iree_hal_buffer_release> command(buffer);
  iree_hal_semaphore_t* done = nullptr;
  IREE_ASSERT_OK(iree_hal_semaphore_create(
      execution.device, IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY, 0,
      IREE_HAL_SEMAPHORE_FLAG_DEFAULT, &done));
  HandlePtr<iree_hal_semaphore_t, iree_hal_semaphore_release> semaphore(done);

  // Reuse the same bindings while the device adds the header length to
  // successive control records. Alternate carries with nonzero high words.
  uint64_t epoch = 0;
  const std::array<uint64_t, 5> offsets = {0, kStride - 8, kStride,
                                           2 * kStride - 8, 2 * kStride};
  for (auto offset : offsets) {
    SCOPED_TRACE(offset);
    uint64_t words[] = {offset, UINT64_MAX};
    IREE_ASSERT_OK(iree_hal_buffer_map_write(buffer, 0, words, sizeof(words)));
    ++epoch;
    const iree_hal_semaphore_list_t signal = {1, &done, &epoch};
    IREE_ASSERT_OK(
        DispatchIreeHalKernel(execution, {}, bank.get(), buffer, {}, signal));
    IREE_ASSERT_OK(iree_hal_semaphore_list_wait(signal, iree_infinite_timeout(),
                                                IREE_ASYNC_WAIT_FLAG_NONE));
    IREE_ASSERT_OK(iree_hal_buffer_map_read(buffer, 0, words, sizeof(words)));
    EXPECT_EQ(words[0], offset);
    EXPECT_EQ(words[1], offset + 8 + 1);
  }
}

loomc_status_t ValidateWideDisplacementProfile(
    loomc_target_profile_t* target_profile, const char** out_skip_reason) {
  *out_skip_reason = nullptr;
  const loom_target_profile_t* native =
      loomc_target_profile_loom_target_profile(target_profile);
  if (native && native->target_bundle && native->target_bundle->snapshot &&
      native->target_bundle->snapshot->artifact_format ==
          LOOM_TARGET_ARTIFACT_FORMAT_XDNA_TRANSACTION) {
    *out_skip_reason =
        "wide_displacement fixture requires an AIE2P or AIE4 XDNA ELF target";
  }
  return loomc_ok_status();
}

TEST_F(XdnaExecutionTest, ArrayAddressAdditionPreservesBothWords) {
  const loomc_iree_hal_target_provider_t* providers[] = {
      loomc_xdna_iree_hal_target_provider()};
  const IreeHalKernelExecutionTarget target = {
      .label = "XDNA",
      .device_uri = IREE_SV("xdna"),
      .target_profile_identifier = loomc_make_cstring_view("live-xdna"),
      .source_identifier = loomc_make_cstring_view("wide_displacement.loom"),
      .make_source =
          [](const loomc_target_profile_t*) {
            const auto* source = loomc_xdna_wide_displacement_create();
            return std::string(source->data, source->size);
          },
      .kernel_export_name = loomc_make_cstring_view("wide_displacement"),
      .target_pipeline_identifier = loomc_make_cstring_view("live-xdna"),
      .target_pipeline_kind = LOOMC_TARGET_PIPELINE_KIND_PREPARED_LOW,
      .control_flow_lowering = LOOMC_TARGET_CONTROL_FLOW_LOWERING_CFG,
      .source_to_low_max_errors = 20,
      .artifact_format = loomc_make_cstring_view(LOOMC_ARTIFACT_FORMAT_XDNA),
      .artifact_identifier = loomc_make_cstring_view("wide_displacement.xdna"),
      .target_providers = providers,
      .target_provider_count = IREE_ARRAYSIZE(providers),
      .create_target_environment = loomc_target_environment_create_xdna,
      .validate_target_profile = ValidateWideDisplacementProfile,
  };
  RunKernel(target, CheckWideDisplacements);
}

}  // namespace
}  // namespace loomc::testing::target
