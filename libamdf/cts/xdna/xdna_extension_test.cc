// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "amdf/amdf.h"
#include "amdf/xdna.h"
#include "gtest/gtest.h"
#include "util/device_cache.h"
#include "util/provider.h"
#include "xdna_device_fixture.h"

namespace {

const amdf_api_t* QueryApi() {
  const amdf_api_t* api = nullptr;
  EXPECT_TRUE(amdf_status_is_ok(amdf_cts_provider_query_api()(
      AMDF_ABI_VERSION_LATEST, AMDF_ABI_VERSION_LATEST, &api)));
  return api;
}

const amdf_xdna_api_t* QueryXdnaApi(const amdf_api_t* api) {
  const void* extension_api = nullptr;
  EXPECT_TRUE(amdf_status_is_ok(api->query_extension(
      AMDF_EXTENSION_XDNA, AMDF_XDNA_EXTENSION_VERSION_1,
      AMDF_XDNA_EXTENSION_VERSION_LATEST, &extension_api)));
  return static_cast<const amdf_xdna_api_t*>(extension_api);
}

TEST(XdnaExtensionTest, ReportsCompiledAvailabilityBeforeCreatingInstance) {
  const amdf_api_t* api = QueryApi();
  ASSERT_NE(api, nullptr);
  const void* extension_api = reinterpret_cast<const void*>(uintptr_t{1});

  const amdf_status_t status =
      api->query_extension(AMDF_EXTENSION_XDNA, AMDF_XDNA_EXTENSION_VERSION_1,
                           AMDF_XDNA_EXTENSION_VERSION_LATEST, &extension_api);

  ASSERT_TRUE(amdf_status_is_ok(status));
  const auto* xdna_api = static_cast<const amdf_xdna_api_t*>(extension_api);
  ASSERT_NE(xdna_api, nullptr);
  EXPECT_EQ(xdna_api->structure_size, sizeof(amdf_xdna_api_t));
  EXPECT_EQ(xdna_api->extension_version, AMDF_XDNA_EXTENSION_VERSION_LATEST);
  EXPECT_NE(xdna_api->device_query_firmware_trace_info, nullptr);
  EXPECT_NE(xdna_api->device_configure_firmware_trace, nullptr);
  EXPECT_NE(xdna_api->device_read_firmware_trace, nullptr);
  EXPECT_NE(xdna_api->context_query_result_buffer_info, nullptr);
  EXPECT_NE(xdna_api->context_attach_result_buffer, nullptr);
  EXPECT_NE(xdna_api->context_collect_result_buffer, nullptr);
  EXPECT_NE(xdna_api->context_detach_result_buffer, nullptr);
  EXPECT_NE(xdna_api->device_query_timer_clock_info, nullptr);
  EXPECT_NE(xdna_api->context_query_firmware_trace_info, nullptr);
  EXPECT_NE(xdna_api->endpoint_query_info, nullptr);
  EXPECT_NE(xdna_api->device_create, nullptr);
  EXPECT_NE(xdna_api->context_query_placement_info, nullptr);
  EXPECT_NE(xdna_api->device_query_info, nullptr);
  EXPECT_NE(xdna_api->context_create, nullptr);
  EXPECT_NE(xdna_api->context_query_info, nullptr);
  EXPECT_NE(xdna_api->context_destroy, nullptr);
  EXPECT_NE(xdna_api->context_enumerate_memory_scopes, nullptr);
  EXPECT_NE(xdna_api->kernel_queue_create, nullptr);
  EXPECT_NE(xdna_api->kernel_queue_submit, nullptr);
}

TEST(XdnaExtensionTest, ReturnsStableImmutableTable) {
  const amdf_api_t* api = QueryApi();
  ASSERT_NE(api, nullptr);

  const amdf_xdna_api_t* first_api = QueryXdnaApi(api);
  const amdf_xdna_api_t* second_api = QueryXdnaApi(api);

  EXPECT_EQ(first_api, second_api);
}

TEST(XdnaExtensionTest, VersionOneRetainsItsOriginalTableExtent) {
  const amdf_api_t* api = QueryApi();
  const void* extension_api = nullptr;
  ASSERT_EQ(
      api->query_extension(AMDF_EXTENSION_XDNA, AMDF_XDNA_EXTENSION_VERSION_1,
                           AMDF_XDNA_EXTENSION_VERSION_1, &extension_api),
      AMDF_STATUS_OK);
  const auto* xdna_api = static_cast<const amdf_xdna_api_t*>(extension_api);
  EXPECT_EQ(xdna_api->extension_version, AMDF_XDNA_EXTENSION_VERSION_1);
  EXPECT_EQ(xdna_api->structure_size,
            offsetof(amdf_xdna_api_t, device_query_firmware_trace_info));
  EXPECT_NE(xdna_api->context_destroy, nullptr);
}

TEST(XdnaExtensionTest, VersionTwoRetainsItsOriginalTableExtent) {
  const amdf_api_t* api = QueryApi();
  const void* extension_api = nullptr;
  ASSERT_EQ(
      api->query_extension(AMDF_EXTENSION_XDNA, AMDF_XDNA_EXTENSION_VERSION_2,
                           AMDF_XDNA_EXTENSION_VERSION_2, &extension_api),
      AMDF_STATUS_OK);
  const auto* xdna_api = static_cast<const amdf_xdna_api_t*>(extension_api);
  EXPECT_EQ(xdna_api->extension_version, AMDF_XDNA_EXTENSION_VERSION_2);
  EXPECT_EQ(xdna_api->structure_size,
            offsetof(amdf_xdna_api_t, context_query_firmware_trace_info));
  EXPECT_NE(xdna_api->device_query_timer_clock_info, nullptr);
}

TEST(XdnaExtensionTest, RejectsUnsupportedVersionWithoutPublishingOutput) {
  const amdf_api_t* api = QueryApi();
  ASSERT_NE(api, nullptr);
  const void* const sentinel = reinterpret_cast<const void*>(uintptr_t{1});
  const void* extension_api = sentinel;

  const amdf_status_t status = api->query_extension(
      AMDF_EXTENSION_XDNA, AMDF_XDNA_EXTENSION_VERSION_LATEST + 1,
      AMDF_XDNA_EXTENSION_VERSION_LATEST + 1, &extension_api);

  EXPECT_EQ(amdf_status_domain(status), AMDF_STATUS_DOMAIN_API);
  EXPECT_EQ(amdf_status_code(status), AMDF_STATUS_CODE_VERSION_MISMATCH);
  EXPECT_EQ(extension_api, sentinel);
}

class XdnaEndpointTest : public ::testing::Test {
 protected:
  void SetUp() override {
    api_ = QueryApi();
    ASSERT_NE(api_, nullptr);
    xdna_api_ = QueryXdnaApi(api_);
    ASSERT_NE(xdna_api_, nullptr);

    const amdf_status_t status = GetCtsDeviceCache().GetInstance(&instance_);
    if (amdf_status_domain(status) == AMDF_STATUS_DOMAIN_API &&
        amdf_status_code(status) == AMDF_STATUS_CODE_UNSUPPORTED) {
      GTEST_SKIP() << "platform provider is not implemented";
    }
    ASSERT_TRUE(amdf_status_is_ok(status));
  }

  void TearDown() override {
    if (context_ != nullptr) {
      ASSERT_EQ(xdna_api_->context_destroy(context_), AMDF_STATUS_OK);
      context_ = nullptr;
    }
  }

  amdf_status_t OpenEngine(amdf_engine_kind_t engine_kind,
                           bool* out_engine_found) {
    *out_engine_found = false;
    uint32_t endpoint_count = 0;
    amdf_status_t status =
        api_->endpoint_enumerate(instance_, 0, nullptr, &endpoint_count);
    if (!amdf_status_is_ok(status)) {
      return status;
    }
    std::vector<amdf_endpoint_summary_t> summaries(endpoint_count);
    if (endpoint_count != 0) {
      status = api_->endpoint_enumerate(instance_, endpoint_count,
                                        summaries.data(), &endpoint_count);
      if (!amdf_status_is_ok(status)) {
        return status;
      }
    }
    for (uint32_t ordinal = 0; ordinal < endpoint_count; ++ordinal) {
      const amdf_endpoint_summary_t& summary = summaries[ordinal];
      if (summary.engine_kind == engine_kind) {
        status = GetCtsDeviceCache().OpenEndpoint(summary.id, &endpoint_);
        *out_engine_found = amdf_status_is_ok(status);
        return status;
      }
    }
    return AMDF_STATUS_OK;
  }

  amdf_xdna_device_create_info_t MakeDeviceCreateInfo() {
    amdf_xdna_device_create_info_t create_info = {
        .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_CREATE_INFO,
        .structure_size = sizeof(create_info),
    };
    return create_info;
  }

  amdf_xdna_context_create_info_t MakeContextCreateInfo(
      uint32_t logical_column_count = 1) {
    amdf_xdna_context_create_info_t create_info = {
        .type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_CREATE_INFO,
        .structure_size = sizeof(create_info),
        .logical_column_count = logical_column_count,
        .physical_column_origin = AMDF_XDNA_PHYSICAL_COLUMN_ORIGIN_ANY,
        .acceptable_scheduling_modes = AMDF_XDNA_SCHEDULING_MODE_TIME_SLICED,
    };
    return create_info;
  }

  // Core table borrowed from the CTS provider.
  const amdf_api_t* api_ = nullptr;
  // XDNA table borrowed from the CTS provider.
  const amdf_xdna_api_t* xdna_api_ = nullptr;
  // Shared instance used by all device tests.
  amdf_instance_t* instance_ = nullptr;
  // Shared endpoint selected without activating a device.
  amdf_endpoint_t* endpoint_ = nullptr;
  // Shared device materialized only by tests that require one.
  amdf_device_t* device_ = nullptr;
  // Case-owned context for explicit context creation and query coverage.
  amdf_xdna_context_t* context_ = nullptr;
};

TEST_F(XdnaEndpointTest, ReturnsPassiveTargetIdentity) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }

  amdf_xdna_endpoint_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
      .structure_size = sizeof(info),
  };
  ASSERT_TRUE(
      amdf_status_is_ok(xdna_api_->endpoint_query_info(endpoint_, &info)));

  EXPECT_EQ(info.type, AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO);
  EXPECT_EQ(info.structure_size, sizeof(info));
  EXPECT_NE(info.architecture, AMDF_XDNA_ARCHITECTURE_UNKNOWN);
  EXPECT_NE(info.target_id[0], '\0');
  EXPECT_EQ(info.target_id[AMDF_XDNA_TARGET_ID_CAPACITY - 1], '\0');
}

TEST_F(XdnaEndpointTest, RejectsMalformedOutputWithoutMutation) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }

  EXPECT_EQ(
      amdf_status_code(xdna_api_->endpoint_query_info(endpoint_, nullptr)),
      AMDF_STATUS_CODE_INVALID_ARGUMENT);

  amdf_xdna_endpoint_info_t info = {
      .structure_size = sizeof(info),
      .architecture = UINT32_MAX,
  };
  EXPECT_EQ(amdf_status_code(xdna_api_->endpoint_query_info(endpoint_, &info)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(info.architecture, UINT32_MAX);

  info.type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO;
  info.next = &info;
  EXPECT_EQ(amdf_status_code(xdna_api_->endpoint_query_info(endpoint_, &info)),
            AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(info.architecture, UINT32_MAX);
}

class XdnaMemoryDiscoveryTest : public XdnaEndpointTest {
 protected:
  void TearDown() override {
    if (mapping_) {
      ASSERT_EQ(api_->host_mapping_destroy(mapping_), AMDF_STATUS_OK);
    }
    if (memory_) {
      ASSERT_EQ(api_->memory_destroy(memory_, nullptr), AMDF_STATUS_OK);
    }
    XdnaEndpointTest::TearDown();
  }

  // Case-owned backing, released before the cache destroys its device.
  amdf_memory_t* memory_ = nullptr;
  // Case-owned host view borrowing memory_.
  amdf_host_mapping_t* mapping_ = nullptr;
};

TEST_F(XdnaMemoryDiscoveryTest, SelectsLiveProfileAndUsesNativeLimits) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }

  uint32_t count = 0;
  ASSERT_EQ(
      api_->instance_enumerate_memory_scopes(instance_, 0, nullptr, &count),
      amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  std::vector<amdf_memory_scope_t*> system_scopes(count);
  ASSERT_EQ(api_->instance_enumerate_memory_scopes(
                instance_, count, system_scopes.data(), &count),
            AMDF_STATUS_OK);
  amdf_memory_scope_t* system_scope = nullptr;
  amdf_memory_scope_info_t scope_info = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO,
      .structure_size = sizeof(scope_info),
  };
  for (auto* scope : system_scopes) {
    ASSERT_EQ(api_->memory_scope_query_info(scope, &scope_info),
              AMDF_STATUS_OK);
    if (scope_info.kind == AMDF_MEMORY_SCOPE_KIND_SYSTEM) {
      system_scope = scope;
      break;
    }
  }
  ASSERT_NE(system_scope, nullptr);

  // Resource queries consume the explicitly activated device.
  const auto device_status =
      GetCtsDeviceCache().GetXdnaDevice(endpoint_, &device_);
  if (device_status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    GTEST_SKIP() << "XDNA device materialization is unavailable";
  }
  ASSERT_EQ(device_status, AMDF_STATUS_OK);

  count = 0;
  const auto device_scope_status =
      api_->device_enumerate_memory_scopes(device_, 0, nullptr, &count);
  ASSERT_EQ(device_scope_status,
            count == 0
                ? AMDF_STATUS_OK
                : amdf_make_api_status(AMDF_STATUS_CODE_BUFFER_TOO_SMALL));
  std::vector<amdf_memory_scope_t*> local_scopes(count);
  ASSERT_EQ(api_->device_enumerate_memory_scopes(device_, count,
                                                 local_scopes.data(), &count),
            AMDF_STATUS_OK);
  for (auto* scope : local_scopes) {
    amdf_memory_scope_info_t info = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO,
        .structure_size = sizeof(info),
    };
    ASSERT_EQ(api_->memory_scope_query_info(scope, &info), AMDF_STATUS_OK);
    EXPECT_EQ(info.kind, AMDF_MEMORY_SCOPE_KIND_LOCAL);
    EXPECT_NE(scope, system_scope);
  }

  const amdf_memory_device_access_t device_access = {
      .device = device_,
      .requirements =
          {
              .access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE,
              .flags = AMDF_MEMORY_FLAG_DEVICE_ADDRESS,
              .address_kinds = UINT64_C(1) << AMDF_MEMORY_ADDRESS_XDNA_DMA,
          },
  };
  amdf_memory_profile_limits_t limits = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE_LIMITS,
      .structure_size = sizeof(limits),
  };
  amdf_memory_profile_t live = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE,
      .structure_size = sizeof(live),
      .next = &limits,
  };
  amdf_memory_access_capabilities_t live_access = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES,
      .structure_size = sizeof(live_access),
  };
  uint32_t selected_ordinal = AMDF_MEMORY_PROFILE_ORDINAL_UNKNOWN;
  constexpr auto required_roles =
      AMDF_MEMORY_PROFILE_ROLE_CREATE | AMDF_MEMORY_PROFILE_ROLE_HOST_MAP;
  for (uint32_t ordinal = 0; ordinal < scope_info.memory_profile_count;
       ++ordinal) {
    const auto status = api_->memory_scope_query_device_profile(
        system_scope, ordinal, 1, &device_access, &live, &live_access);
    if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
      continue;
    }
    ASSERT_EQ(status, AMDF_STATUS_OK);
    if ((live.roles & required_roles) == required_roles &&
        (live.supported_flags & AMDF_MEMORY_FLAG_HOST_VISIBLE)) {
      selected_ordinal = ordinal;
      break;
    }
  }
  ASSERT_NE(selected_ordinal, AMDF_MEMORY_PROFILE_ORDINAL_UNKNOWN);
  ASSERT_EQ(live.ordinal, selected_ordinal);
  EXPECT_EQ(limits.count, 0u);
  EXPECT_EQ(limits.values, nullptr);
  EXPECT_EQ(limits.source, nullptr);
  ASSERT_GT(live_access.device_address.address_bit_count, 0u);
  ASSERT_LE(live_access.device_address.address_bit_count, 64u);
  ASSERT_EQ(
      live_access.address_kinds & device_access.requirements.address_kinds,
      device_access.requirements.address_kinds);

  const uint64_t granularity = live.allocation.byte_length_granularity;
  ASSERT_GT(granularity, 0u);
  amdf_memory_create_info_t create = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO,
      .structure_size = sizeof(create),
      .memory_profile_ordinal = live.ordinal,
      .access_count = 1,
      .required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE,
      .byte_length = ((4097 + granularity - 1) / granularity) * granularity,
      .minimum_alignment = live.allocation.minimum_alignment,
      .accesses = &device_access,
  };
  ASSERT_LE(create.byte_length, live.allocation.maximum_byte_length);
  ASSERT_EQ(api_->memory_create(system_scope, &create, &memory_, nullptr),
            AMDF_STATUS_OK);
  uint64_t address = 0;
  ASSERT_EQ(api_->memory_query_address(memory_, 0, AMDF_MEMORY_ADDRESS_XDNA_DMA,
                                       &address),
            AMDF_STATUS_OK);
  const auto& envelope = live_access.device_address;
  EXPECT_GE(address, envelope.minimum_address);
  ASSERT_LE(address, envelope.maximum_address);
  EXPECT_LE(create.byte_length - 1, envelope.maximum_address - address);
  ASSERT_GT(envelope.minimum_alignment, 0u);
  EXPECT_EQ(address % envelope.minimum_alignment, 0u);

  const auto& host = live.host_mapping;
  ASSERT_GT(host.byte_length_granularity, 0u);
  amdf_memory_map_info_t map = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO,
      .structure_size = sizeof(map),
      .flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE,
  };
  ASSERT_EQ(map.flags & host.supported_access, map.flags);
  map.byte_length = (create.byte_length / host.byte_length_granularity) *
                    host.byte_length_granularity;
  ASSERT_GT(map.byte_length, 0u);
  ASSERT_LE(map.byte_length, host.maximum_byte_length);
  ASSERT_EQ(api_->memory_map(memory_, &map, &mapping_), AMDF_STATUS_OK);
  amdf_host_mapping_info_t mapping = {
      .type = AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO,
      .structure_size = sizeof(mapping),
  };
  ASSERT_EQ(api_->host_mapping_query_info(mapping_, &mapping), AMDF_STATUS_OK);
  ASSERT_EQ(mapping.byte_length, map.byte_length);
  auto* bytes = static_cast<uint8_t*>(mapping.pointer);
  ASSERT_NE(bytes, nullptr);
  std::memset(bytes, 0xA5, mapping.byte_length);
  for (uint64_t i = 0; i < mapping.byte_length; ++i) {
    ASSERT_EQ(bytes[i], 0xA5);
  }
}

TEST_F(XdnaEndpointTest, RejectsGpuEndpointWithoutMutation) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_GPU, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no GPU endpoint present";
  }

  amdf_xdna_endpoint_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
      .structure_size = sizeof(info),
      .architecture = UINT32_MAX,
  };
  const amdf_status_t status = xdna_api_->endpoint_query_info(endpoint_, &info);

  EXPECT_EQ(amdf_status_domain(status), AMDF_STATUS_DOMAIN_API);
  EXPECT_EQ(amdf_status_code(status), AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(info.architecture, UINT32_MAX);

  const auto create_info = MakeDeviceCreateInfo();
  auto* const sentinel = reinterpret_cast<amdf_device_t*>(uintptr_t{1});
  amdf_device_t* device = sentinel;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->device_create(endpoint_, &create_info, &device)),
            AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(device, sentinel);
}

TEST_F(XdnaEndpointTest, ValidatesDeviceCreationArgumentsWithoutNativeWork) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }

  amdf_xdna_device_create_info_t create_info = MakeDeviceCreateInfo();
  amdf_device_t* output = reinterpret_cast<amdf_device_t*>(uintptr_t{1});
  EXPECT_EQ(amdf_status_code(
                xdna_api_->device_create(nullptr, &create_info, &output)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(output), uintptr_t{1});
  EXPECT_EQ(
      amdf_status_code(xdna_api_->device_create(endpoint_, nullptr, &output)),
      AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(output), uintptr_t{1});
  EXPECT_EQ(amdf_status_code(
                xdna_api_->device_create(endpoint_, &create_info, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);

  create_info.type = AMDF_STRUCTURE_TYPE_NONE;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->device_create(endpoint_, &create_info, &output)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(output), uintptr_t{1});
}

TEST_F(XdnaEndpointTest, ValidatesContextCreationWithoutPublishingOnFailure) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }
  const amdf_status_t device_status =
      GetCtsDeviceCache().GetXdnaDevice(endpoint_, &device_);
  if (amdf_status_domain(device_status) == AMDF_STATUS_DOMAIN_API &&
      amdf_status_code(device_status) == AMDF_STATUS_CODE_UNSUPPORTED) {
    GTEST_SKIP() << "XDNA device materialization is unavailable";
  }
  ASSERT_TRUE(amdf_status_is_ok(device_status));

  amdf_xdna_context_create_info_t create_info = MakeContextCreateInfo();
  auto* const sentinel = reinterpret_cast<amdf_xdna_context_t*>(uintptr_t{1});
  amdf_xdna_context_t* output = sentinel;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_create(nullptr, &create_info, &output)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);
  EXPECT_EQ(
      amdf_status_code(xdna_api_->context_create(device_, nullptr, &output)),
      AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_create(device_, &create_info, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);

  create_info.type = AMDF_STRUCTURE_TYPE_NONE;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_create(device_, &create_info, &output)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  create_info = MakeContextCreateInfo();
  create_info.acceptable_scheduling_modes = 0;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_create(device_, &create_info, &output)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);

  create_info = MakeContextCreateInfo();
  create_info.acceptable_scheduling_modes = UINT32_MAX;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_create(device_, &create_info, &output)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(output, sentinel);
}

TEST_F(XdnaEndpointTest, MaterializesDeviceAndProgramIndependentContext) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }
  amdf_xdna_endpoint_info_t endpoint_info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
      .structure_size = sizeof(endpoint_info),
  };
  ASSERT_TRUE(amdf_status_is_ok(
      xdna_api_->endpoint_query_info(endpoint_, &endpoint_info)));
  const amdf_status_t create_status =
      GetCtsDeviceCache().GetXdnaDevice(endpoint_, &device_);
  if (amdf_status_domain(create_status) == AMDF_STATUS_DOMAIN_API &&
      amdf_status_code(create_status) == AMDF_STATUS_CODE_UNSUPPORTED) {
    GTEST_SKIP() << "XDNA device materialization is unavailable";
  }
  ASSERT_TRUE(amdf_status_is_ok(create_status))
      << "domain=" << amdf_status_domain(create_status)
      << " code=" << amdf_status_code(create_status);
  ASSERT_NE(device_, nullptr);

  amdf_xdna_device_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
      .structure_size = sizeof(info),
  };
  ASSERT_TRUE(amdf_status_is_ok(xdna_api_->device_query_info(device_, &info)));
  EXPECT_NE(info.id.words[0] | info.id.words[1], 0u);
  EXPECT_EQ(info.reset_epoch, 1u);
  EXPECT_GT(info.array.column_count, 0u);
  EXPECT_GT(info.array.row_count, 0u);
  EXPECT_GT(info.array.column_stride, 0u);
  EXPECT_GT(info.context.minimum_column_count, 0u);
  EXPECT_LE(info.context.minimum_column_count,
            info.context.maximum_column_count);
  EXPECT_LE(info.context.maximum_column_count, info.array.column_count);
  EXPECT_GT(info.context.column_count_granularity, 0u);
  if (info.instruction.format.format == AMDF_XDNA_BINARY_FORMAT_UNKNOWN) {
    EXPECT_EQ(info.instruction.maximum_byte_length, 0u);
    EXPECT_EQ(info.instruction.format.version, 0u);
    EXPECT_EQ(info.instruction.features, 0u);
  } else {
    EXPECT_GT(info.instruction.maximum_byte_length, 0u);
    EXPECT_GT(info.instruction.address_alignment, 0u);
    EXPECT_GT(info.instruction.byte_length_granularity, 0u);
  }

  // A client compiled with the original layout can place its next object
  // immediately after the format. The size in the header is its write bound.
  amdf_xdna_device_info_t prefix_info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
      .structure_size = offsetof(amdf_xdna_device_info_t, instruction.features),
  };
  prefix_info.instruction.features = UINT32_MAX;
  ASSERT_EQ(xdna_api_->device_query_info(device_, &prefix_info),
            AMDF_STATUS_OK);
  EXPECT_EQ(prefix_info.instruction.features, UINT32_MAX);
  EXPECT_EQ(prefix_info.structure_size,
            offsetof(amdf_xdna_device_info_t, instruction.features));
  EXPECT_EQ(prefix_info.instruction.format.format,
            info.instruction.format.format);

  amdf_xdna_device_info_t second_info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO,
      .structure_size = sizeof(second_info),
  };
  ASSERT_TRUE(
      amdf_status_is_ok(xdna_api_->device_query_info(device_, &second_info)));
  EXPECT_EQ(std::memcmp(&info, &second_info, sizeof(info)), 0);

  amdf_xdna_endpoint_info_t repeated_endpoint_info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_ENDPOINT_INFO,
      .structure_size = sizeof(repeated_endpoint_info),
  };
  ASSERT_TRUE(amdf_status_is_ok(
      xdna_api_->endpoint_query_info(endpoint_, &repeated_endpoint_info)));
  EXPECT_EQ(std::memcmp(&endpoint_info, &repeated_endpoint_info,
                        sizeof(endpoint_info)),
            0);

  const amdf_xdna_context_create_info_t context_create_info =
      MakeContextCreateInfo();
  if ((info.context.scheduling_modes &
       context_create_info.acceptable_scheduling_modes) == 0) {
    auto* const sentinel = reinterpret_cast<amdf_xdna_context_t*>(uintptr_t{1});
    amdf_xdna_context_t* output = sentinel;
    EXPECT_EQ(amdf_status_code(xdna_api_->context_create(
                  device_, &context_create_info, &output)),
              AMDF_STATUS_CODE_UNSUPPORTED);
    EXPECT_EQ(output, sentinel);
    return;
  }
  const amdf_xdna_context_create_info_t invalid_context_create_info =
      MakeContextCreateInfo(0);
  auto* const sentinel = reinterpret_cast<amdf_xdna_context_t*>(uintptr_t{1});
  amdf_xdna_context_t* output = sentinel;
  EXPECT_EQ(amdf_status_code(xdna_api_->context_create(
                device_, &invalid_context_create_info, &output)),
            AMDF_STATUS_CODE_OUT_OF_RANGE);
  EXPECT_EQ(output, sentinel);
  ASSERT_TRUE(amdf_status_is_ok(
      xdna_api_->context_create(device_, &context_create_info, &context_)));
  amdf_xdna_context_info_t context_info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_INFO,
      .structure_size = sizeof(context_info),
  };
  ASSERT_TRUE(amdf_status_is_ok(
      xdna_api_->context_query_info(context_, &context_info)));
  EXPECT_NE(context_info.id.words[0] | context_info.id.words[1], 0u);
  EXPECT_TRUE(amdf_device_id_is_equal(&context_info.device_id, &info.id));
  EXPECT_EQ(context_info.reset_epoch, info.reset_epoch);
  EXPECT_EQ(context_info.scheduling_mode,
            AMDF_XDNA_SCHEDULING_MODE_TIME_SLICED);
  EXPECT_EQ(context_info.logical_column_count,
            context_create_info.logical_column_count);
  EXPECT_EQ(context_info.row_count, info.array.row_count);

  amdf_xdna_context_placement_info_t placement = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_PLACEMENT_INFO,
      .structure_size = sizeof(placement),
      .column_origin = UINT32_MAX,
      .column_count = UINT32_MAX,
  };
  const amdf_xdna_context_placement_info_t original_placement = placement;
  const amdf_status_t placement_status =
      xdna_api_->context_query_placement_info(context_, &placement);
  if (info.placement_modes & AMDF_XDNA_PLACEMENT_MODE_FIXED_FULL_ARRAY) {
    ASSERT_TRUE(amdf_status_is_ok(placement_status));
    EXPECT_EQ(placement.column_origin, info.array.column_origin);
    EXPECT_EQ(placement.column_count, info.array.column_count);
    EXPECT_GE(placement.column_count, context_info.logical_column_count);
    amdf_xdna_context_placement_info_t repeated_placement = original_placement;
    ASSERT_TRUE(amdf_status_is_ok(xdna_api_->context_query_placement_info(
        context_, &repeated_placement)));
    EXPECT_EQ(std::memcmp(&placement, &repeated_placement, sizeof(placement)),
              0);
  } else {
    EXPECT_EQ(amdf_status_code(placement_status), AMDF_STATUS_CODE_UNSUPPORTED);
    EXPECT_EQ(std::memcmp(&placement, &original_placement, sizeof(placement)),
              0);
  }

  // An explicit request must obey the effective native contract. Creating a
  // sibling also checks that fixed backing does not promise exclusive
  // ownership.
  amdf_xdna_context_create_info_t fixed_create_info = MakeContextCreateInfo();
  fixed_create_info.physical_column_origin = info.array.column_origin;
  if (info.placement_modes & AMDF_XDNA_PLACEMENT_MODE_FIXED_FULL_ARRAY) {
    amdf_xdna_context_t* fixed_context = nullptr;
    ASSERT_TRUE(amdf_status_is_ok(xdna_api_->context_create(
        device_, &fixed_create_info, &fixed_context)));
    amdf_xdna_context_placement_info_t fixed_placement = original_placement;
    EXPECT_TRUE(amdf_status_is_ok(xdna_api_->context_query_placement_info(
        fixed_context, &fixed_placement)));
    EXPECT_EQ(fixed_placement.column_origin, info.array.column_origin);
    EXPECT_EQ(fixed_placement.column_count, info.array.column_count);
    EXPECT_TRUE(amdf_status_is_ok(xdna_api_->context_destroy(fixed_context)));
  } else {
    auto* const sentinel = reinterpret_cast<amdf_xdna_context_t*>(uintptr_t{1});
    amdf_xdna_context_t* output = sentinel;
    EXPECT_EQ(amdf_status_code(xdna_api_->context_create(
                  device_, &fixed_create_info, &output)),
              AMDF_STATUS_CODE_UNSUPPORTED);
    EXPECT_EQ(output, sentinel);
  }
  if (info.array.column_count > 1) {
    fixed_create_info.physical_column_origin = info.array.column_origin + 1;
    auto* const sentinel = reinterpret_cast<amdf_xdna_context_t*>(uintptr_t{1});
    amdf_xdna_context_t* output = sentinel;
    EXPECT_EQ(amdf_status_code(xdna_api_->context_create(
                  device_, &fixed_create_info, &output)),
              AMDF_STATUS_CODE_UNSUPPORTED);
    EXPECT_EQ(output, sentinel);
  }

  EXPECT_EQ(amdf_status_code(api_->endpoint_close(endpoint_)),
            AMDF_STATUS_CODE_BUSY);
}

TEST_F(XdnaEndpointTest, RejectsMalformedDeviceInfoWithoutMutation) {
  bool engine_found = false;
  ASSERT_EQ(OpenEngine(AMDF_ENGINE_KIND_XDNA, &engine_found), AMDF_STATUS_OK);
  if (!engine_found) {
    GTEST_SKIP() << "no qualified XDNA endpoint present";
  }
  const amdf_status_t create_status =
      GetCtsDeviceCache().GetXdnaDevice(endpoint_, &device_);
  if (amdf_status_domain(create_status) == AMDF_STATUS_DOMAIN_API &&
      amdf_status_code(create_status) == AMDF_STATUS_CODE_UNSUPPORTED) {
    GTEST_SKIP() << "XDNA device materialization is unavailable";
  }
  ASSERT_TRUE(amdf_status_is_ok(create_status))
      << "domain=" << amdf_status_domain(create_status)
      << " code=" << amdf_status_code(create_status);

  EXPECT_EQ(amdf_status_code(xdna_api_->device_query_info(device_, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(amdf_status_code(xdna_api_->device_query_info(nullptr, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);

  amdf_xdna_device_info_t info = {
      .structure_size = sizeof(info),
      .reset_epoch = UINT64_MAX,
  };
  EXPECT_EQ(amdf_status_code(xdna_api_->device_query_info(device_, &info)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(info.reset_epoch, UINT64_MAX);

  info.type = AMDF_STRUCTURE_TYPE_XDNA_DEVICE_INFO;
  info.next = &info;
  EXPECT_EQ(amdf_status_code(xdna_api_->device_query_info(device_, &info)),
            AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(info.reset_epoch, UINT64_MAX);
}

using XdnaFirmwareTraceTest = XdnaDeviceFixture;

TEST_F(XdnaFirmwareTraceTest, QueriesNativeTimerUnits) {
  amdf_observation_clock_info_t info = {};
  const auto status = xdna_api_->device_query_timer_clock_info(device_, &info);
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    GTEST_SKIP() << "native driver supplies no timer operating rate";
  }
  ASSERT_EQ(status, AMDF_STATUS_OK);
  EXPECT_GT(info.frequency_hz, 0u);
  EXPECT_EQ(info.counter_bit_count, 64u);
  EXPECT_EQ(info.reserved, 0u);
  RecordProperty("timer_frequency_hz", std::to_string(info.frequency_hz));
}

TEST_F(XdnaFirmwareTraceTest, RejectsMissingClockQueryArguments) {
  amdf_observation_clock_info_t info = {1234, 56, 99};
  const auto original = info;
  EXPECT_EQ(xdna_api_->device_query_timer_clock_info(nullptr, &info),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(std::memcmp(&info, &original, sizeof(info)), 0);
  EXPECT_EQ(xdna_api_->device_query_timer_clock_info(device_, nullptr),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
}

TEST_F(XdnaFirmwareTraceTest, ValidatesCallerStorageWithoutChangingRecorder) {
  amdf_xdna_firmware_trace_info_t info = {
      .structure_size = sizeof(info),
      .enabled = UINT32_MAX,
  };
  EXPECT_EQ(xdna_api_->device_query_firmware_trace_info(device_, &info),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(info.enabled, UINT32_MAX);
  info.type = AMDF_STRUCTURE_TYPE_XDNA_FIRMWARE_TRACE_INFO;
  info.next = &info;
  EXPECT_EQ(xdna_api_->device_query_firmware_trace_info(device_, &info),
            amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
  EXPECT_EQ(info.enabled, UINT32_MAX);
  EXPECT_EQ(xdna_api_->device_configure_firmware_trace(device_, 2, 5),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(xdna_api_->device_configure_firmware_trace(device_, 1, 0),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));

  std::array<uint64_t, 32> storage = {};
  amdf_observation_read_result_t result = {.next_position = UINT64_MAX};
  const auto original = result;
  EXPECT_EQ(xdna_api_->device_read_firmware_trace(
                device_, AMDF_XDNA_FIRMWARE_TRACE_FORMAT_2_0, 1, storage.data(),
                sizeof(storage), &result),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(xdna_api_->device_read_firmware_trace(
                device_, AMDF_XDNA_FIRMWARE_TRACE_FORMAT_2_0, 0,
                reinterpret_cast<uint8_t*>(storage.data()) + 1,
                sizeof(storage) - 1, &result),
            amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT));
  EXPECT_EQ(
      xdna_api_->device_read_firmware_trace(
          device_, UINT32_MAX, 0, storage.data(), sizeof(storage), &result),
      amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED));
  EXPECT_EQ(std::memcmp(&result, &original, sizeof(result)), 0);
}

using XdnaContextTest = XdnaContextFixture;

TEST_F(XdnaContextTest, QueriesCurrentFirmwareTraceIdentity) {
  amdf_xdna_context_firmware_trace_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_FIRMWARE_TRACE_INFO,
      .structure_size = sizeof(info),
      .firmware_context_id = 1234,
      .reserved = UINT32_MAX,
  };
  const auto original = info;
  const auto status =
      xdna_api_->context_query_firmware_trace_info(context_, &info);
  if (status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
    EXPECT_EQ(std::memcmp(&info, &original, sizeof(info)), 0);
    GTEST_SKIP() << "native context-to-firmware identity query is unavailable";
  }
  ASSERT_EQ(status, AMDF_STATUS_OK);
  EXPECT_EQ(info.type, AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_FIRMWARE_TRACE_INFO);
  EXPECT_EQ(info.structure_size, sizeof(info));
  EXPECT_EQ(info.next, nullptr);
  EXPECT_EQ(info.reserved, 0u);
  RecordProperty("firmware_context_id",
                 std::to_string(info.firmware_context_id));
}

TEST_F(XdnaContextTest, ValidatesFirmwareTraceInfoWithoutChangingOutput) {
  amdf_xdna_context_firmware_trace_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_FIRMWARE_TRACE_INFO,
      .structure_size = sizeof(info),
      .firmware_context_id = 1234,
      .reserved = UINT32_MAX,
  };
  const auto original = info;
  const auto invalid = amdf_make_api_status(AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(xdna_api_->context_query_firmware_trace_info(nullptr, &info),
            invalid);
  EXPECT_EQ(std::memcmp(&info, &original, sizeof(info)), 0);
  EXPECT_EQ(xdna_api_->context_query_firmware_trace_info(context_, nullptr),
            invalid);
  for (uint32_t failure = 0; failure < 3; ++failure) {
    SCOPED_TRACE(failure);
    info = original;
    if (failure == 0) {
      info.type = AMDF_STRUCTURE_TYPE_NONE;
    } else if (failure == 1) {
      info.structure_size = sizeof(info) - 1;
    } else {
      info.next = &info;
    }
    const auto before = info;
    EXPECT_EQ(xdna_api_->context_query_firmware_trace_info(context_, &info),
              failure == 2 ? amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)
                           : invalid);
    EXPECT_EQ(std::memcmp(&info, &before, sizeof(info)), 0);
  }
}

TEST_F(XdnaContextTest, RejectsMalformedContextInfoWithoutMutation) {
  EXPECT_EQ(amdf_status_code(xdna_api_->context_query_info(context_, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_query_placement_info(context_, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_query_placement_info(nullptr, nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);

  amdf_xdna_context_placement_info_t placement = {
      .structure_size = sizeof(placement),
      .column_count = UINT32_MAX,
  };
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_query_placement_info(context_, &placement)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(placement.column_count, UINT32_MAX);
  placement.type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_PLACEMENT_INFO;
  placement.next = &placement;
  EXPECT_EQ(amdf_status_code(
                xdna_api_->context_query_placement_info(context_, &placement)),
            AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(placement.column_count, UINT32_MAX);

  amdf_xdna_context_info_t info = {
      .structure_size = sizeof(info),
      .reset_epoch = UINT64_MAX,
  };
  EXPECT_EQ(amdf_status_code(xdna_api_->context_query_info(context_, &info)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
  EXPECT_EQ(info.reset_epoch, UINT64_MAX);

  info.type = AMDF_STRUCTURE_TYPE_XDNA_CONTEXT_INFO;
  info.next = &info;
  EXPECT_EQ(amdf_status_code(xdna_api_->context_query_info(context_, &info)),
            AMDF_STATUS_CODE_UNSUPPORTED);
  EXPECT_EQ(info.reset_epoch, UINT64_MAX);
}

TEST_F(XdnaEndpointTest, ValidatesDeviceDestructionArguments) {
  EXPECT_EQ(amdf_status_code(api_->device_destroy(nullptr)),
            AMDF_STATUS_CODE_INVALID_ARGUMENT);
}

}  // namespace
