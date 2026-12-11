// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>

#include "hrx_test_fixture.hpp"

TEST_CASE_METHOD(HrxTestFixture, "Device has a name", "[device]") {
  char name[128] = {0};
  REQUIRE_OK(hrx().device_get_property(device_, HRX_DEVICE_PROPERTY_NAME, name,
                                       sizeof(name)));
  REQUIRE(strlen(name) > 0);
}

TEST_CASE_METHOD(HrxTestFixture, "Device has an architecture", "[device]") {
  char arch[64] = {0};
  REQUIRE_OK(hrx().device_get_property(
      device_, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
  REQUIRE(strlen(arch) > 0);
}

TEST_CASE_METHOD(HrxTestFixture,
                 "GPU device architecture is a compiler target ISA",
                 "[device][gpu]") {
  if (!is_gpu()) {
    SKIP("GPU architecture query is only validated on GPU devices");
  }

  char arch[64] = {0};
  REQUIRE_OK(hrx().device_get_property(
      device_, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
  REQUIRE(strncmp(arch, "gfx", 3) == 0);
}

TEST_CASE_METHOD(HrxTestFixture, "GPU device reports total memory",
                 "[device][gpu]") {
  if (!is_gpu()) {
    SKIP("GPU total memory is only validated on GPU devices");
  }

  uint64_t total_memory = 0;
  REQUIRE_OK(hrx().device_get_property(device_,
                                       HRX_DEVICE_PROPERTY_TOTAL_MEMORY,
                                       &total_memory, sizeof(total_memory)));
  REQUIRE(total_memory > 0);
}

TEST_CASE_METHOD(HrxTestFixture, "Device reports its default subgroup size",
                 "[device]") {
  uint32_t subgroup_size = 0;
  REQUIRE_OK(hrx().device_get_property(device_, HRX_DEVICE_PROPERTY_WARP_SIZE,
                                       &subgroup_size, sizeof(subgroup_size)));
  if (is_gpu()) {
    REQUIRE((subgroup_size == 32 || subgroup_size == 64));
  } else {
    REQUIRE(subgroup_size == 1);
  }
}

TEST_CASE_METHOD(HrxTestFixture,
                 "Device reports available workgroup-local memory",
                 "[device]") {
  uint32_t local_memory_size = UINT32_MAX;
  hrx_status_t status =
      hrx().device_get_property(device_, HRX_DEVICE_PROPERTY_MAX_SHARED_MEMORY,
                                &local_memory_size, sizeof(local_memory_size));
  if (is_gpu()) {
    REQUIRE_OK(status);
    REQUIRE(local_memory_size > 0);
  } else {
    REQUIRE(hrx().status_code(status) == HRX_STATUS_UNAVAILABLE);
    hrx().status_ignore(status);
    REQUIRE(local_memory_size == UINT32_MAX);
  }
}

TEST_CASE_METHOD(HrxTestFixture,
                 "Device property failures preserve their output", "[device]") {
  uint32_t value = 0xA5A5A5A5u;
  hrx_status_t status = hrx().device_get_property(
      device_, HRX_DEVICE_PROPERTY_WARP_SIZE, &value, sizeof(value) - 1);
  REQUIRE(hrx().status_code(status) == HRX_STATUS_OUT_OF_RANGE);
  hrx().status_ignore(status);
  REQUIRE(value == 0xA5A5A5A5u);

  for (hrx_device_property_t property :
       {HRX_DEVICE_PROPERTY_CLOCK_RATE, HRX_DEVICE_PROPERTY_PCI_BUS_ID}) {
    status =
        hrx().device_get_property(device_, property, &value, sizeof(value));
    REQUIRE(hrx().status_code(status) == HRX_STATUS_UNIMPLEMENTED);
    hrx().status_ignore(status);
    REQUIRE(value == 0xA5A5A5A5u);
  }
}

TEST_CASE_METHOD(HrxTestFixture, "Device get_type matches accelerator",
                 "[device]") {
  hrx_accelerator_type_t type;
  REQUIRE_OK(hrx().device_get_type(device_, &type));
  REQUIRE(type == g_test_device_type);
}

TEST_CASE_METHOD(HrxTestFixture, "Invalid device property returns error",
                 "[device]") {
  uint32_t value = 0xA5A5A5A5u;
  hrx_status_t status = hrx().device_get_property(
      device_, (hrx_device_property_t)999, &value, sizeof(value));
  REQUIRE(hrx().status_code(status) == HRX_STATUS_INVALID_ARGUMENT);
  hrx().status_ignore(status);
  REQUIRE(value == 0xA5A5A5A5u);
}
