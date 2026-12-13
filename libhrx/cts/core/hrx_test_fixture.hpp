// Copyright 2026 The HRX Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef HRX_CTS_TEST_FIXTURE_HPP
#define HRX_CTS_TEST_FIXTURE_HPP

#include <catch2/catch_test_macros.hpp>
#include <string>
#include <vector>

#include "hrx_loader.hpp"

// Global test device (set by main.cpp).
extern hrx_device_t g_test_device;
extern hrx_accelerator_type_t g_test_device_type;
extern std::string g_test_hip_library_path;

// Reports and consumes a failed status, marking the process unsuccessful even
// when no Catch assertion can run. Safe during fixture destruction.
void ReportHrxTestFailure(const char* context, hrx_status_t status) noexcept;

// Runtime event sink for both harness-owned and explicitly constructed groups.
// Error events remain process failures even during final device destruction.
void ReportHrxDeviceEvent(void* user_data,
                          const hrx_device_event_t* event) noexcept;

// Convenience: check hrx_status_t in tests.
#define REQUIRE_OK(expr)               \
  do {                                 \
    hrx_status_t _s = (expr);          \
    if (!hrx_status_is_ok(_s)) {       \
      ReportHrxTestFailure(#expr, _s); \
      REQUIRE(false);                  \
    }                                  \
  } while (0)

// Selects a provisioned queue with the operations required by a CTS scenario.
// Selection belongs to the caller; the runtime never substitutes another queue.
inline hrx_queue_t FindProvisionedQueue(hrx_device_t device,
                                        hrx_queue_role_flags_t roles) {
  for (uint32_t i = 0; i < hrx().device_queue_family_count(device); ++i) {
    hrx_queue_family_info_t info;
    hrx_status_t status = hrx().device_query_queue_family(device, i, &info);
    if (!hrx_status_is_ok(status)) {
      ReportHrxTestFailure("query queue family", status);
      FAIL("cannot query provisioned queues");
    }
    if ((info.roles & roles) == roles && info.provisioned_queue_count) {
      return hrx().device_get_queue(device, i, 0);
    }
  }
  FAIL("no provisioned queue supports the required operations");
  return nullptr;
}

// CTS binaries reuse one device across independently ordered test cases. An
// earlier case may release its final dynamic queue immediately before the next
// case requires one. Wait only for that already-released generation; capacity
// still owned by a live caller remains exact resource exhaustion.
inline hrx_status_t AcquireQueueWaitingForRetirement(
    hrx_device_t device, uint32_t family_ordinal,
    const hrx_queue_params_t* params, hrx_queue_t* out_queue) {
  return hrx().queue_acquire_with_flags(
      device, family_ordinal, params,
      HRX_QUEUE_ACQUIRE_FLAG_WAIT_FOR_RETIRING_CAPACITY, out_queue);
}

class HrxTestFixture {
 protected:
  // Borrowed device owned by the CTS process until group release.
  hrx_device_t device_ = g_test_device;
  // Explicit execution queue used for uploads, readbacks, and transfer tests.
  hrx_queue_t transfer_queue_ =
      FindProvisionedQueue(device_, HRX_QUEUE_ROLE_TRANSFER);

  ~HrxTestFixture() {
    hrx().mem_pool_release(host_visible_source_);
    hrx().mem_pool_release(execution_source_);
  }

  // Exact source for buffers accessed only through the device's queue
  // families. Placement remains automatic; no host mapping contract is added.
  hrx_mem_pool_t execution_source() {
    if (!execution_source_) {
      REQUIRE_OK(
          CreateMemorySource(MemorySourceKind::kExecution, &execution_source_));
    }
    return execution_source_;
  }

  // Exact coherent source for buffers mapped by the test host and accessed by
  // any queue family on the selected device.
  hrx_mem_pool_t host_visible_source() {
    if (!host_visible_source_) {
      REQUIRE_OK(CreateMemorySource(MemorySourceKind::kHostVisible,
                                    &host_visible_source_));
    }
    return host_visible_source_;
  }

  bool is_gpu() const { return g_test_device_type == HRX_ACCELERATOR_GPU; }
  bool is_cpu() const { return g_test_device_type == HRX_ACCELERATOR_CPU; }

 private:
  enum class MemorySourceKind { kExecution, kHostVisible };

  hrx_status_t CreateMemorySource(MemorySourceKind kind,
                                  hrx_mem_pool_t* out_source) {
    const bool host_visible = kind == MemorySourceKind::kHostVisible;
    std::vector<hrx_pool_family_access_t> families;
    const size_t family_count = hrx().device_queue_family_count(device_);
    families.reserve(family_count);
    for (size_t i = 0; i < family_count; ++i) {
      hrx_queue_family_info_t info;
      hrx_status_t status = hrx().device_query_queue_family(
          device_, static_cast<uint32_t>(i), &info);
      if (!hrx_status_is_ok(status)) {
        return status;
      }
      hrx_buffer_usage_t usage = HRX_BUFFER_USAGE_NONE;
      if (info.roles & HRX_QUEUE_ROLE_TRANSFER) {
        usage |= HRX_BUFFER_USAGE_TRANSFER;
      }
      if (info.roles & HRX_QUEUE_ROLE_DISPATCH) {
        usage |= HRX_BUFFER_USAGE_DISPATCH;
      }
      families.push_back({
          .device = device_,
          .family_ordinal = static_cast<uint32_t>(i),
          .usage = usage,
          .requirements =
              host_visible ? HRX_POOL_ACCESS_REQUIRE_COHERENT_WITH_HOST : 0u,
      });
    }
    const hrx_pool_scope_t scope = {
        .family_count = families.size(),
        .families = families.data(),
        .host = host_visible
                    ? hrx_pool_host_access_t{
                          .access = HRX_MEMORY_ACCESS_ALL,
                          .modes = HRX_MAPPING_MODE_SCOPED |
                                   HRX_MAPPING_MODE_PERSISTENT,
                      }
                    : hrx_pool_host_access_t{},
    };
    const hrx_slab_pool_options_t options = {
        .trace_name =
            host_visible ? "cts-host-visible-source" : "cts-execution-source",
    };
    return hrx().slab_pool_create(hrx().device_get_device_group(device_), scope,
                                  &options, out_source);
  }

  // Lazily created because many CTS cases need no allocation source.
  hrx_mem_pool_t execution_source_ = nullptr;
  // Lazily created because host mapping is not a universal test requirement.
  hrx_mem_pool_t host_visible_source_ = nullptr;
};

#endif  // HRX_CTS_TEST_FIXTURE_HPP
