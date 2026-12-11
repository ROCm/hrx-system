// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "binding/hip/api.h"
#include "binding/hip/hip_dso_test_util.h"
#include "hip_device_attribute_validation_test_shim.h"
#include "iree/testing/gtest.h"

namespace {

constexpr int kOutputSentinel = 0x5a5a5a5a;

void ReportProgress(const char* phase) {
  std::fprintf(stderr, "[hip-device-attribute-test] progress phase=%s\n",
               phase);
  std::fflush(stderr);
}

using HipInitFn = hipError_t (*)(unsigned int flags);
using HipHalDeinitFn = hipError_t (*)(void);
using HipGetDeviceFn = hipError_t (*)(int* device);
using HipSetDeviceFn = hipError_t (*)(int device);
using HipGetDeviceCountFn = hipError_t (*)(int* count);
using HipGetDevicePropertiesFn = hipError_t (*)(hipDeviceProp_t* properties,
                                                int device);
using HipDeviceGetAttributeFn = hipError_t (*)(int* value,
                                               hipDeviceAttribute_t attribute,
                                               int device);
using HipGetLastErrorFn = hipError_t (*)(void);
using HipExtGetLastErrorFn = hipError_t (*)(void);
using HipPeekAtLastErrorFn = hipError_t (*)(void);

static_assert(hipDeviceAttributeHandleTypeFabricSupported == 95);

// Owns the RTLD_LOCAL handle and exact public entry points exercised by this
// test.
struct HipRuntimeApi {
  // Initializes the loaded HIP runtime instance.
  HipInitFn init = nullptr;
  // Deinitializes the loaded HRX runtime instance before unloading its DSO.
  HipHalDeinitFn hal_deinit = nullptr;
  // Reports the calling thread's current device.
  HipGetDeviceFn get_device = nullptr;
  // Selects the calling thread's current device.
  HipSetDeviceFn set_device = nullptr;
  // Reports every device visible to the loaded runtime instance.
  HipGetDeviceCountFn get_device_count = nullptr;
  // Reports the aggregate properties of one visible device.
  HipGetDevicePropertiesFn get_device_properties = nullptr;
  // Reports one public device attribute for one visible device.
  HipDeviceGetAttributeFn device_get_attribute = nullptr;
  // Returns and clears the calling thread's last HIP error.
  HipGetLastErrorFn get_last_error = nullptr;
  // Returns and clears the calling thread's most recent HIP call result.
  HipExtGetLastErrorFn ext_get_last_error = nullptr;
  // Returns without clearing the calling thread's last HIP error.
  HipPeekAtLastErrorFn peek_at_last_error = nullptr;
};

class HipDeviceAttributeValidationApiTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!dso_.is_open()) {
      ReportProgress("dso-open");
      ASSERT_TRUE(dso_.Open()) << dso_.error();
      ReportProgress("symbol-resolve");
      api_.init = dso_.Resolve<HipInitFn>("hipInit");
      api_.hal_deinit = dso_.Resolve<HipHalDeinitFn>("hipHALDeinit");
      api_.get_device = dso_.Resolve<HipGetDeviceFn>("hipGetDevice");
      api_.set_device = dso_.Resolve<HipSetDeviceFn>("hipSetDevice");
      api_.get_device_count =
          dso_.Resolve<HipGetDeviceCountFn>("hipGetDeviceCount");
      api_.get_device_properties =
          dso_.Resolve<HipGetDevicePropertiesFn>("hipGetDevicePropertiesR0600");
      api_.device_get_attribute =
          dso_.Resolve<HipDeviceGetAttributeFn>("hipDeviceGetAttribute");
      api_.get_last_error = dso_.Resolve<HipGetLastErrorFn>("hipGetLastError");
      api_.ext_get_last_error =
          dso_.Resolve<HipExtGetLastErrorFn>("hipExtGetLastError");
      api_.peek_at_last_error =
          dso_.Resolve<HipPeekAtLastErrorFn>("hipPeekAtLastError");
      ASSERT_TRUE(dso_.error().empty()) << dso_.error();
    }

    ASSERT_NE(nullptr, api_.init);
    ASSERT_NE(nullptr, api_.hal_deinit);
    ASSERT_NE(nullptr, api_.get_device);
    ASSERT_NE(nullptr, api_.set_device);
    ASSERT_NE(nullptr, api_.get_device_count);
    ASSERT_NE(nullptr, api_.get_device_properties);
    ASSERT_NE(nullptr, api_.device_get_attribute);
    ASSERT_NE(nullptr, api_.get_last_error);
    ASSERT_NE(nullptr, api_.ext_get_last_error);
    ASSERT_NE(nullptr, api_.peek_at_last_error);

    ReportProgress("hip-init");
    ASSERT_EQ(hipSuccess, api_.init(/*flags=*/0));
    ReportProgress("device-count");
    ASSERT_EQ(hipSuccess, api_.get_device_count(&device_count_));
    ASSERT_GT(device_count_, 0);

    current_device_ = device_count_ - 1;
    ReportProgress("clear-error");
    ASSERT_EQ(hipSuccess, api_.get_last_error());
    ReportProgress("set-device");
    ASSERT_EQ(hipSuccess, api_.set_device(current_device_));
    ReportProgress("get-device");
    ExpectCurrentDevice();
    ReportProgress("peek-error");
    ASSERT_EQ(hipSuccess, api_.peek_at_last_error());
    ReportProgress("setup-complete");
  }

  static void TearDownTestSuite() {
    if (!dso_.is_open()) {
      return;
    }
    ASSERT_NE(nullptr, api_.hal_deinit);
    ReportProgress("hal-deinit");
    EXPECT_EQ(hipSuccess, api_.hal_deinit());
    api_ = {};
    ReportProgress("dso-close");
    EXPECT_TRUE(dso_.Close()) << dso_.error();
    ReportProgress("suite-complete");
  }

  void ExpectCurrentDevice() {
    int actual_device = -1;
    ASSERT_EQ(hipSuccess, api_.get_device(&actual_device));
    EXPECT_EQ(current_device_, actual_device);
  }

  hipError_t GetDeviceAttribute(int* value, int attribute, int device) {
    return hrx_test_hip_device_get_attribute(api_.device_get_attribute, value,
                                             attribute, device);
  }

  template <typename Callable>
  void ExpectErrorState(hipError_t expected, Callable&& callable) {
    ASSERT_EQ(hipSuccess, api_.get_last_error());
    EXPECT_EQ(expected, callable());
    EXPECT_EQ(expected, api_.peek_at_last_error());
    ExpectCurrentDevice();
    EXPECT_EQ(expected, api_.peek_at_last_error());
    EXPECT_EQ(expected, api_.get_last_error());
    EXPECT_EQ(hipSuccess, api_.peek_at_last_error());
  }

  // Process-lifetime runtime instance loaded from the exact built DSO.
  static HipRuntimeApi api_;
  // Exact DSO owner shared by every test in this fixture.
  static hrx::hip::testing::HipDso dso_;
  // Number of compatible devices visible to the loaded runtime.
  int device_count_ = 0;
  // Device selected in calling-thread TLS before each validation query.
  int current_device_ = -1;
};

HipRuntimeApi HipDeviceAttributeValidationApiTest::api_;
hrx::hip::testing::HipDso HipDeviceAttributeValidationApiTest::dso_;

TEST_F(HipDeviceAttributeValidationApiTest,
       SupportedQueryPreservesPendingErrorAndCurrentDevice) {
  ReportProgress("invalid-attribute-query");
  ASSERT_EQ(hipErrorInvalidValue,
            GetDeviceAttribute(nullptr, hipDeviceAttributeMaxThreadsPerBlock,
                               /*device=*/0));
  ReportProgress("invalid-error-peek");
  ASSERT_EQ(hipErrorInvalidValue, api_.peek_at_last_error());

  int attribute_value = kOutputSentinel;
  ReportProgress("valid-attribute-query");
  EXPECT_EQ(hipSuccess, GetDeviceAttribute(&attribute_value,
                                           hipDeviceAttributeMaxThreadsPerBlock,
                                           /*device=*/0));
  EXPECT_GT(attribute_value, 0);
  ReportProgress("get-device");
  ExpectCurrentDevice();
  ReportProgress("pending-error-peek");
  EXPECT_EQ(hipErrorInvalidValue, api_.peek_at_last_error());
  ReportProgress("pending-error-consume");
  EXPECT_EQ(hipErrorInvalidValue, api_.get_last_error());
  ReportProgress("cleared-error-peek");
  EXPECT_EQ(hipSuccess, api_.peek_at_last_error());
  ReportProgress("test-complete");
}

TEST_F(HipDeviceAttributeValidationApiTest,
       ZeroAccessPolicyWindowCapabilityIsSupported) {
  ASSERT_EQ(
      hipErrorInvalidValue,
      GetDeviceAttribute(nullptr, hipDeviceAttributeAccessPolicyMaxWindowSize,
                         /*device=*/0));
  ASSERT_EQ(hipErrorInvalidValue, api_.peek_at_last_error());

  int attribute_value = kOutputSentinel;
  EXPECT_EQ(hipSuccess,
            GetDeviceAttribute(&attribute_value,
                               hipDeviceAttributeAccessPolicyMaxWindowSize,
                               /*device=*/0));
  EXPECT_EQ(0, attribute_value);
  ExpectCurrentDevice();
  EXPECT_EQ(hipErrorInvalidValue, api_.peek_at_last_error());
  EXPECT_EQ(hipErrorInvalidValue, api_.get_last_error());
  EXPECT_EQ(hipSuccess, api_.peek_at_last_error());
}

TEST_F(HipDeviceAttributeValidationApiTest,
       FabricHandleCapabilitySupportsDeclaredAndPinnedNumericSelectors) {
  ASSERT_EQ(
      hipErrorInvalidValue,
      GetDeviceAttribute(nullptr, hipDeviceAttributeHandleTypeFabricSupported,
                         /*device=*/0));
  ASSERT_EQ(hipErrorInvalidValue, api_.peek_at_last_error());

  struct SelectorCase {
    const char* name;
    int value;
  };
  const SelectorCase selectors[] = {
      {"declared name", hipDeviceAttributeHandleTypeFabricSupported},
      {"pinned numeric value", 95},
  };
  for (const SelectorCase& selector : selectors) {
    SCOPED_TRACE(selector.name);
    int attribute_value = kOutputSentinel;
    EXPECT_EQ(hipSuccess, GetDeviceAttribute(&attribute_value, selector.value,
                                             /*device=*/0));
    EXPECT_EQ(0, attribute_value);
    EXPECT_EQ(hipSuccess, api_.ext_get_last_error());
    ExpectCurrentDevice();
    EXPECT_EQ(hipErrorInvalidValue, api_.peek_at_last_error());
  }
  EXPECT_EQ(hipErrorInvalidValue, api_.get_last_error());
  EXPECT_EQ(hipSuccess, api_.peek_at_last_error());
}

TEST_F(HipDeviceAttributeValidationApiTest,
       CompleteDeviceAttributeSetReturnsValues) {
  const int attributes[] = {
      hipDeviceAttributeEccEnabled,
      hipDeviceAttributeAsyncEngineCount,
      hipDeviceAttributeComputeMode,
      hipDeviceAttributeComputePreemptionSupported,
      hipDeviceAttributeDeviceOverlap,
      hipDeviceAttributeGlobalL1CacheSupported,
      hipDeviceAttributeIntegrated,
      hipDeviceAttributeIsMultiGpuBoard,
      hipDeviceAttributeKernelExecTimeout,
      hipDeviceAttributeLocalL1CacheSupported,
      hipDeviceAttributeLuidDeviceNodeMask,
      hipDeviceAttributeMultiGpuBoardGroupID,
      hipDeviceAttributePageableMemoryAccess,
      hipDeviceAttributePageableMemoryAccessUsesHostPageTables,
      hipDeviceAttributeMaxRegistersPerMultiprocessor,
      hipDeviceAttributeReservedSharedMemPerBlock,
      hipDeviceAttributeSingleToDoublePrecisionPerfRatio,
      hipDeviceAttributeSurfaceAlignment,
      hipDeviceAttributeTccDriver,
      hipDeviceAttributeTextureAlignment,
      hipDeviceAttributeTexturePitchAlignment,
      hipDeviceAttributeVirtualMemoryManagementSupported,
      hipDeviceAttributeMemoryPoolSupportedHandleTypes,
      hipDeviceAttributeHostNumaId,
      hipDeviceAttributeDmaBufSupported,
      hipDeviceAttributeGPUDirectRDMAWithHipVMMSupported,
      hipDeviceAttributeHandleTypeFabricSupported,
      hipDeviceAttributeClockInstructionRate,
      hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc,
      hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim,
      hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim,
      hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem,
      hipDeviceAttributeAsicRevision,
      hipDeviceAttributeMaxAvailableVgprsPerThread,
      hipDeviceAttributePciChipId,
      hipDeviceAttributeExpertSchedMode,
      hipDeviceAttributeMaxDynDataPrefetchRegions,
  };
  for (int attribute : attributes) {
    SCOPED_TRACE(attribute);
    int attribute_value = kOutputSentinel;
    EXPECT_EQ(hipSuccess,
              GetDeviceAttribute(&attribute_value, attribute, /*device=*/0));
    EXPECT_NE(kOutputSentinel, attribute_value);
  }

  const int pointer_attributes[] = {
      hipDeviceAttributeHdpMemFlushCntl,
      hipDeviceAttributeHdpRegFlushCntl,
  };
  for (int attribute : pointer_attributes) {
    SCOPED_TRACE(attribute);
    uintptr_t attribute_value = UINTPTR_MAX;
    EXPECT_EQ(hipSuccess,
              GetDeviceAttribute(reinterpret_cast<int*>(&attribute_value),
                                 attribute, /*device=*/0));
    EXPECT_EQ(0u, attribute_value);
  }
}

TEST_F(HipDeviceAttributeValidationApiTest,
       NullOutputPrecedesDeviceAndAttributeValidation) {
  const int devices[] = {0, -1, device_count_, INT_MIN, INT_MAX};
  const int attributes[] = {
      hipDeviceAttributeMaxThreadsPerBlock,
      INT_MAX,
  };
  for (int device : devices) {
    for (int attribute : attributes) {
      SCOPED_TRACE(device);
      SCOPED_TRACE(attribute);
      ExpectErrorState(hipErrorInvalidValue, [&] {
        return GetDeviceAttribute(nullptr, attribute, device);
      });
    }
  }
}

TEST_F(HipDeviceAttributeValidationApiTest,
       InvalidDevicePrecedesAttributeValidationAndPreservesOutput) {
  const int invalid_devices[] = {-1, device_count_, INT_MIN, INT_MAX};
  const int attributes[] = {
      hipDeviceAttributeMaxThreadsPerBlock,
      INT_MAX,
  };
  for (int device : invalid_devices) {
    for (int attribute : attributes) {
      SCOPED_TRACE(device);
      SCOPED_TRACE(attribute);
      int attribute_value = kOutputSentinel;
      ExpectErrorState(hipErrorInvalidDevice, [&] {
        return GetDeviceAttribute(&attribute_value, attribute, device);
      });
      EXPECT_EQ(kOutputSentinel, attribute_value);
    }
  }
}

TEST_F(HipDeviceAttributeValidationApiTest,
       DeclaredButUnsupportedAttributesPreserveOutput) {
  const int attributes[] = {
      hipDeviceAttributeLuid,    hipDeviceAttributeMaxThreadsDim,
      hipDeviceAttributeUnused1, hipDeviceAttributeUnused2,
      hipDeviceAttributeUnused3, hipDeviceAttributeUnused4,
      hipDeviceAttributeUnused5,
  };
  for (int attribute : attributes) {
    SCOPED_TRACE(attribute);
    int attribute_value = kOutputSentinel;
    ExpectErrorState(hipErrorInvalidValue, [&] {
      return GetDeviceAttribute(&attribute_value, attribute, /*device=*/0);
    });
    EXPECT_EQ(kOutputSentinel, attribute_value);
  }
}

TEST_F(HipDeviceAttributeValidationApiTest,
       GapsMarkersAndBoundsPreserveOutput) {
  const int attributes[] = {
      INT_MIN,
      -1,
      9998,
      hipDeviceAttributeCudaCompatibleEnd,
      10023,
      19998,
      hipDeviceAttributeAmdSpecificEnd,
      20000,
      INT_MAX,
  };
  for (int attribute : attributes) {
    SCOPED_TRACE(attribute);
    int attribute_value = kOutputSentinel;
    ExpectErrorState(hipErrorInvalidValue, [&] {
      return GetDeviceAttribute(&attribute_value, attribute, /*device=*/0);
    });
    EXPECT_EQ(kOutputSentinel, attribute_value);
  }
}

TEST_F(HipDeviceAttributeValidationApiTest,
       GridDimensionLimitsMatchPropertiesAndCompatibilityContract) {
  struct GridDimensionCase {
    // Public per-axis attribute selector.
    hipDeviceAttribute_t attribute;
    // Signed compatibility limit reported for the axis.
    int expected_limit;
  };
  const std::array<GridDimensionCase, 3> cases = {{
      {hipDeviceAttributeMaxGridDimX, INT_MAX},
      {hipDeviceAttributeMaxGridDimY, UINT16_MAX},
      {hipDeviceAttributeMaxGridDimZ, UINT16_MAX},
  }};

  hipDeviceProp_t properties = {};
  ASSERT_EQ(hipSuccess, api_.get_device_properties(&properties, /*device=*/0));
  for (std::size_t i = 0; i < cases.size(); ++i) {
    const GridDimensionCase& test_case = cases[i];
    SCOPED_TRACE(test_case.attribute);
    EXPECT_EQ(test_case.expected_limit, properties.maxGridSize[i]);
    int attribute_value = kOutputSentinel;
    ASSERT_EQ(hipSuccess,
              GetDeviceAttribute(&attribute_value, test_case.attribute,
                                 /*device=*/0));
    EXPECT_EQ(properties.maxGridSize[i], attribute_value);
  }
  ExpectCurrentDevice();
}

}  // namespace
