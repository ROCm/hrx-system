// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loomc/target/spirv/vulkan.h"

#include <cstdint>
#include <cstring>
#include <string>

#include "iree/testing/gtest.h"
#include "loomc/result.h"
#include "loomc/target.h"
#include "loomc/target/spirv/base.h"
#include "loomc/target/spirv/profile.h"
#include "test/util.h"

namespace {

using loomc::testing::HandlePtr;

using ResultPtr = HandlePtr<loomc_result_t, loomc_result_release>;
using TargetEnvironmentPtr =
    HandlePtr<loomc_target_environment_t, loomc_target_environment_release>;
using TargetProfilePtr =
    HandlePtr<loomc_target_profile_t, loomc_target_profile_release>;

struct MockVulkanDevice {
  VkPhysicalDevice handle =
      reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(0x1234));
  uint32_t vendor_id = 0x10DE;
  // PCI device identifier supplied by the property query.
  uint32_t device_id = 0;
  // Vendor-encoded driver version supplied by the property query.
  uint32_t driver_version = 0;
  uint32_t api_version = VK_API_VERSION_1_3;
  uint32_t max_workgroup_size[3] = {1024, 512, 64};
  uint32_t max_flat_workgroup_size = 1024;
  uint32_t max_workgroup_storage_bytes = 49152;
  uint32_t max_workgroup_count[3] = {65535, 32768, 16384};
  uint32_t subgroup_size = 32;
  // Whether subgroup sizes can be requested on supported stages.
  VkBool32 subgroup_size_control = VK_FALSE;
  // Smallest requestable subgroup width.
  uint32_t minimum_subgroup_size = 32;
  // Largest requestable subgroup width.
  uint32_t maximum_subgroup_size = 64;
  // Workgroup subgroup limit when specifying a width.
  uint32_t maximum_workgroup_subgroup_count = 32;
  // Stages supporting explicit subgroup widths.
  VkShaderStageFlags required_subgroup_size_stages =
      VK_SHADER_STAGE_COMPUTE_BIT;
  // Extension route for subgroup-size control before Vulkan 1.3.
  bool reports_subgroup_size_control_extension = false;
  VkSubgroupFeatureFlags subgroup_operations = VK_SUBGROUP_FEATURE_BASIC_BIT;
  VkShaderFloatControlsIndependence denorm_behavior_independence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
  VkShaderFloatControlsIndependence rounding_mode_independence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
  VkBool32 shader_denorm_preserve_float16 = VK_FALSE;
  VkBool32 shader_denorm_preserve_float32 = VK_FALSE;
  VkBool32 shader_denorm_preserve_float64 = VK_FALSE;
  VkBool32 shader_signed_zero_inf_nan_preserve_float16 = VK_FALSE;
  VkBool32 shader_signed_zero_inf_nan_preserve_float32 = VK_FALSE;
  VkBool32 shader_signed_zero_inf_nan_preserve_float64 = VK_FALSE;
  VkBool32 shader_rounding_mode_rte_float16 = VK_FALSE;
  VkBool32 shader_rounding_mode_rte_float32 = VK_FALSE;
  VkBool32 shader_rounding_mode_rte_float64 = VK_FALSE;
  VkBool32 shader_float64 = VK_TRUE;
  VkBool32 shader_int16 = VK_TRUE;
  VkBool32 shader_int64 = VK_FALSE;
  VkBool32 shader_float16 = VK_TRUE;
  VkBool32 shader_int8 = VK_TRUE;
  // Whether subgroup instructions accept narrow and 64-bit integer types.
  VkBool32 shader_subgroup_extended_types = VK_FALSE;
  VkBool32 storage_buffer_8bit_access = VK_TRUE;
  VkBool32 storage_buffer_16bit_access = VK_TRUE;
  VkBool32 buffer_device_address = VK_TRUE;
  VkBool32 vulkan_memory_model = VK_TRUE;
  VkBool32 vulkan_memory_model_device_scope = VK_FALSE;
  VkBool32 shader_buffer_int64_atomics = VK_FALSE;
  VkBool32 shader_shared_int64_atomics = VK_FALSE;
  VkBool32 shader_buffer_float16_atomics = VK_FALSE;
  VkBool32 shader_shared_float16_atomics = VK_FALSE;
  VkBool32 shader_buffer_float16_atomic_add = VK_FALSE;
  VkBool32 shader_shared_float16_atomic_add = VK_FALSE;
  VkBool32 shader_buffer_float32_atomics = VK_FALSE;
  VkBool32 shader_shared_float32_atomics = VK_FALSE;
  VkBool32 shader_buffer_float32_atomic_add = VK_FALSE;
  VkBool32 shader_shared_float32_atomic_add = VK_FALSE;
  VkBool32 shader_buffer_float64_atomics = VK_FALSE;
  VkBool32 shader_shared_float64_atomics = VK_FALSE;
  VkBool32 shader_buffer_float64_atomic_add = VK_FALSE;
  VkBool32 shader_shared_float64_atomic_add = VK_FALSE;
  // Widths of correctly rounded fused arithmetic reported by the device.
  VkPhysicalDeviceShaderFmaFeaturesKHR shader_fma = {};
  // Whether the FMA feature struct may be queried.
  bool reports_shader_fma_extension = false;
  // Explicit Workgroup layout support and independently supported widths.
  VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR workgroup_layout =
      {};
  // Whether the Workgroup layout feature struct may be queried.
  bool reports_workgroup_layout_extension = false;
  // BF16 arithmetic and matrix support.
  VkPhysicalDeviceShaderBfloat16FeaturesKHR bfloat16 = {};
  // Whether the BF16 feature struct may be queried.
  bool reports_bfloat16_extension = false;
  // Integer dot-product support, independent of shaderInt8.
  VkBool32 shader_integer_dot_product = VK_FALSE;
  // Extension route for integer dot products before Vulkan 1.3.
  bool reports_integer_dot_product_extension = false;
  // Cooperative-vector inference and training support.
  VkPhysicalDeviceCooperativeVectorFeaturesNV cooperative_vector = {};
  // Whether the cooperative-vector feature struct may be queried.
  bool reports_cooperative_vector_extension = false;
  // Per-instruction floating-point control support.
  VkBool32 shader_float_controls2 = VK_FALSE;
  // Whether FloatControls2 is exposed before its promotion to Vulkan 1.4.
  bool reports_shader_float_controls2_extension = false;
  VkBool32 cooperative_matrix = VK_TRUE;
  bool reports_shader_float16_int8_extension = false;
  // Whether the pre-Vulkan-1.2 extended subgroup type feature is advertised.
  bool reports_subgroup_extended_types_extension = false;
  bool reports_storage_8bit_extension = false;
  bool reports_storage_16bit_extension = false;
  bool reports_buffer_device_address_extension = false;
  bool reports_shader_atomic_int64_extension = false;
  bool reports_shader_float_controls_extension = false;
  bool reports_vulkan_memory_model_extension = false;
  bool reports_shader_atomic_float_extension = false;
  bool reports_shader_atomic_float2_extension = false;
  bool reports_cooperative_matrix_extension = true;
};

MockVulkanDevice* g_mock_vulkan_device = nullptr;

void VKAPI_PTR MockGetPhysicalDeviceProperties2(
    VkPhysicalDevice physical_device, VkPhysicalDeviceProperties2* properties) {
  ASSERT_NE(g_mock_vulkan_device, nullptr);
  ASSERT_EQ(physical_device, g_mock_vulkan_device->handle);
  ASSERT_NE(properties, nullptr);
  properties->properties.apiVersion = g_mock_vulkan_device->api_version;
  properties->properties.vendorID = g_mock_vulkan_device->vendor_id;
  properties->properties.deviceID = g_mock_vulkan_device->device_id;
  properties->properties.driverVersion = g_mock_vulkan_device->driver_version;
  properties->properties.limits.maxComputeWorkGroupSize[0] =
      g_mock_vulkan_device->max_workgroup_size[0];
  properties->properties.limits.maxComputeWorkGroupSize[1] =
      g_mock_vulkan_device->max_workgroup_size[1];
  properties->properties.limits.maxComputeWorkGroupSize[2] =
      g_mock_vulkan_device->max_workgroup_size[2];
  properties->properties.limits.maxComputeWorkGroupInvocations =
      g_mock_vulkan_device->max_flat_workgroup_size;
  properties->properties.limits.maxComputeSharedMemorySize =
      g_mock_vulkan_device->max_workgroup_storage_bytes;
  properties->properties.limits.maxComputeWorkGroupCount[0] =
      g_mock_vulkan_device->max_workgroup_count[0];
  properties->properties.limits.maxComputeWorkGroupCount[1] =
      g_mock_vulkan_device->max_workgroup_count[1];
  properties->properties.limits.maxComputeWorkGroupCount[2] =
      g_mock_vulkan_device->max_workgroup_count[2];
  for (VkBaseOutStructure* out =
           reinterpret_cast<VkBaseOutStructure*>(properties->pNext);
       out != nullptr; out = out->pNext) {
    switch (out->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: {
        auto* control =
            reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlProperties*>(
                out);
        control->minSubgroupSize = g_mock_vulkan_device->minimum_subgroup_size;
        control->maxSubgroupSize = g_mock_vulkan_device->maximum_subgroup_size;
        control->maxComputeWorkgroupSubgroups =
            g_mock_vulkan_device->maximum_workgroup_subgroup_count;
        control->requiredSubgroupSizeStages =
            g_mock_vulkan_device->required_subgroup_size_stages;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
        auto* subgroup_properties =
            reinterpret_cast<VkPhysicalDeviceSubgroupProperties*>(out);
        subgroup_properties->subgroupSize = g_mock_vulkan_device->subgroup_size;
        subgroup_properties->supportedOperations =
            g_mock_vulkan_device->subgroup_operations;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
        auto* vulkan12 =
            reinterpret_cast<VkPhysicalDeviceVulkan12Properties*>(out);
        vulkan12->denormBehaviorIndependence =
            g_mock_vulkan_device->denorm_behavior_independence;
        vulkan12->roundingModeIndependence =
            g_mock_vulkan_device->rounding_mode_independence;
        vulkan12->shaderDenormPreserveFloat16 =
            g_mock_vulkan_device->shader_denorm_preserve_float16;
        vulkan12->shaderDenormPreserveFloat32 =
            g_mock_vulkan_device->shader_denorm_preserve_float32;
        vulkan12->shaderDenormPreserveFloat64 =
            g_mock_vulkan_device->shader_denorm_preserve_float64;
        vulkan12->shaderSignedZeroInfNanPreserveFloat16 =
            g_mock_vulkan_device->shader_signed_zero_inf_nan_preserve_float16;
        vulkan12->shaderSignedZeroInfNanPreserveFloat32 =
            g_mock_vulkan_device->shader_signed_zero_inf_nan_preserve_float32;
        vulkan12->shaderSignedZeroInfNanPreserveFloat64 =
            g_mock_vulkan_device->shader_signed_zero_inf_nan_preserve_float64;
        vulkan12->shaderRoundingModeRTEFloat16 =
            g_mock_vulkan_device->shader_rounding_mode_rte_float16;
        vulkan12->shaderRoundingModeRTEFloat32 =
            g_mock_vulkan_device->shader_rounding_mode_rte_float32;
        vulkan12->shaderRoundingModeRTEFloat64 =
            g_mock_vulkan_device->shader_rounding_mode_rte_float64;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
        auto* float_controls =
            reinterpret_cast<VkPhysicalDeviceFloatControlsProperties*>(out);
        float_controls->denormBehaviorIndependence =
            g_mock_vulkan_device->denorm_behavior_independence;
        float_controls->roundingModeIndependence =
            g_mock_vulkan_device->rounding_mode_independence;
        float_controls->shaderDenormPreserveFloat16 =
            g_mock_vulkan_device->shader_denorm_preserve_float16;
        float_controls->shaderDenormPreserveFloat32 =
            g_mock_vulkan_device->shader_denorm_preserve_float32;
        float_controls->shaderDenormPreserveFloat64 =
            g_mock_vulkan_device->shader_denorm_preserve_float64;
        float_controls->shaderSignedZeroInfNanPreserveFloat16 =
            g_mock_vulkan_device->shader_signed_zero_inf_nan_preserve_float16;
        float_controls->shaderSignedZeroInfNanPreserveFloat32 =
            g_mock_vulkan_device->shader_signed_zero_inf_nan_preserve_float32;
        float_controls->shaderSignedZeroInfNanPreserveFloat64 =
            g_mock_vulkan_device->shader_signed_zero_inf_nan_preserve_float64;
        float_controls->shaderRoundingModeRTEFloat16 =
            g_mock_vulkan_device->shader_rounding_mode_rte_float16;
        float_controls->shaderRoundingModeRTEFloat32 =
            g_mock_vulkan_device->shader_rounding_mode_rte_float32;
        float_controls->shaderRoundingModeRTEFloat64 =
            g_mock_vulkan_device->shader_rounding_mode_rte_float64;
        break;
      }
      default:
        break;
    }
  }
}

void VKAPI_PTR MockGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physical_device, VkPhysicalDeviceFeatures2* features) {
  ASSERT_NE(g_mock_vulkan_device, nullptr);
  ASSERT_EQ(physical_device, g_mock_vulkan_device->handle);
  ASSERT_NE(features, nullptr);
  features->features.shaderFloat64 = g_mock_vulkan_device->shader_float64;
  features->features.shaderInt16 = g_mock_vulkan_device->shader_int16;
  features->features.shaderInt64 = g_mock_vulkan_device->shader_int64;
  for (VkBaseOutStructure* out =
           reinterpret_cast<VkBaseOutStructure*>(features->pNext);
       out != nullptr; out = out->pNext) {
    switch (out->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
        reinterpret_cast<VkPhysicalDeviceSubgroupSizeControlFeatures*>(out)
            ->subgroupSizeControl = g_mock_vulkan_device->subgroup_size_control;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
        auto* vulkan12 =
            reinterpret_cast<VkPhysicalDeviceVulkan12Features*>(out);
        vulkan12->shaderFloat16 = g_mock_vulkan_device->shader_float16;
        vulkan12->shaderInt8 = g_mock_vulkan_device->shader_int8;
        vulkan12->shaderSubgroupExtendedTypes =
            g_mock_vulkan_device->shader_subgroup_extended_types;
        vulkan12->storageBuffer8BitAccess =
            g_mock_vulkan_device->storage_buffer_8bit_access;
        vulkan12->bufferDeviceAddress =
            g_mock_vulkan_device->buffer_device_address;
        vulkan12->vulkanMemoryModel = g_mock_vulkan_device->vulkan_memory_model;
        vulkan12->vulkanMemoryModelDeviceScope =
            g_mock_vulkan_device->vulkan_memory_model_device_scope;
        vulkan12->shaderBufferInt64Atomics =
            g_mock_vulkan_device->shader_buffer_int64_atomics;
        vulkan12->shaderSharedInt64Atomics =
            g_mock_vulkan_device->shader_shared_int64_atomics;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
        reinterpret_cast<VkPhysicalDeviceVulkan11Features*>(out)
            ->storageBuffer16BitAccess =
            g_mock_vulkan_device->storage_buffer_16bit_access;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
        auto* float16_int8 =
            reinterpret_cast<VkPhysicalDeviceShaderFloat16Int8Features*>(out);
        float16_int8->shaderFloat16 = g_mock_vulkan_device->shader_float16;
        float16_int8->shaderInt8 = g_mock_vulkan_device->shader_int8;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
        reinterpret_cast<VkPhysicalDevice8BitStorageFeatures*>(out)
            ->storageBuffer8BitAccess =
            g_mock_vulkan_device->storage_buffer_8bit_access;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
        reinterpret_cast<VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures*>(
            out)
            ->shaderSubgroupExtendedTypes =
            g_mock_vulkan_device->shader_subgroup_extended_types;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES:
        reinterpret_cast<VkPhysicalDevice16BitStorageFeatures*>(out)
            ->storageBuffer16BitAccess =
            g_mock_vulkan_device->storage_buffer_16bit_access;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
        reinterpret_cast<VkPhysicalDeviceBufferDeviceAddressFeatures*>(out)
            ->bufferDeviceAddress = g_mock_vulkan_device->buffer_device_address;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: {
        auto* atomic_int64 =
            reinterpret_cast<VkPhysicalDeviceShaderAtomicInt64Features*>(out);
        atomic_int64->shaderBufferInt64Atomics =
            g_mock_vulkan_device->shader_buffer_int64_atomics;
        atomic_int64->shaderSharedInt64Atomics =
            g_mock_vulkan_device->shader_shared_int64_atomics;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
        auto* memory_model =
            reinterpret_cast<VkPhysicalDeviceVulkanMemoryModelFeatures*>(out);
        memory_model->vulkanMemoryModel =
            g_mock_vulkan_device->vulkan_memory_model;
        memory_model->vulkanMemoryModelDeviceScope =
            g_mock_vulkan_device->vulkan_memory_model_device_scope;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
        auto* atomic_float =
            reinterpret_cast<VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(
                out);
        atomic_float->shaderBufferFloat32Atomics =
            g_mock_vulkan_device->shader_buffer_float32_atomics;
        atomic_float->shaderSharedFloat32Atomics =
            g_mock_vulkan_device->shader_shared_float32_atomics;
        atomic_float->shaderBufferFloat32AtomicAdd =
            g_mock_vulkan_device->shader_buffer_float32_atomic_add;
        atomic_float->shaderSharedFloat32AtomicAdd =
            g_mock_vulkan_device->shader_shared_float32_atomic_add;
        atomic_float->shaderBufferFloat64Atomics =
            g_mock_vulkan_device->shader_buffer_float64_atomics;
        atomic_float->shaderSharedFloat64Atomics =
            g_mock_vulkan_device->shader_shared_float64_atomics;
        atomic_float->shaderBufferFloat64AtomicAdd =
            g_mock_vulkan_device->shader_buffer_float64_atomic_add;
        atomic_float->shaderSharedFloat64AtomicAdd =
            g_mock_vulkan_device->shader_shared_float64_atomic_add;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT: {
        auto* atomic_float2 =
            reinterpret_cast<VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT*>(
                out);
        atomic_float2->shaderBufferFloat16Atomics =
            g_mock_vulkan_device->shader_buffer_float16_atomics;
        atomic_float2->shaderSharedFloat16Atomics =
            g_mock_vulkan_device->shader_shared_float16_atomics;
        atomic_float2->shaderBufferFloat16AtomicAdd =
            g_mock_vulkan_device->shader_buffer_float16_atomic_add;
        atomic_float2->shaderSharedFloat16AtomicAdd =
            g_mock_vulkan_device->shader_shared_float16_atomic_add;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES: {
        auto* controls =
            reinterpret_cast<VkPhysicalDeviceShaderFloatControls2Features*>(
                out);
        EXPECT_TRUE(
            g_mock_vulkan_device->api_version >= VK_API_VERSION_1_4 ||
            g_mock_vulkan_device->reports_shader_float_controls2_extension);
        controls->shaderFloatControls2 =
            g_mock_vulkan_device->shader_float_controls2;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR: {
        auto* fma =
            reinterpret_cast<VkPhysicalDeviceShaderFmaFeaturesKHR*>(out);
        fma->shaderFmaFloat16 =
            g_mock_vulkan_device->shader_fma.shaderFmaFloat16;
        fma->shaderFmaFloat32 =
            g_mock_vulkan_device->shader_fma.shaderFmaFloat32;
        fma->shaderFmaFloat64 =
            g_mock_vulkan_device->shader_fma.shaderFmaFloat64;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR: {
        EXPECT_TRUE(g_mock_vulkan_device->reports_workgroup_layout_extension);
        auto* layout = reinterpret_cast<
            VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR*>(out);
        layout->workgroupMemoryExplicitLayout =
            g_mock_vulkan_device->workgroup_layout
                .workgroupMemoryExplicitLayout;
        layout->workgroupMemoryExplicitLayout8BitAccess =
            g_mock_vulkan_device->workgroup_layout
                .workgroupMemoryExplicitLayout8BitAccess;
        layout->workgroupMemoryExplicitLayout16BitAccess =
            g_mock_vulkan_device->workgroup_layout
                .workgroupMemoryExplicitLayout16BitAccess;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR: {
        EXPECT_TRUE(g_mock_vulkan_device->reports_bfloat16_extension);
        auto* bfloat16 =
            reinterpret_cast<VkPhysicalDeviceShaderBfloat16FeaturesKHR*>(out);
        bfloat16->shaderBFloat16Type =
            g_mock_vulkan_device->bfloat16.shaderBFloat16Type;
        bfloat16->shaderBFloat16DotProduct =
            g_mock_vulkan_device->bfloat16.shaderBFloat16DotProduct;
        bfloat16->shaderBFloat16CooperativeMatrix =
            g_mock_vulkan_device->bfloat16.shaderBFloat16CooperativeMatrix;
        break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
        EXPECT_TRUE(
            g_mock_vulkan_device->api_version >= VK_API_VERSION_1_3 ||
            g_mock_vulkan_device->reports_integer_dot_product_extension);
        reinterpret_cast<VkPhysicalDeviceShaderIntegerDotProductFeatures*>(out)
            ->shaderIntegerDotProduct =
            g_mock_vulkan_device->shader_integer_dot_product;
        break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_VECTOR_FEATURES_NV: {
        EXPECT_TRUE(g_mock_vulkan_device->reports_cooperative_vector_extension);
        auto* vector =
            reinterpret_cast<VkPhysicalDeviceCooperativeVectorFeaturesNV*>(out);
        vector->cooperativeVector =
            g_mock_vulkan_device->cooperative_vector.cooperativeVector;
        vector->cooperativeVectorTraining =
            g_mock_vulkan_device->cooperative_vector.cooperativeVectorTraining;
        break;
      }
#if defined(VK_KHR_cooperative_matrix)
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR:
        reinterpret_cast<VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(out)
            ->cooperativeMatrix = g_mock_vulkan_device->cooperative_matrix;
        break;
#endif  // defined(VK_KHR_cooperative_matrix)
      default:
        break;
    }
  }
}

uint32_t MockDeviceExtensionCount(const MockVulkanDevice& device) {
  uint32_t extension_count = 0;
  if (device.reports_workgroup_layout_extension) {
    ++extension_count;
  }
  if (device.reports_bfloat16_extension) {
    ++extension_count;
  }
  if (device.reports_integer_dot_product_extension) {
    ++extension_count;
  }
  if (device.reports_cooperative_vector_extension) {
    ++extension_count;
  }
  if (device.reports_shader_fma_extension) {
    ++extension_count;
  }
  if (device.reports_subgroup_size_control_extension) {
    ++extension_count;
  }
  if (device.reports_subgroup_extended_types_extension) {
    ++extension_count;
  }
  if (device.reports_shader_float16_int8_extension) {
    ++extension_count;
  }
  if (device.reports_storage_8bit_extension) {
    ++extension_count;
  }
  if (device.reports_storage_16bit_extension) {
    ++extension_count;
  }
  if (device.reports_buffer_device_address_extension) {
    ++extension_count;
  }
  if (device.reports_shader_atomic_int64_extension) {
    ++extension_count;
  }
  if (device.reports_shader_float_controls_extension) {
    ++extension_count;
  }
  if (device.reports_shader_float_controls2_extension) {
    ++extension_count;
  }
  if (device.reports_vulkan_memory_model_extension) {
    ++extension_count;
  }
  if (device.reports_shader_atomic_float_extension) {
    ++extension_count;
  }
  if (device.reports_shader_atomic_float2_extension) {
    ++extension_count;
  }
#if defined(VK_KHR_cooperative_matrix)
  if (device.reports_cooperative_matrix_extension) {
    ++extension_count;
  }
#endif  // defined(VK_KHR_cooperative_matrix)
  return extension_count;
}

void WriteExtensionProperty(VkExtensionProperties* extension,
                            const char* extension_name,
                            uint32_t specification_version) {
  std::memset(extension, 0, sizeof(*extension));
  std::strncpy(extension->extensionName, extension_name,
               VK_MAX_EXTENSION_NAME_SIZE - 1);
  extension->specVersion = specification_version;
}

void MaybeWriteExtensionProperty(VkExtensionProperties* properties,
                                 uint32_t capacity,
                                 uint32_t* inout_written_count,
                                 const char* extension_name,
                                 uint32_t specification_version) {
  if (*inout_written_count < capacity) {
    WriteExtensionProperty(&properties[*inout_written_count], extension_name,
                           specification_version);
  }
  *inout_written_count += 1;
}

VkResult VKAPI_PTR MockEnumerateDeviceExtensionProperties(
    VkPhysicalDevice physical_device, const char* layer_name,
    uint32_t* property_count, VkExtensionProperties* properties) {
  if (g_mock_vulkan_device == nullptr ||
      physical_device != g_mock_vulkan_device->handle ||
      property_count == nullptr) {
    return VK_ERROR_INITIALIZATION_FAILED;
  }
  EXPECT_EQ(layer_name, nullptr);

  const MockVulkanDevice& device = *g_mock_vulkan_device;
  const uint32_t extension_count = MockDeviceExtensionCount(device);
  if (properties == nullptr) {
    *property_count = extension_count;
    return VK_SUCCESS;
  }

  const uint32_t capacity = *property_count;
  uint32_t written_count = 0;
  if (device.reports_subgroup_size_control_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME,
                                VK_EXT_SUBGROUP_SIZE_CONTROL_SPEC_VERSION);
  }
  if (device.reports_subgroup_extended_types_extension) {
    MaybeWriteExtensionProperty(
        properties, capacity, &written_count,
        VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_EXTENSION_NAME,
        VK_KHR_SHADER_SUBGROUP_EXTENDED_TYPES_SPEC_VERSION);
  }
  if (device.reports_shader_float16_int8_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME,
                                VK_KHR_SHADER_FLOAT16_INT8_SPEC_VERSION);
  }
  if (device.reports_storage_8bit_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_8BIT_STORAGE_EXTENSION_NAME,
                                VK_KHR_8BIT_STORAGE_SPEC_VERSION);
  }
  if (device.reports_storage_16bit_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_16BIT_STORAGE_EXTENSION_NAME,
                                VK_KHR_16BIT_STORAGE_SPEC_VERSION);
  }
  if (device.reports_buffer_device_address_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
                                VK_KHR_BUFFER_DEVICE_ADDRESS_SPEC_VERSION);
  }
  if (device.reports_shader_atomic_int64_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_SHADER_ATOMIC_INT64_EXTENSION_NAME,
                                VK_KHR_SHADER_ATOMIC_INT64_SPEC_VERSION);
  }
  if (device.reports_shader_fma_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_SHADER_FMA_EXTENSION_NAME,
                                VK_KHR_SHADER_FMA_SPEC_VERSION);
  }
  if (device.reports_workgroup_layout_extension) {
    MaybeWriteExtensionProperty(
        properties, capacity, &written_count,
        VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME,
        VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_SPEC_VERSION);
  }
  if (device.reports_bfloat16_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME,
                                VK_KHR_SHADER_BFLOAT16_SPEC_VERSION);
  }
  if (device.reports_integer_dot_product_extension) {
    MaybeWriteExtensionProperty(
        properties, capacity, &written_count,
        VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME,
        VK_KHR_SHADER_INTEGER_DOT_PRODUCT_SPEC_VERSION);
  }
  if (device.reports_cooperative_vector_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME,
                                VK_NV_COOPERATIVE_VECTOR_SPEC_VERSION);
  }
  if (device.reports_shader_float_controls_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME,
                                VK_KHR_SHADER_FLOAT_CONTROLS_SPEC_VERSION);
  }
  if (device.reports_shader_float_controls2_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_SHADER_FLOAT_CONTROLS_2_EXTENSION_NAME,
                                VK_KHR_SHADER_FLOAT_CONTROLS_2_SPEC_VERSION);
  }
  if (device.reports_vulkan_memory_model_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME,
                                VK_KHR_VULKAN_MEMORY_MODEL_SPEC_VERSION);
  }
  if (device.reports_shader_atomic_float_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME,
                                VK_EXT_SHADER_ATOMIC_FLOAT_SPEC_VERSION);
  }
  if (device.reports_shader_atomic_float2_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME,
                                VK_EXT_SHADER_ATOMIC_FLOAT_2_SPEC_VERSION);
  }
#if defined(VK_KHR_cooperative_matrix)
  if (device.reports_cooperative_matrix_extension) {
    MaybeWriteExtensionProperty(properties, capacity, &written_count,
                                VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
                                VK_KHR_COOPERATIVE_MATRIX_SPEC_VERSION);
  }
#endif  // defined(VK_KHR_cooperative_matrix)

  if (capacity < extension_count) {
    *property_count = capacity;
    return VK_INCOMPLETE;
  }
  *property_count = written_count;
  return VK_SUCCESS;
}

enum class ExtensionEnumeration {
  kEnabled,
  kOmitted,
};

std::string ToString(loomc_string_view_t value) {
  return value.data ? std::string(value.data, value.size) : std::string();
}

void ExpectSucceededResult(const loomc_result_t* result) {
  ASSERT_NE(result, nullptr);
  if (!loomc_result_succeeded(result) &&
      loomc_result_diagnostic_count(result) != 0) {
    const loomc_diagnostic_t* diagnostic =
        loomc_result_diagnostic_at(result, 0);
    ASSERT_NE(diagnostic, nullptr);
    ADD_FAILURE() << ToString(diagnostic->message);
  }
  EXPECT_TRUE(loomc_result_succeeded(result));
}

TargetEnvironmentPtr CreateSpirvTargetEnvironment() {
  loomc_target_environment_t* target_environment = nullptr;
  loomc_status_t status = loomc_target_environment_create_spirv(
      loomc_allocator_system(), &target_environment);
  LOOMC_EXPECT_OK(status);
  return TargetEnvironmentPtr(target_environment);
}

TargetProfilePtr CreateVulkanProfile(
    loomc_target_environment_t* target_environment,
    const MockVulkanDevice& device,
    ExtensionEnumeration extension_enumeration =
        ExtensionEnumeration::kEnabled) {
  g_mock_vulkan_device = const_cast<MockVulkanDevice*>(&device);
  loomc_spirv_vulkan_function_table_t functions = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_VULKAN_FUNCTION_TABLE,
      .structure_size = sizeof(functions),
      .next = nullptr,
      .get_physical_device_properties2 = MockGetPhysicalDeviceProperties2,
      .get_physical_device_features2 = MockGetPhysicalDeviceFeatures2,
      .enumerate_device_extension_properties =
          extension_enumeration == ExtensionEnumeration::kEnabled
              ? MockEnumerateDeviceExtensionProperties
              : nullptr,
  };
  loomc_spirv_vulkan_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_VULKAN_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("mock-vulkan-device"),
      .physical_device = device.handle,
      .functions = &functions,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv_vulkan(
      target_environment, &options, loomc_allocator_system(), &profile,
      &result);
  g_mock_vulkan_device = nullptr;
  LOOMC_EXPECT_OK(status);
  ResultPtr result_ptr(result);
  ExpectSucceededResult(result_ptr.get());
  return TargetProfilePtr(profile);
}

void ExpectFeatureState(const loomc_target_profile_t* profile,
                        loomc_spirv_feature_t feature,
                        loomc_target_fact_state_t expected_state) {
  loomc_target_fact_state_t state = LOOMC_TARGET_FACT_STATE_UNKNOWN;
  LOOMC_EXPECT_OK(
      loomc_spirv_target_profile_query_feature(profile, feature, &state));
  EXPECT_EQ(state, expected_state);
}

void ExpectLimitValue(const loomc_target_profile_t* profile,
                      loomc_spirv_limit_t limit, uint64_t expected_value) {
  loomc_spirv_limit_value_t value = {};
  LOOMC_EXPECT_OK(
      loomc_spirv_target_profile_query_limit(profile, limit, &value));
  EXPECT_EQ(value.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(value.value, expected_value);
}

TEST(TargetSpirvVulkanTest, ImportsSelectableComputeSubgroups) {
  TargetEnvironmentPtr environment = CreateSpirvTargetEnvironment();
  enum class ControlRoute { Core, Extension, Absent };
  for (ControlRoute route :
       {ControlRoute::Core, ControlRoute::Extension, ControlRoute::Absent}) {
    for (bool control : {false, true}) {
      for (bool compute : {false, true}) {
        SCOPED_TRACE(static_cast<int>(route));
        SCOPED_TRACE(control);
        SCOPED_TRACE(compute);
        MockVulkanDevice device;
        device.api_version = route == ControlRoute::Core ? VK_API_VERSION_1_3
                                                         : VK_API_VERSION_1_2;
        device.reports_subgroup_size_control_extension =
            route == ControlRoute::Extension;
        device.subgroup_size = 64;
        device.subgroup_size_control = control;
        device.required_subgroup_size_stages =
            compute ? VK_SHADER_STAGE_COMPUTE_BIT
                    : VK_SHADER_STAGE_FRAGMENT_BIT;
        const bool selectable =
            route != ControlRoute::Absent && control && compute;
        TargetProfilePtr profile =
            CreateVulkanProfile(environment.get(), device);
        ASSERT_NE(profile.get(), nullptr);
        ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_DEFAULT_SUBGROUP_SIZE,
                         64);
        ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MIN_SUBGROUP_SIZE,
                         selectable ? 32 : 64);
        ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_SUBGROUP_SIZE,
                         64);
        loomc_spirv_limit_value_t value = {};
        LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_limit(
            profile.get(), LOOMC_SPIRV_LIMIT_SUBGROUP_SIZE, &value));
        EXPECT_EQ(value.state, LOOMC_TARGET_FACT_STATE_UNKNOWN);
        LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_limit(
            profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SUBGROUP_COUNT,
            &value));
        EXPECT_EQ(value.state, selectable ? LOOMC_TARGET_FACT_STATE_TRUE
                                          : LOOMC_TARGET_FACT_STATE_UNKNOWN);
        EXPECT_EQ(value.value, selectable ? 32u : 0u);
      }
    }
  }
}

TEST(TargetSpirvVulkanTest, PreservesEveryLegalFloatingControlWidthGroup) {
  auto environment = CreateSpirvTargetEnvironment();
  // Masks use F16/F32/F64 in bits 0/1/2. Coupled groups are selectable only
  // when every member supports the requested mode.
  const VkShaderFloatControlsIndependence independence[] = {
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL,
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY,
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE};
  const uint32_t legal_widths[3][8] = {{0, 1, 2, 3, 4, 5, 6, 7},
                                       {0, 0, 2, 2, 0, 5, 2, 7},
                                       {0, 0, 0, 0, 0, 0, 0, 7}};
  const loomc_spirv_feature_t denorm[] = {
      LOOMC_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT64_DENORM_PRESERVE};
  const loomc_spirv_feature_t rounding[] = {
      LOOMC_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE};
  for (uint32_t group = 0; group < 3; ++group) {
    for (uint32_t mask = 0; mask < 8; ++mask) {
      SCOPED_TRACE(::testing::Message() << group << ":" << mask);
      MockVulkanDevice device;
      device.denorm_behavior_independence = independence[group];
      device.rounding_mode_independence = independence[group];
      device.shader_denorm_preserve_float16 = (mask & 1) != 0;
      device.shader_denorm_preserve_float32 = (mask & 2) != 0;
      device.shader_denorm_preserve_float64 = (mask & 4) != 0;
      device.shader_rounding_mode_rte_float16 = (mask & 1) == 0;
      device.shader_rounding_mode_rte_float32 = (mask & 2) == 0;
      device.shader_rounding_mode_rte_float64 = (mask & 4) == 0;
      auto profile = CreateVulkanProfile(environment.get(), device);
      for (uint32_t width = 0; width < 3; ++width) {
        ExpectFeatureState(profile.get(), denorm[width],
                           legal_widths[group][mask] & (1u << width)
                               ? LOOMC_TARGET_FACT_STATE_TRUE
                               : LOOMC_TARGET_FACT_STATE_FALSE);
        ExpectFeatureState(profile.get(), rounding[width],
                           legal_widths[group][mask ^ 7] & (1u << width)
                               ? LOOMC_TARGET_FACT_STATE_TRUE
                               : LOOMC_TARGET_FACT_STATE_FALSE);
      }
      ExpectFeatureState(
          profile.get(), LOOMC_SPIRV_FEATURE_FLOAT_ALL_DENORM_PRESERVE,
          group == 2 && mask == 7 ? LOOMC_TARGET_FACT_STATE_TRUE
                                  : LOOMC_TARGET_FACT_STATE_FALSE);
      ExpectFeatureState(
          profile.get(), LOOMC_SPIRV_FEATURE_FLOAT_ALL_ROUNDING_RTE,
          group == 2 && mask == 0 ? LOOMC_TARGET_FACT_STATE_TRUE
                                  : LOOMC_TARGET_FACT_STATE_FALSE);
    }
  }
}

TEST(TargetSpirvVulkanTest, ImportsFloatControls2FromCoreOrExtension) {
  auto environment = CreateSpirvTargetEnvironment();
  for (bool core : {false, true}) {
    for (bool extension : {false, true}) {
      for (bool enabled : {false, true}) {
        SCOPED_TRACE(::testing::Message()
                     << core << ":" << extension << ":" << enabled);
        MockVulkanDevice device;
        device.api_version = core ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3;
        device.reports_shader_float_controls2_extension = extension;
        device.shader_float_controls2 = enabled;
        auto profile = CreateVulkanProfile(environment.get(), device);
        ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT_CONTROLS2,
                           (core || extension) && enabled
                               ? LOOMC_TARGET_FACT_STATE_TRUE
                               : LOOMC_TARGET_FACT_STATE_FALSE);
      }
    }
  }
}

TEST(TargetSpirvVulkanTest, ImportsFusedArithmeticByAdvertisedWidth) {
  const loomc_spirv_feature_t features[] = {LOOMC_SPIRV_FEATURE_FMA_FLOAT16,
                                            LOOMC_SPIRV_FEATURE_FMA_FLOAT32,
                                            LOOMC_SPIRV_FEATURE_FMA_FLOAT64};
  auto environment = CreateSpirvTargetEnvironment();
  for (bool advertised : {false, true}) {
    for (uint32_t width_mask = 0; width_mask < 8; ++width_mask) {
      SCOPED_TRACE(::testing::Message() << advertised << ":" << width_mask);
      MockVulkanDevice device;
      device.reports_shader_fma_extension = advertised;
      device.shader_fma.shaderFmaFloat16 = (width_mask & 1) != 0;
      device.shader_fma.shaderFmaFloat32 = (width_mask & 2) != 0;
      device.shader_fma.shaderFmaFloat64 = (width_mask & 4) != 0;
      auto profile = CreateVulkanProfile(environment.get(), device);
      for (uint32_t i = 0; i < 3; ++i) {
        ExpectFeatureState(profile.get(), features[i],
                           advertised && (width_mask & (1u << i))
                               ? LOOMC_TARGET_FACT_STATE_TRUE
                               : LOOMC_TARGET_FACT_STATE_FALSE);
      }
    }
  }
}

TEST(TargetSpirvVulkanTest, ImportsWorkgroupLayoutAndBfloat16Families) {
  const loomc_spirv_feature_t features[] = {
      LOOMC_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR,
      LOOMC_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8BIT_ACCESS_KHR,
      LOOMC_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR,
      LOOMC_SPIRV_FEATURE_BFLOAT16_TYPE_KHR,
      LOOMC_SPIRV_FEATURE_BFLOAT16_DOT_PRODUCT_KHR,
      LOOMC_SPIRV_FEATURE_BFLOAT16_COOPERATIVE_MATRIX_KHR,
  };
  auto environment = CreateSpirvTargetEnvironment();
  for (bool advertised : {false, true}) {
    for (uint32_t mask : {0u, 1u, 3u, 5u, 7u}) {
      for (auto enumeration :
           {ExtensionEnumeration::kEnabled, ExtensionEnumeration::kOmitted}) {
        SCOPED_TRACE(::testing::Message() << advertised << ":" << mask);
        MockVulkanDevice device;
        device.reports_workgroup_layout_extension = advertised;
        device.workgroup_layout.workgroupMemoryExplicitLayout = (mask & 1) != 0;
        device.workgroup_layout.workgroupMemoryExplicitLayout8BitAccess =
            (mask & 2) != 0;
        device.workgroup_layout.workgroupMemoryExplicitLayout16BitAccess =
            (mask & 4) != 0;
        device.reports_bfloat16_extension = advertised;
        device.bfloat16.shaderBFloat16Type = (mask & 1) != 0;
        device.bfloat16.shaderBFloat16DotProduct = (mask & 2) != 0;
        device.bfloat16.shaderBFloat16CooperativeMatrix = (mask & 4) != 0;
        auto profile =
            CreateVulkanProfile(environment.get(), device, enumeration);
        for (uint32_t i = 0; i < 6; ++i) {
          ExpectFeatureState(
              profile.get(), features[i],
              !advertised || enumeration == ExtensionEnumeration::kOmitted
                  ? LOOMC_TARGET_FACT_STATE_UNKNOWN
              : (mask & (1u << (i % 3))) ? LOOMC_TARGET_FACT_STATE_TRUE
                                         : LOOMC_TARGET_FACT_STATE_FALSE);
        }
      }
    }
  }
}

TEST(TargetSpirvVulkanTest, ImportsIntegerDotFromCoreOrExtension) {
  auto environment = CreateSpirvTargetEnvironment();
  for (uint32_t version :
       {VK_API_VERSION_1_1, VK_API_VERSION_1_2, VK_API_VERSION_1_3}) {
    for (bool advertised : {false, true}) {
      for (bool dot : {false, true}) {
        for (bool int8 : {false, true}) {
          SCOPED_TRACE(::testing::Message() << version << ":" << advertised
                                            << ":" << dot << ":" << int8);
          MockVulkanDevice device;
          device.api_version = version;
          device.reports_integer_dot_product_extension = advertised;
          device.shader_integer_dot_product = dot;
          device.shader_int8 = int8;
          auto profile = CreateVulkanProfile(environment.get(), device);
          const bool queried = version >= VK_API_VERSION_1_3 || advertised;
          for (auto feature :
               {LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT,
                LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT_ALL,
                LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT,
                LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT_PACKED}) {
            const bool int8_unknown =
                dot && version < VK_API_VERSION_1_2 &&
                feature == LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT;
            const bool enabled =
                dot &&
                (feature !=
                     LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT ||
                 int8);
            ExpectFeatureState(profile.get(), feature,
                               !queried || int8_unknown
                                   ? LOOMC_TARGET_FACT_STATE_UNKNOWN
                               : enabled ? LOOMC_TARGET_FACT_STATE_TRUE
                                         : LOOMC_TARGET_FACT_STATE_FALSE);
          }
        }
      }
    }
  }
}

TEST(TargetSpirvVulkanTest, ImportsCooperativeVectorFamily) {
  auto environment = CreateSpirvTargetEnvironment();
  for (bool advertised : {false, true}) {
    for (uint32_t mask : {0u, 1u, 3u}) {
      SCOPED_TRACE(::testing::Message() << advertised << ":" << mask);
      MockVulkanDevice device;
      device.reports_cooperative_vector_extension = advertised;
      device.cooperative_vector.cooperativeVector = (mask & 1) != 0;
      device.cooperative_vector.cooperativeVectorTraining = (mask & 2) != 0;
      auto profile = CreateVulkanProfile(environment.get(), device);
      ExpectFeatureState(profile.get(),
                         LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV,
                         !advertised  ? LOOMC_TARGET_FACT_STATE_UNKNOWN
                         : (mask & 1) ? LOOMC_TARGET_FACT_STATE_TRUE
                                      : LOOMC_TARGET_FACT_STATE_FALSE);
      ExpectFeatureState(profile.get(),
                         LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_TRAINING_NV,
                         !advertised  ? LOOMC_TARGET_FACT_STATE_UNKNOWN
                         : (mask & 2) ? LOOMC_TARGET_FACT_STATE_TRUE
                                      : LOOMC_TARGET_FACT_STATE_FALSE);
    }
  }
}

TEST(TargetSpirvVulkanTest, QualifiesNarrowingWithoutDisablingHalfArithmetic) {
  auto environment = CreateSpirvTargetEnvironment();
  for (uint32_t identity_change = 0; identity_change < 4; ++identity_change) {
    SCOPED_TRACE(identity_change);
    MockVulkanDevice device;
    device.vendor_id = identity_change == 1 ? 0x1002 : 0x10DE;
    device.device_id = identity_change == 2 ? 0x2786 : 0x2684;
    device.driver_version = 2497102272u + (identity_change == 3 ? 64 : 0);
    auto profile = CreateVulkanProfile(environment.get(), device);
    ExpectFeatureState(profile.get(),
                       LOOMC_SPIRV_FEATURE_FLOAT32_TO_FLOAT16_CONVERSION,
                       identity_change == 0 ? LOOMC_TARGET_FACT_STATE_FALSE
                                            : LOOMC_TARGET_FACT_STATE_TRUE);
    ExpectFeatureState(profile.get(),
                       LOOMC_SPIRV_FEATURE_FLOAT64_TO_FLOAT16_CONVERSION,
                       identity_change == 1 ? LOOMC_TARGET_FACT_STATE_FALSE
                                            : LOOMC_TARGET_FACT_STATE_TRUE);
    ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16,
                       LOOMC_TARGET_FACT_STATE_TRUE);
  }
}

TEST(TargetSpirvVulkanTest, CreatesProfileFromRawVulkanDevice) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  MockVulkanDevice device;
  TargetProfilePtr profile =
      CreateVulkanProfile(target_environment.get(), device);

  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_VULKAN_SHADER,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_INT8,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_INT64,
                     LOOMC_TARGET_FACT_STATE_FALSE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_FLOAT64_TO_FLOAT16_CONVERSION,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_16BIT_ACCESS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
#if defined(VK_KHR_cooperative_matrix)
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
                     LOOMC_TARGET_FACT_STATE_TRUE);
#endif  // defined(VK_KHR_cooperative_matrix)

  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_X,
                   device.max_workgroup_size[0]);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_Y,
                   device.max_workgroup_size[1]);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_SIZE_Z,
                   device.max_workgroup_size[2]);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_FLAT_WORKGROUP_SIZE,
                   device.max_flat_workgroup_size);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_MAX_WORKGROUP_STORAGE_BYTES,
                   device.max_workgroup_storage_bytes);
  ExpectLimitValue(profile.get(), LOOMC_SPIRV_LIMIT_DEFAULT_SUBGROUP_SIZE,
                   device.subgroup_size);

  loomc_spirv_environment_value_t environment = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_environment(
      profile.get(), LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION, &environment));
  EXPECT_EQ(environment.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(environment.value, LOOMC_SPIRV_VERSION_1_6);
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_environment(
      profile.get(), LOOMC_SPIRV_ENVIRONMENT_VULKAN_MEMORY_MODEL,
      &environment));
  EXPECT_EQ(environment.state, LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
                     LOOMC_TARGET_FACT_STATE_FALSE);
}

TEST(TargetSpirvVulkanTest, DisablesBrokenAmdFloat64ToFloat16Conversion) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  MockVulkanDevice device;
  device.vendor_id = 0x1002;
  TargetProfilePtr profile =
      CreateVulkanProfile(target_environment.get(), device);

  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_FLOAT64_TO_FLOAT16_CONVERSION,
                     LOOMC_TARGET_FACT_STATE_FALSE);
}

TEST(TargetSpirvVulkanTest, UsesExtensionFeatureStructsBeforeCorePromotion) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  MockVulkanDevice device;
  device.api_version = VK_API_VERSION_1_1;
  device.reports_shader_float16_int8_extension = true;
  device.reports_subgroup_extended_types_extension = true;
  device.shader_subgroup_extended_types = VK_TRUE;
  device.reports_storage_8bit_extension = true;
  device.reports_buffer_device_address_extension = true;
  device.reports_shader_atomic_int64_extension = true;
  device.reports_shader_float_controls_extension = true;
  device.reports_vulkan_memory_model_extension = true;
  device.reports_cooperative_matrix_extension = false;
  device.shader_int64 = VK_TRUE;
  device.shader_buffer_int64_atomics = VK_TRUE;
  device.shader_shared_int64_atomics = VK_TRUE;
  device.vulkan_memory_model = VK_TRUE;
  device.vulkan_memory_model_device_scope = VK_TRUE;
  device.denorm_behavior_independence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY;
  device.rounding_mode_independence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY;
  device.shader_denorm_preserve_float16 = VK_TRUE;
  device.shader_denorm_preserve_float32 = VK_TRUE;
  device.shader_denorm_preserve_float64 = VK_TRUE;
  device.shader_signed_zero_inf_nan_preserve_float16 = VK_TRUE;
  device.shader_signed_zero_inf_nan_preserve_float32 = VK_TRUE;
  device.shader_signed_zero_inf_nan_preserve_float64 = VK_TRUE;
  device.shader_rounding_mode_rte_float16 = VK_TRUE;
  device.shader_rounding_mode_rte_float32 = VK_TRUE;
  device.shader_rounding_mode_rte_float64 = VK_TRUE;
  TargetProfilePtr profile =
      CreateVulkanProfile(target_environment.get(), device);

  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_SUBGROUP_EXTENDED_TYPES,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_INT8,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_16BIT_ACCESS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_INT64_ATOMICS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_WORKGROUP_INT64_ATOMICS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE,
                     LOOMC_TARGET_FACT_STATE_TRUE);
#if defined(VK_KHR_cooperative_matrix)
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
                     LOOMC_TARGET_FACT_STATE_UNKNOWN);
#endif  // defined(VK_KHR_cooperative_matrix)

  loomc_spirv_environment_value_t environment = {};
  LOOMC_EXPECT_OK(loomc_spirv_target_profile_query_environment(
      profile.get(), LOOMC_SPIRV_ENVIRONMENT_MAX_SPIRV_VERSION, &environment));
  EXPECT_EQ(environment.state, LOOMC_TARGET_FACT_STATE_TRUE);
  EXPECT_EQ(environment.value, LOOMC_SPIRV_VERSION_1_3);
}

TEST(TargetSpirvVulkanTest, PreservesExtendedCompilerFeatureFamily) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  MockVulkanDevice device;
  device.subgroup_operations |=
      VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
  device.shader_subgroup_extended_types = VK_TRUE;
  device.denorm_behavior_independence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY;
  device.rounding_mode_independence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_32_BIT_ONLY;
  device.shader_denorm_preserve_float16 = VK_TRUE;
  device.shader_denorm_preserve_float32 = VK_TRUE;
  device.shader_denorm_preserve_float64 = VK_TRUE;
  device.shader_signed_zero_inf_nan_preserve_float16 = VK_TRUE;
  device.shader_signed_zero_inf_nan_preserve_float32 = VK_TRUE;
  device.shader_signed_zero_inf_nan_preserve_float64 = VK_TRUE;
  device.shader_rounding_mode_rte_float16 = VK_TRUE;
  device.shader_rounding_mode_rte_float32 = VK_TRUE;
  device.shader_rounding_mode_rte_float64 = VK_TRUE;
  device.shader_int64 = VK_TRUE;
  device.vulkan_memory_model = VK_TRUE;
  device.vulkan_memory_model_device_scope = VK_TRUE;
  device.shader_buffer_int64_atomics = VK_TRUE;
  device.shader_shared_int64_atomics = VK_TRUE;
  device.shader_buffer_float16_atomics = VK_TRUE;
  device.shader_shared_float16_atomics = VK_TRUE;
  device.shader_buffer_float16_atomic_add = VK_TRUE;
  device.shader_shared_float16_atomic_add = VK_TRUE;
  device.shader_buffer_float32_atomics = VK_TRUE;
  device.shader_shared_float32_atomics = VK_TRUE;
  device.shader_buffer_float32_atomic_add = VK_TRUE;
  device.shader_shared_float32_atomic_add = VK_TRUE;
  device.shader_buffer_float64_atomics = VK_TRUE;
  device.shader_shared_float64_atomics = VK_TRUE;
  device.shader_buffer_float64_atomic_add = VK_TRUE;
  device.shader_shared_float64_atomic_add = VK_TRUE;
  device.reports_shader_atomic_float_extension = true;
  device.reports_shader_atomic_float2_extension = true;

  TargetProfilePtr profile =
      CreateVulkanProfile(target_environment.get(), device);
  const loomc_spirv_feature_t expected_features[] = {
      LOOMC_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_INT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_INT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMICS,
      LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMIC_ADD,
      LOOMC_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_BALLOT,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_VOTE,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_ARITHMETIC,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_CLUSTERED,
      LOOMC_SPIRV_FEATURE_SUBGROUP_EXTENDED_TYPES,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_SHUFFLE,
      LOOMC_SPIRV_FEATURE_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE,
      LOOMC_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE,
      LOOMC_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE,
      LOOMC_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE,
  };
  for (loomc_spirv_feature_t feature : expected_features) {
    ExpectFeatureState(profile.get(), feature, LOOMC_TARGET_FACT_STATE_TRUE);
  }
}

TEST(TargetSpirvVulkanTest,
     LeavesExtensionOnlyFactsUnknownWhenEnumerationIsOmitted) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  MockVulkanDevice device;
  device.api_version = VK_API_VERSION_1_1;
  device.reports_shader_float16_int8_extension = true;
  device.reports_storage_8bit_extension = true;
  device.reports_buffer_device_address_extension = true;
  TargetProfilePtr profile = CreateVulkanProfile(
      target_environment.get(), device, ExtensionEnumeration::kOmitted);

  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER,
                     LOOMC_TARGET_FACT_STATE_UNKNOWN);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_FLOAT16,
                     LOOMC_TARGET_FACT_STATE_UNKNOWN);
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_INT8,
                     LOOMC_TARGET_FACT_STATE_UNKNOWN);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS,
                     LOOMC_TARGET_FACT_STATE_UNKNOWN);
  ExpectFeatureState(profile.get(),
                     LOOMC_SPIRV_FEATURE_STORAGE_BUFFER_16BIT_ACCESS,
                     LOOMC_TARGET_FACT_STATE_TRUE);
  for (
      auto feature : {
          LOOMC_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR,
          LOOMC_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8BIT_ACCESS_KHR,
          LOOMC_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR,
          LOOMC_SPIRV_FEATURE_BFLOAT16_TYPE_KHR,
          LOOMC_SPIRV_FEATURE_BFLOAT16_DOT_PRODUCT_KHR,
          LOOMC_SPIRV_FEATURE_BFLOAT16_COOPERATIVE_MATRIX_KHR,
          LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT,
          LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT_ALL,
          LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT,
          LOOMC_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT_PACKED,
          LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV,
          LOOMC_SPIRV_FEATURE_COOPERATIVE_VECTOR_TRAINING_NV,
      }) {
    ExpectFeatureState(profile.get(), feature, LOOMC_TARGET_FACT_STATE_UNKNOWN);
  }
#if defined(VK_KHR_cooperative_matrix)
  ExpectFeatureState(profile.get(), LOOMC_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR,
                     LOOMC_TARGET_FACT_STATE_UNKNOWN);
#endif  // defined(VK_KHR_cooperative_matrix)
}

TEST(TargetSpirvVulkanTest, RejectsMissingFunctionPointers) {
  TargetEnvironmentPtr target_environment = CreateSpirvTargetEnvironment();
  MockVulkanDevice device;
  loomc_spirv_vulkan_function_table_t functions = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_VULKAN_FUNCTION_TABLE,
      .structure_size = sizeof(functions),
      .next = nullptr,
      .get_physical_device_properties2 = nullptr,
      .get_physical_device_features2 = MockGetPhysicalDeviceFeatures2,
      .enumerate_device_extension_properties = nullptr,
  };
  loomc_spirv_vulkan_profile_options_t options = {
      .type = LOOMC_STRUCTURE_TYPE_SPIRV_VULKAN_PROFILE_OPTIONS,
      .structure_size = sizeof(options),
      .next = nullptr,
      .identifier = loomc_make_cstring_view("bad-vulkan-device"),
      .physical_device = device.handle,
      .functions = &functions,
  };
  loomc_target_profile_t* profile = nullptr;
  loomc_result_t* result = nullptr;
  loomc_status_t status = loomc_target_profile_create_spirv_vulkan(
      target_environment.get(), &options, loomc_allocator_system(), &profile,
      &result);
  LOOMC_EXPECT_STATUS_IS(LOOMC_STATUS_INVALID_ARGUMENT, status);
  EXPECT_EQ(profile, nullptr);
  EXPECT_EQ(result, nullptr);
}

}  // namespace
