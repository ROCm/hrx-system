// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// SPIR-V feature atoms and prepared feature-set views.
//
// Feature atoms are target-local units of SPIR-V extension composition. They
// own the capability/extension state needed by binary emission and the direct
// numeric bits used by target-local legality and lowering. Core Loom code
// should see only generic target records and must not depend on these tables.

#ifndef LOOM_TARGET_ARCH_SPIRV_FEATURES_H_
#define LOOM_TARGET_ARCH_SPIRV_FEATURES_H_

#include "iree/base/api.h"
#include "loom/target/arch/spirv/isa.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum loom_spirv_feature_atom_e {
  // Unknown or uninitialized feature atom.
  LOOM_SPIRV_FEATURE_ATOM_UNKNOWN = 0,
  // Vulkan shader-module baseline.
  LOOM_SPIRV_FEATURE_ATOM_VULKAN_SHADER = 1,
  // SPV_KHR_physical_storage_buffer support.
  LOOM_SPIRV_FEATURE_ATOM_PHYSICAL_STORAGE_BUFFER = 2,
  // 16-bit floating-point scalar support.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT16 = 3,
  // 64-bit floating-point scalar support.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT64 = 4,
  // 8-bit integer scalar support.
  LOOM_SPIRV_FEATURE_ATOM_INT8 = 5,
  // 16-bit integer scalar support.
  LOOM_SPIRV_FEATURE_ATOM_INT16 = 6,
  // 8-bit storage-buffer access support.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_8BIT_ACCESS = 7,
  // 16-bit storage-buffer access support.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_16BIT_ACCESS = 8,
  // SPV_NV_cooperative_vector support.
  LOOM_SPIRV_FEATURE_ATOM_COOPERATIVE_VECTOR_NV = 9,
  // SPV_NV_cooperative_vector training-operation support.
  LOOM_SPIRV_FEATURE_ATOM_COOPERATIVE_VECTOR_TRAINING_NV = 10,
  // SPV_KHR_cooperative_matrix support.
  LOOM_SPIRV_FEATURE_ATOM_COOPERATIVE_MATRIX_KHR = 11,
  // SPV_KHR_bfloat16 scalar type support.
  LOOM_SPIRV_FEATURE_ATOM_BFLOAT16_TYPE_KHR = 12,
  // SPV_KHR_bfloat16 dot-product support.
  LOOM_SPIRV_FEATURE_ATOM_BFLOAT16_DOT_PRODUCT_KHR = 13,
  // SPV_KHR_bfloat16 cooperative-matrix support.
  LOOM_SPIRV_FEATURE_ATOM_BFLOAT16_COOPERATIVE_MATRIX_KHR = 14,
  // 64-bit integer scalar support.
  LOOM_SPIRV_FEATURE_ATOM_INT64 = 15,
  // Vulkan memory-model Device scope support.
  LOOM_SPIRV_FEATURE_ATOM_VULKAN_MEMORY_MODEL_DEVICE_SCOPE = 16,
  // 64-bit integer atomics in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_INT64_ATOMICS = 17,
  // 64-bit integer atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_INT64_ATOMICS = 18,
  // 16-bit floating-point basic atomics in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT16_ATOMICS = 19,
  // 16-bit floating-point basic atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT16_ATOMICS = 20,
  // 16-bit floating-point atomic add in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT16_ATOMIC_ADD = 21,
  // 16-bit floating-point atomic add in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT16_ATOMIC_ADD = 22,
  // 32-bit floating-point basic atomics in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT32_ATOMICS = 23,
  // 32-bit floating-point basic atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT32_ATOMICS = 24,
  // 32-bit floating-point atomic add in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT32_ATOMIC_ADD = 25,
  // 32-bit floating-point atomic add in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT32_ATOMIC_ADD = 26,
  // 64-bit floating-point basic atomics in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT64_ATOMICS = 27,
  // 64-bit floating-point basic atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT64_ATOMICS = 28,
  // 64-bit floating-point atomic add in storage-buffer memory.
  LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT64_ATOMIC_ADD = 29,
  // 64-bit floating-point atomic add in workgroup memory.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT64_ATOMIC_ADD = 30,
  // Core subgroup operations and subgroup memory scope.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM = 31,
  // F32 DenormPreserve with any required companion-width modes.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT32_DENORM_PRESERVE = 32,
  // Subgroup ballot operations.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_BALLOT = 33,
  // F16/F64 DenormPreserve modes selectable together, including F32 when
  // required.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT16_64_DENORM_PRESERVE = 34,
  // F16/F64 RoundingModeRTE modes selectable together, including F32 when
  // required.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT16_64_ROUNDING_RTE = 35,
  // F32 RoundingModeRTE with any required companion-width modes.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT32_ROUNDING_RTE = 36,
  // F16 SignedZeroInfNanPreserve execution-mode support.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE = 37,
  // F32 SignedZeroInfNanPreserve execution-mode support.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE = 38,
  // F64 SignedZeroInfNanPreserve execution-mode support.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE = 39,
  // Native F64-to-F16 conversion satisfies the scalar.fptrunc contract.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT64_TO_FLOAT16_CONVERSION = 40,
  // Boolean votes over active subgroup invocations.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_VOTE = 41,
  // Arithmetic reductions over active subgroup invocations.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_ARITHMETIC = 42,
  // Arithmetic reductions over contiguous power-of-two subgroup clusters.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_CLUSTERED = 43,
  // Vulkan subgroup operations admit I8/I16/I64 and F16 values.
  LOOM_SPIRV_FEATURE_ATOM_SUBGROUP_EXTENDED_TYPES = 44,
  // Subgroup indexed and XOR shuffle operations.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_SHUFFLE = 45,
  // Subgroup up and down shuffle operations.
  LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE = 46,
  // SPV_KHR_integer_dot_product operations.
  LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT = 47,
  // Integer dots admit all native integer vector types.
  LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT_INPUT_ALL = 48,
  // Integer dots admit four-byte vectors.
  LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT_INPUT4X8_BIT = 49,
  // Integer dots admit four bytes packed in an i32.
  LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT_INPUT4X8_BIT_PACKED = 50,
  // Correctly rounded 16-bit fused multiply-add.
  LOOM_SPIRV_FEATURE_ATOM_FMA_FLOAT16 = 51,
  // Correctly rounded 32-bit fused multiply-add.
  LOOM_SPIRV_FEATURE_ATOM_FMA_FLOAT32 = 52,
  // Correctly rounded 64-bit fused multiply-add.
  LOOM_SPIRV_FEATURE_ATOM_FMA_FLOAT64 = 53,
  // Per-instruction floating-point semantics.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT_CONTROLS2 = 54,
  // F16 DenormPreserve with any required companion-width modes.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT16_DENORM_PRESERVE = 55,
  // F64 DenormPreserve with any required companion-width modes.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT64_DENORM_PRESERVE = 56,
  // F16 RoundingModeRTE with any required companion-width modes.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT16_ROUNDING_RTE = 57,
  // F64 RoundingModeRTE with any required companion-width modes.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT64_ROUNDING_RTE = 58,
  // DenormPreserve requires the mode on all floating-point widths.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT_ALL_DENORM_PRESERVE = 59,
  // RoundingModeRTE requires the mode on all floating-point widths.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT_ALL_ROUNDING_RTE = 60,

  // Explicit byte layout of Workgroup storage.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR = 61,
  // 8-bit storage in explicitly laid out Workgroup blocks.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8BIT_ACCESS_KHR = 62,
  // 16-bit storage in explicitly laid out Workgroup blocks.
  LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR =
      63,

  // Native F32-to-F16 conversion preserves intermediate rounding.
  LOOM_SPIRV_FEATURE_ATOM_FLOAT32_TO_FLOAT16_CONVERSION = 64,

  // Number of feature atom enum slots.
  LOOM_SPIRV_FEATURE_ATOM_COUNT = 65,
} loom_spirv_feature_atom_t;

// Bitset of loom_spirv_feature_atom_t values. Identifiers 1..63 retain their
// corresponding bits; identifier 64 uses bit 0. UNKNOWN has no bit.
typedef uint64_t loom_spirv_feature_bits_t;

typedef enum loom_spirv_feature_bit_e {
  // Target enables Vulkan shader-module baseline.
  LOOM_SPIRV_FEATURE_VULKAN_SHADER = UINT64_C(1)
                                     << LOOM_SPIRV_FEATURE_ATOM_VULKAN_SHADER,
  // Target enables SPV_KHR_physical_storage_buffer support.
  LOOM_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_PHYSICAL_STORAGE_BUFFER,
  // Target enables 16-bit floating-point scalar support.
  LOOM_SPIRV_FEATURE_FLOAT16 = UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT16,
  // Target enables 64-bit floating-point scalar support.
  LOOM_SPIRV_FEATURE_FLOAT64 = UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT64,
  // Target enables 8-bit integer scalar support.
  LOOM_SPIRV_FEATURE_INT8 = UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_INT8,
  // Target enables 16-bit integer scalar support.
  LOOM_SPIRV_FEATURE_INT16 = UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_INT16,
  // Target enables 8-bit storage-buffer access support.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_8BIT_ACCESS,
  // Target enables 16-bit storage-buffer access support.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_16BIT_ACCESS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_16BIT_ACCESS,
  // Target enables SPV_NV_cooperative_vector support.
  LOOM_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_COOPERATIVE_VECTOR_NV,
  // Target enables SPV_NV_cooperative_vector training-operation support.
  LOOM_SPIRV_FEATURE_COOPERATIVE_VECTOR_TRAINING_NV =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_COOPERATIVE_VECTOR_TRAINING_NV,
  // Target enables SPV_KHR_cooperative_matrix support.
  LOOM_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_COOPERATIVE_MATRIX_KHR,
  // Target enables SPV_KHR_bfloat16 scalar type support.
  LOOM_SPIRV_FEATURE_BFLOAT16_TYPE_KHR =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_BFLOAT16_TYPE_KHR,
  // Target enables SPV_KHR_bfloat16 dot-product support.
  LOOM_SPIRV_FEATURE_BFLOAT16_DOT_PRODUCT_KHR =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_BFLOAT16_DOT_PRODUCT_KHR,
  // Target enables SPV_KHR_bfloat16 cooperative-matrix support.
  LOOM_SPIRV_FEATURE_BFLOAT16_COOPERATIVE_MATRIX_KHR =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_BFLOAT16_COOPERATIVE_MATRIX_KHR,
  // Target enables 64-bit integer scalar support.
  LOOM_SPIRV_FEATURE_INT64 = UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_INT64,
  // Target enables Vulkan memory-model Device scope support.
  LOOM_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
  // Target enables 64-bit integer atomics in storage-buffer memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_INT64_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_INT64_ATOMICS,
  // Target enables 64-bit integer atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_INT64_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_INT64_ATOMICS,
  // Target enables 16-bit floating-point basic atomics in storage-buffer
  // memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT16_ATOMICS,
  // Target enables 16-bit floating-point basic atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT16_ATOMICS,
  // Target enables 16-bit floating-point atomic add in storage-buffer memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMIC_ADD =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT16_ATOMIC_ADD,
  // Target enables 16-bit floating-point atomic add in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMIC_ADD =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT16_ATOMIC_ADD,
  // Target enables 32-bit floating-point basic atomics in storage-buffer
  // memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT32_ATOMICS,
  // Target enables 32-bit floating-point basic atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT32_ATOMICS,
  // Target enables 32-bit floating-point atomic add in storage-buffer memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMIC_ADD =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT32_ATOMIC_ADD,
  // Target enables 32-bit floating-point atomic add in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMIC_ADD =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT32_ATOMIC_ADD,
  // Target enables 64-bit floating-point basic atomics in storage-buffer
  // memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT64_ATOMICS,
  // Target enables 64-bit floating-point basic atomics in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMICS =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT64_ATOMICS,
  // Target enables 64-bit floating-point atomic add in storage-buffer memory.
  LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMIC_ADD =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_STORAGE_BUFFER_FLOAT64_ATOMIC_ADD,
  // Target enables 64-bit floating-point atomic add in workgroup memory.
  LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMIC_ADD =
      UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_FLOAT64_ATOMIC_ADD,
} loom_spirv_feature_bit_t;

// Target enables core subgroup operations and subgroup memory scope.
// This atom occupies bit 31, which cannot be represented by a C enum on
// implementations with a 32-bit signed enum representation.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM)

// Target supports F32 DenormPreserve with any required companion modes.
#define LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT32_DENORM_PRESERVE)

// Target enables subgroup ballot operations.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_BALLOT \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_BALLOT)

// Target can select F16/F64 DenormPreserve modes together, including F32 when
// required.
#define LOOM_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT16_64_DENORM_PRESERVE)

// Target supports paired F16/F64 RoundingModeRTE with required companions.
#define LOOM_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT16_64_ROUNDING_RTE)

// Target supports F32 RoundingModeRTE with any required companion modes.
#define LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT32_ROUNDING_RTE)

// Target enables F16 SignedZeroInfNanPreserve execution mode.
#define LOOM_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE)

// Target enables F32 SignedZeroInfNanPreserve execution mode.
#define LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE)

// Target enables F64 SignedZeroInfNanPreserve execution mode.
#define LOOM_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE)

// Target native F64-to-F16 conversion satisfies the scalar.fptrunc contract.
#define LOOM_SPIRV_FEATURE_FLOAT64_TO_FLOAT16_CONVERSION \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT64_TO_FLOAT16_CONVERSION)

// Target enables boolean votes over active subgroup invocations.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_VOTE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_VOTE)

// Target enables arithmetic reductions over active subgroup invocations.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_ARITHMETIC \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_ARITHMETIC)

// Target enables contiguous power-of-two subgroup arithmetic clusters.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_CLUSTERED \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_CLUSTERED)

// Logical Vulkan device enables shaderSubgroupExtendedTypes.
#define LOOM_SPIRV_FEATURE_SUBGROUP_EXTENDED_TYPES \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_SUBGROUP_EXTENDED_TYPES)

// Target enables subgroup indexed and XOR shuffle operations.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_SHUFFLE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_SHUFFLE)

// Target enables subgroup up and down shuffle operations.
#define LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE)

// Target enables SPV_KHR_integer_dot_product operations.
#define LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT)

// Target admits integer dot products of all native integer vector types.
#define LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT_ALL \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT_INPUT_ALL)

// Target admits integer dot products of four-byte vectors.
#define LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT_INPUT4X8_BIT)

// Target admits integer dot products of four bytes packed in an i32.
#define LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT_PACKED \
  (UINT64_C(1)                                                     \
   << LOOM_SPIRV_FEATURE_ATOM_INTEGER_DOT_PRODUCT_INPUT4X8_BIT_PACKED)

// Target enables correctly rounded 16-bit fused multiply-add.
#define LOOM_SPIRV_FEATURE_FMA_FLOAT16 \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FMA_FLOAT16)

// Target enables correctly rounded 32-bit fused multiply-add.
#define LOOM_SPIRV_FEATURE_FMA_FLOAT32 \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FMA_FLOAT32)

// Target enables correctly rounded 64-bit fused multiply-add.
#define LOOM_SPIRV_FEATURE_FMA_FLOAT64 \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FMA_FLOAT64)

// Target enables per-instruction floating-point semantics.
#define LOOM_SPIRV_FEATURE_FLOAT_CONTROLS2 \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT_CONTROLS2)

// F16 DenormPreserve with any required companion-width modes.
#define LOOM_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT16_DENORM_PRESERVE)

// F64 DenormPreserve with any required companion-width modes.
#define LOOM_SPIRV_FEATURE_FLOAT64_DENORM_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT64_DENORM_PRESERVE)

// F16 RoundingModeRTE with any required companion-width modes.
#define LOOM_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT16_ROUNDING_RTE)

// F64 RoundingModeRTE with any required companion-width modes.
#define LOOM_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT64_ROUNDING_RTE)

// DenormPreserve requires the mode on all floating-point widths.
#define LOOM_SPIRV_FEATURE_FLOAT_ALL_DENORM_PRESERVE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT_ALL_DENORM_PRESERVE)

// RoundingModeRTE requires the mode on all floating-point widths.
#define LOOM_SPIRV_FEATURE_FLOAT_ALL_ROUNDING_RTE \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_FLOAT_ALL_ROUNDING_RTE)

// Explicit byte layout of Workgroup storage.
#define LOOM_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR \
  (UINT64_C(1) << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR)

// 8-bit storage in explicitly laid out Workgroup blocks.
#define LOOM_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8BIT_ACCESS_KHR \
  (UINT64_C(1)                                                              \
   << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8BIT_ACCESS_KHR)

// 16-bit storage in explicitly laid out Workgroup blocks.
#define LOOM_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR \
  (UINT64_C(1)                                                               \
   << LOOM_SPIRV_FEATURE_ATOM_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR)

// Native F32-to-F16 conversion preserves intermediate rounding.
#define LOOM_SPIRV_FEATURE_FLOAT32_TO_FLOAT16_CONVERSION UINT64_C(1)

// Feature bits known by the SPIR-V target package.
#define LOOM_SPIRV_FEATURE_KNOWN_BITS                                         \
  (LOOM_SPIRV_FEATURE_VULKAN_SHADER |                                         \
   LOOM_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER | LOOM_SPIRV_FEATURE_FLOAT16 |  \
   LOOM_SPIRV_FEATURE_FLOAT64 | LOOM_SPIRV_FEATURE_INT8 |                     \
   LOOM_SPIRV_FEATURE_INT16 | LOOM_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS | \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_16BIT_ACCESS |                           \
   LOOM_SPIRV_FEATURE_COOPERATIVE_VECTOR_NV |                                 \
   LOOM_SPIRV_FEATURE_COOPERATIVE_VECTOR_TRAINING_NV |                        \
   LOOM_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR |                                \
   LOOM_SPIRV_FEATURE_BFLOAT16_TYPE_KHR |                                     \
   LOOM_SPIRV_FEATURE_BFLOAT16_DOT_PRODUCT_KHR |                              \
   LOOM_SPIRV_FEATURE_BFLOAT16_COOPERATIVE_MATRIX_KHR |                       \
   LOOM_SPIRV_FEATURE_INT64 |                                                 \
   LOOM_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE |                      \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_INT64_ATOMICS |                          \
   LOOM_SPIRV_FEATURE_WORKGROUP_INT64_ATOMICS |                               \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMICS |                        \
   LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMICS |                             \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT16_ATOMIC_ADD |                     \
   LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT16_ATOMIC_ADD |                          \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMICS |                        \
   LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMICS |                             \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT32_ATOMIC_ADD |                     \
   LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT32_ATOMIC_ADD |                          \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMICS |                        \
   LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMICS |                             \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_FLOAT64_ATOMIC_ADD |                     \
   LOOM_SPIRV_FEATURE_WORKGROUP_FLOAT64_ATOMIC_ADD |                          \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM |                                     \
   LOOM_SPIRV_FEATURE_FLOAT32_DENORM_PRESERVE |                               \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_BALLOT |                              \
   LOOM_SPIRV_FEATURE_FLOAT16_64_DENORM_PRESERVE |                            \
   LOOM_SPIRV_FEATURE_FLOAT16_64_ROUNDING_RTE |                               \
   LOOM_SPIRV_FEATURE_FLOAT32_ROUNDING_RTE |                                  \
   LOOM_SPIRV_FEATURE_FLOAT16_SIGNED_ZERO_INF_NAN_PRESERVE |                  \
   LOOM_SPIRV_FEATURE_FLOAT32_SIGNED_ZERO_INF_NAN_PRESERVE |                  \
   LOOM_SPIRV_FEATURE_FLOAT64_SIGNED_ZERO_INF_NAN_PRESERVE |                  \
   LOOM_SPIRV_FEATURE_FLOAT64_TO_FLOAT16_CONVERSION |                         \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_VOTE |                                \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_ARITHMETIC |                          \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_CLUSTERED |                           \
   LOOM_SPIRV_FEATURE_SUBGROUP_EXTENDED_TYPES |                               \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_SHUFFLE |                             \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE |                    \
   LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT |                                   \
   LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT_ALL |                         \
   LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT |                      \
   LOOM_SPIRV_FEATURE_INTEGER_DOT_PRODUCT_INPUT4X8_BIT_PACKED |               \
   LOOM_SPIRV_FEATURE_FMA_FLOAT16 | LOOM_SPIRV_FEATURE_FMA_FLOAT32 |          \
   LOOM_SPIRV_FEATURE_FMA_FLOAT64 | LOOM_SPIRV_FEATURE_FLOAT_CONTROLS2 |      \
   LOOM_SPIRV_FEATURE_FLOAT16_DENORM_PRESERVE |                               \
   LOOM_SPIRV_FEATURE_FLOAT64_DENORM_PRESERVE |                               \
   LOOM_SPIRV_FEATURE_FLOAT16_ROUNDING_RTE |                                  \
   LOOM_SPIRV_FEATURE_FLOAT64_ROUNDING_RTE |                                  \
   LOOM_SPIRV_FEATURE_FLOAT_ALL_DENORM_PRESERVE |                             \
   LOOM_SPIRV_FEATURE_FLOAT_ALL_ROUNDING_RTE |                                \
   LOOM_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_KHR |                  \
   LOOM_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_8BIT_ACCESS_KHR |      \
   LOOM_SPIRV_FEATURE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_16BIT_ACCESS_KHR |     \
   LOOM_SPIRV_FEATURE_FLOAT32_TO_FLOAT16_CONVERSION)

// Feature bits unconditionally required by Vulkan 1.3 BDA HAL modules.
#define LOOM_SPIRV_FEATURE_MODULE_VULKAN_1_3_BDA_BASELINE \
  (LOOM_SPIRV_FEATURE_VULKAN_SHADER |                     \
   LOOM_SPIRV_FEATURE_PHYSICAL_STORAGE_BUFFER)

// Features that require the Vulkan memory model after dependency closure.
#define LOOM_SPIRV_FEATURE_REQUIRES_VULKAN_MEMORY_MODEL \
  (LOOM_SPIRV_FEATURE_COOPERATIVE_MATRIX_KHR |          \
   LOOM_SPIRV_FEATURE_VULKAN_MEMORY_MODEL_DEVICE_SCOPE)

// Feature bits available in the built-in Vulkan 1.3 BDA target profile.
#define LOOM_SPIRV_FEATURE_PROFILE_VULKAN_1_3_BDA                             \
  (LOOM_SPIRV_FEATURE_MODULE_VULKAN_1_3_BDA_BASELINE |                        \
   LOOM_SPIRV_FEATURE_STORAGE_BUFFER_8BIT_ACCESS | LOOM_SPIRV_FEATURE_INT64 | \
   LOOM_SPIRV_FEATURE_GROUP_NON_UNIFORM)

// Maximum number of OpExtension rows emitted by all modeled atoms.
#define LOOM_SPIRV_FEATURE_MAX_EXTENSION_COUNT 14
// Maximum number of OpCapability rows emitted by all modeled atoms.
#define LOOM_SPIRV_FEATURE_MAX_CAPABILITY_COUNT 40
// Maximum number of opcode rows exposed by all modeled atoms.
#define LOOM_SPIRV_FEATURE_MAX_OPCODE_COUNT 38
// Maximum number of storage-class rows exposed by all modeled atoms.
#define LOOM_SPIRV_FEATURE_MAX_STORAGE_CLASS_COUNT 1
// Maximum number of decoration rows exposed by all modeled atoms.
#define LOOM_SPIRV_FEATURE_MAX_DECORATION_COUNT 2

typedef struct loom_spirv_feature_atom_descriptor_t {
  // Stable feature atom selected by target profile bits.
  loom_spirv_feature_atom_t atom;
  // Stable feature atom name for diagnostics.
  iree_string_view_t name;
  // Transitive atom dependencies that must also be selected.
  loom_spirv_feature_bits_t required_atom_bits;
  // Minimum SPIR-V binary version required by this atom.
  uint32_t minimum_spirv_version;
  // Addressing model after this atom is selected.
  loom_spirv_addressing_model_t addressing_model;
  // Memory model after this atom is selected.
  loom_spirv_memory_model_t memory_model;
  // OpExtension string rows owned by this atom.
  const iree_string_view_t* extension_names;
  // Number of entries in |extension_names|.
  uint8_t extension_count;
  // OpCapability numeric rows owned by this atom.
  const uint32_t* capabilities;
  // Number of entries in |capabilities|.
  uint8_t capability_count;
  // Opcode rows owned by this atom.
  const uint32_t* opcodes;
  // Number of entries in |opcodes|.
  uint8_t opcode_count;
  // Storage-class rows owned by this atom.
  const uint32_t* storage_classes;
  // Number of entries in |storage_classes|.
  uint8_t storage_class_count;
  // Decoration rows owned by this atom.
  const uint32_t* decorations;
  // Number of entries in |decorations|.
  uint8_t decoration_count;
} loom_spirv_feature_atom_descriptor_t;

typedef struct loom_spirv_feature_set_t {
  // Selected feature atom bits.
  loom_spirv_feature_bits_t atom_bits;
  // Minimum SPIR-V binary version required by selected atoms.
  uint32_t minimum_spirv_version;
  // Selected module addressing model.
  loom_spirv_addressing_model_t addressing_model;
  // Selected module memory model.
  loom_spirv_memory_model_t memory_model;
  // Deterministic OpExtension rows.
  iree_string_view_t extension_names[LOOM_SPIRV_FEATURE_MAX_EXTENSION_COUNT];
  // Number of entries in |extension_names|.
  uint8_t extension_count;
  // Deterministic OpCapability rows.
  uint32_t capabilities[LOOM_SPIRV_FEATURE_MAX_CAPABILITY_COUNT];
  // Number of entries in |capabilities|.
  uint8_t capability_count;
  // Deterministic opcode rows.
  uint32_t opcodes[LOOM_SPIRV_FEATURE_MAX_OPCODE_COUNT];
  // Number of entries in |opcodes|.
  uint8_t opcode_count;
  // Deterministic storage-class rows.
  uint32_t storage_classes[LOOM_SPIRV_FEATURE_MAX_STORAGE_CLASS_COUNT];
  // Number of entries in |storage_classes|.
  uint8_t storage_class_count;
  // Deterministic decoration rows.
  uint32_t decorations[LOOM_SPIRV_FEATURE_MAX_DECORATION_COUNT];
  // Number of entries in |decorations|.
  uint8_t decoration_count;
} loom_spirv_feature_set_t;

// Returns the direct feature bit for |atom|, or zero for unknown atoms.
loom_spirv_feature_bits_t loom_spirv_feature_atom_bit(
    loom_spirv_feature_atom_t atom);

// Returns the atom at the lowest set bit, or UNKNOWN for an empty set.
loom_spirv_feature_atom_t loom_spirv_feature_bits_first_atom(
    loom_spirv_feature_bits_t bits);

// Returns the descriptor for |atom|, or NULL when |atom| is unknown.
const loom_spirv_feature_atom_descriptor_t* loom_spirv_feature_atom_descriptor(
    loom_spirv_feature_atom_t atom);

// Returns the stable diagnostic spelling for |atom|.
iree_string_view_t loom_spirv_feature_atom_name(loom_spirv_feature_atom_t atom);

// Returns the feature atoms currently modeled by this target package.
loom_spirv_feature_bits_t loom_spirv_known_feature_bits(void);

// Includes companion-width modes required by the target's floating environment.
// Selection has already established that every requested mode is available.
loom_spirv_feature_bits_t loom_spirv_feature_bits_with_float_modes(
    loom_spirv_feature_bits_t required, loom_spirv_feature_bits_t available);

// Includes the generated transitive dependencies of every selected atom.
// Unknown bits are preserved; target admission owns validation.
loom_spirv_feature_bits_t loom_spirv_feature_bits_with_dependencies(
    loom_spirv_feature_bits_t atom_bits);

// Returns true when |feature_set| contains |atom|.
bool loom_spirv_feature_set_has_atom(
    const loom_spirv_feature_set_t* feature_set,
    loom_spirv_feature_atom_t atom);

// Prepares a deterministic feature-set view including generated dependencies.
// The shader baseline uses |preferred_model| unless a feature requires the
// Vulkan model. UNSPECIFIED uses the model declared by the feature catalog.
void loom_spirv_feature_set_prepare(
    loom_spirv_feature_bits_t requested_atom_bits,
    loom_spirv_memory_model_t preferred_model,
    loom_spirv_feature_set_t* out_feature_set);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // LOOM_TARGET_ARCH_SPIRV_FEATURES_H_
