// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "libamdf/src/gpu/umd/kfd/target/user_queue.h"

#include <utility>

#include "gtest/gtest.h"
#include "libamdf/src/gpu/umd/kfd/topology.h"

namespace {

// Passive queue discovery has native topology but no activated address domain.
static amdf_gpu_kfd_topology_t MakeTopology() {
  amdf_gpu_kfd_topology_t topology = {};
  topology.properties.gfx_ip = {11, 5, 1};
  topology.gc_ip = {11, 5, 1, true};
  topology.properties.compute.wavefront_size = 32;
  topology.properties.compute.compute_unit_count = 2;
  topology.properties.compute.maximum_wave_count_per_compute_unit = 32;
  topology.properties.compute.maximum_scratch_wave_count_per_compute_unit = 32;
  topology.properties.compute.local_data_share_byte_length = 65536;
  topology.properties.topology.xcc_count = 1;
  topology.properties.topology.shader_engine_count_per_xcc = 1;
  topology.compute_queue_count = 8;
  topology.sdma.engine_count = 1;
  topology.sdma.queue_count_per_engine = 6;
  topology.sdma.ip = {6, 1, 1, true};
  topology.context_save_restore_byte_length = 4096;
  topology.control_stack_byte_length = 4096;
  topology.properties.execution_resources =
      amdf_gpu_kfd_topology_execution_resources(&topology);
  return topology;
}

TEST(KfdTargetUserQueueTest, LiveMemoryFactsDeterminePlacementAndPublication) {
  auto topology = MakeTopology();
  amdf_gpu_kfd_user_queue_plans_t plans;
  for (unsigned mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    topology.integrated = mode == 1;
    topology.vram.total_byte_length = mode == 2 ? UINT64_C(1) << 30 : 0;
    topology.vram.visible_byte_length = topology.vram.total_byte_length;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 3u);
    for (uint32_t i = 0; i < plans.count; ++i) {
      const auto command_type = plans.values[i].family.command_type;
      SCOPED_TRACE(command_type);
      const auto placement = amdf_gpu_kfd_target_user_queue_placement(
          &topology, 4096, command_type);
      EXPECT_EQ(plans.values[i].family.priority_capabilities,
                AMDF_QUEUE_PRIORITY_CAPABILITY_LOW |
                    AMDF_QUEUE_PRIORITY_CAPABILITY_NORMAL |
                    AMDF_QUEUE_PRIORITY_CAPABILITY_HIGH);
      EXPECT_EQ(plans.values[i].ring.placement,
                AMDF_QUEUE_PLACEMENT_HOST_LOCAL);
      EXPECT_EQ((plans.values[i].family.user_queue_capabilities &
                 AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION) != 0,
                mode == 2 && command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
      EXPECT_EQ(plans.values[i].ring.host_publish_fence,
                AMDF_HOST_CACHE_FENCE_NONE);
      EXPECT_EQ(placement.placement_capabilities,
                AMDF_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL |
                    (mode ? AMDF_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL : 0));
      EXPECT_EQ(placement.host_publication[AMDF_QUEUE_PLACEMENT_DEFAULT],
                AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN);
      EXPECT_EQ(placement.host_publication[AMDF_QUEUE_PLACEMENT_HOST_LOCAL],
                AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN);
      EXPECT_EQ(placement.host_publication[AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL],
                mode == 0 ? AMDF_QUEUE_HOST_PUBLICATION_FLAG_UNKNOWN
                : mode == 1 || command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL
                    ? AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN
                    : AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN |
                          AMDF_QUEUE_HOST_PUBLICATION_FLAG_DEVICE_READ |
                          AMDF_QUEUE_HOST_PUBLICATION_FLAG_KERNEL_CALL);
    }
  }
  topology.vram.visible_byte_length /= 2;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  for (uint32_t i = 0; i < plans.count; ++i) {
    EXPECT_EQ(plans.values[i].family.user_queue_capabilities &
                  AMDF_USER_QUEUE_CAPABILITY_HOST_NON_TEMPORAL_PUBLICATION,
              0u);
  }
  for (const auto command_type :
       {AMDF_QUEUE_COMMAND_TYPE_GPU_PM4, AMDF_QUEUE_COMMAND_TYPE_GPU_AQL,
        AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA}) {
    EXPECT_EQ(
        amdf_gpu_kfd_target_user_queue_placement(&topology, 4096, command_type)
            .placement_capabilities,
        AMDF_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL);
  }
}

TEST(KfdTargetUserQueueTest,
     CooperativeAdmissionRequiresModernTargetAndNativeScheduling) {
  const struct {
    // Compiler target, with two decimal digits for minor and stepping.
    uint32_t target;
    // Native GC identity; CDNA's GC revision differs from its compiler target.
    amdf_gpu_kfd_ip_version_t gc_ip;
    // Qualified cooperative scheduling for this target and native writer.
    bool cooperative;
  } cases[] = {
      {90010, {9, 0, 10, true}, false},   {90400, {9, 4, 0, true}, false},
      {90401, {9, 4, 2, true}, false},    {90402, {9, 4, 3, true}, true},
      {90402, {9, 4, 4, true}, true},     {90500, {9, 5, 0, true}, true},
      {100100, {10, 1, 0, true}, false},  {100300, {10, 3, 0, true}, false},
      {110000, {11, 0, 0, true}, true},   {110003, {11, 0, 3, true}, true},
      {110500, {11, 5, 0, true}, true},   {110501, {11, 5, 1, true}, true},
      {110501, {11, 5, 1, false}, false}, {120001, {12, 0, 1, true}, false},
      {120100, {12, 1, 0, true}, false},  {120500, {12, 5, 0, true}, false},
  };
  for (const auto& test : cases) {
    SCOPED_TRACE(test.target);
    SCOPED_TRACE(test.gc_ip.exact);
    for (uint32_t resource_count : {0u, 64u}) {
      SCOPED_TRACE(resource_count);
      auto topology = MakeTopology();
      topology.gc_ip = test.gc_ip;
      topology.properties.gfx_ip = {
          test.target / 10000, (test.target / 100) % 100, test.target % 100};
      topology.properties.compute.wavefront_size =
          topology.properties.gfx_ip.major == 9 ? 64 : 32;
      topology.global_wave_sync_count = resource_count;
      amdf_gpu_kfd_user_queue_plans_t plans;
      amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                      &plans);
      for (uint32_t i = 0; i < plans.count; ++i) {
        const auto& family = plans.values[i].family;
        const bool supported = test.cooperative && resource_count != 0 &&
                               (family.roles & AMDF_QUEUE_ROLE_COMPUTE) != 0;
        EXPECT_EQ((family.user_queue_capabilities &
                   AMDF_USER_QUEUE_CAPABILITY_COOPERATIVE_DISPATCH) != 0,
                  supported);
      }
    }
  }
}

TEST(KfdTargetUserQueueTest, KeepsSupportedPlansDense) {
  amdf_gpu_kfd_topology_t topology = MakeTopology();
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 3u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
  EXPECT_EQ(plans.values[1].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
  EXPECT_EQ(plans.values[1].family.user_queue_capabilities,
            AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER |
                AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER |
                AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION);
  EXPECT_EQ(plans.values[2].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);

  EXPECT_EQ(plans.values[2].family.format_features,
            AMDF_GPU_SDMA_FORMAT_FEATURE_FENCE_MEMORY_TYPE |
                AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR |
                AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT |
                AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT_EXTENDED_Z);
  EXPECT_EQ(plans.values[2].family.roles,
            AMDF_QUEUE_ROLE_TRANSFER | AMDF_QUEUE_ROLE_CACHE_CONTROL);
  EXPECT_EQ(plans.values[2].family.cache_operations,
            AMDF_CACHE_OPERATIONS_RELEASE_TO_SYSTEM |
                AMDF_CACHE_OPERATIONS_ACQUIRE_FROM_SYSTEM);
  EXPECT_EQ(plans.values[2].family.cache_transition_kinds,
            AMDF_CACHE_TRANSITION_KINDS_GLOBAL);

  topology.compute_queue_count = 0;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 1u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);

  topology = MakeTopology();
  topology.sdma.engine_count = 0;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
  EXPECT_EQ(plans.values[1].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);

  topology.properties.gfx_ip.major = 0;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  EXPECT_EQ(plans.count, 0u);
}

TEST(KfdTargetUserQueueTest, ExposesBothComputeLanguagesOnRdna) {
  for (const auto [target, fresh_kernargs] : {std::pair{110000u, true},
                                              {110001u, true},
                                              {110002u, true},
                                              {110003u, true},
                                              {110500u, true},
                                              {110501u, true},
                                              {110502u, true},
                                              {110503u, true},
                                              {110504u, true},
                                              {110700u, false},
                                              {110701u, false},
                                              {110702u, false},
                                              {120000u, false},
                                              {120001u, false},
                                              {120500u, false},
                                              {120501u, false}}) {
    SCOPED_TRACE(target);
    auto topology = MakeTopology();
    topology.properties.gfx_ip = {target / 10000, (target / 100) % 100,
                                  target % 100};
    if (target >= 120500) {
      topology.gc_ip = {12, 1, 0, true};
    }
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 3u);
    EXPECT_EQ(plans.values[0].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
    EXPECT_EQ(plans.values[1].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(
        plans.values[1].family.format_features,
        AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS |
            AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE |
            (fresh_kernargs ? AMDF_GPU_AQL_FORMAT_FEATURE_FRESH_KERNARG_ACQUIRE
                            : 0));
    EXPECT_NE(plans.values[1].family.roles & AMDF_QUEUE_ROLE_TRANSFER, 0u);
    EXPECT_EQ(plans.values[2].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
    for (uint32_t i = 0; i < plans.count; ++i) {
      const auto& plan = plans.values[i];
      EXPECT_EQ(plan.family.minimum_ring_byte_length, 4096u);
      EXPECT_EQ(plan.family.maximum_ring_byte_length, UINT64_C(1) << 31);
      EXPECT_EQ(plan.family.ring_byte_length_alignment, 4096u);
      EXPECT_EQ(plan.ring.primary_byte_length, 4096u);
      EXPECT_EQ(plan.ring.storage.byte_length, 4096u);
      EXPECT_EQ(plan.control.read_index_mask,
                i == 0 ? UINT64_C(1023) : UINT64_MAX);
    }
  }
}

TEST(KfdTargetUserQueueTest, CdnaDoesNotAdvertisePm4) {
  for (uint32_t target : {90010u, 90400u, 90401u, 90402u, 90500u}) {
    SCOPED_TRACE(target);
    auto topology = MakeTopology();
    topology.properties.gfx_ip = {target / 10000, (target / 100) % 100,
                                  target % 100};
    topology.properties.compute.wavefront_size = 64;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 2u);
    EXPECT_EQ(plans.values[0].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(
        plans.values[0].family.format_features,
        AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS |
            AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE |
            AMDF_GPU_AQL_FORMAT_FEATURE_FRESH_KERNARG_ACQUIRE |
            (target == 90010u ? 0 : AMDF_GPU_AQL_FORMAT_FEATURE_BARRIER_VALUE));
    EXPECT_NE(plans.values[0].family.roles & AMDF_QUEUE_ROLE_TRANSFER, 0u);
    EXPECT_EQ(plans.values[1].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
  }
}

TEST(KfdTargetUserQueueTest, AqlCarrierExposesMecAtomicEncodings) {
  constexpr amdf_atomic_operations_t kOperations =
      AMDF_ATOMIC_OPERATION_WAIT | AMDF_ATOMIC_OPERATION_STORE |
      AMDF_ATOMIC_OPERATION_ADD | AMDF_ATOMIC_OPERATION_SUBTRACT |
      AMDF_ATOMIC_OPERATION_AND | AMDF_ATOMIC_OPERATION_OR |
      AMDF_ATOMIC_OPERATION_XOR;
  constexpr amdf_atomic_wait_conditions_t kConditions =
      AMDF_ATOMIC_WAIT_CONDITION_EQUAL | AMDF_ATOMIC_WAIT_CONDITION_NOT_EQUAL |
      AMDF_ATOMIC_WAIT_CONDITION_UNSIGNED_GREATER_EQUAL;
  for (uint32_t target : {90010u, 90400u, 90401u, 90402u, 90500u, 110000u,
                          110501u, 120000u, 120500u}) {
    SCOPED_TRACE(target);
    auto topology = MakeTopology();
    topology.properties.gfx_ip = {target / 10000, (target / 100) % 100,
                                  target % 100};
    topology.gc_ip = {target / 10000, target == 120500u ? 1u : 0u, 0, true};
    topology.properties.compute.wavefront_size = target < 100000u ? 64 : 32;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    uint32_t aql_count = 0;
    for (uint32_t i = 0; i < plans.count; ++i) {
      const auto& family = plans.values[i].family;
      if (family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
        continue;
      }
      ++aql_count;
      EXPECT_NE(family.roles & AMDF_QUEUE_ROLE_ATOMIC, 0u);
      const auto& atomics = family.atomic_capabilities;
      EXPECT_EQ(atomics.operations_32, kOperations);
      EXPECT_EQ(atomics.operations_64, kOperations);
      EXPECT_EQ(atomics.operations_without_dispatch_32, kOperations);
      EXPECT_EQ(atomics.operations_without_dispatch_64, kOperations);
      EXPECT_EQ(atomics.wait_conditions_32, kConditions);
      EXPECT_EQ(atomics.wait_conditions_64, kConditions);
    }
    EXPECT_EQ(aql_count, 1u);
  }
}

TEST(KfdTargetUserQueueTest, AqlPreservesQualifiedScalarReservations) {
  const amdf_queue_format_features_t cases[] = {
      0, AMDF_GPU_AQL_FORMAT_FEATURE_SGPR_TRAP_RESERVE_16,
      AMDF_GPU_AQL_FORMAT_FEATURE_SGPR_TRAP_RESERVE_0};
  for (amdf_queue_format_features_t features : cases) {
    auto topology = MakeTopology();
    topology.properties.gfx_ip = {9, 4, 2};
    topology.properties.compute.wavefront_size = 64;
    topology.aql_scalar_register_features = features;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 2u);
    EXPECT_EQ(plans.values[0].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(plans.values[0].family.format_features &
                  (AMDF_GPU_AQL_FORMAT_FEATURE_SGPR_TRAP_RESERVE_16 |
                   AMDF_GPU_AQL_FORMAT_FEATURE_SGPR_TRAP_RESERVE_0),
              features);
  }
}

TEST(KfdTargetUserQueueTest, Pm4TrapRequirementsFollowNativeGcIdentity) {
  struct Case {
    // Compiler target reported by KFD, distinct from native GC revision.
    uint32_t target;
    // Exact IP discovery identity used by KFD's trap policy.
    amdf_gpu_kfd_ip_version_t gc_ip;
    // Required native PM4 shader-register settings.
    amdf_queue_format_features_t features;
  };
  constexpr auto kTrap = AMDF_GPU_PM4_FORMAT_FEATURE_COMPUTE_TRAP_PRESENT;
  constexpr auto kPriv = AMDF_GPU_PM4_FORMAT_FEATURE_COMPUTE_PRIV;
  constexpr Case kCases[] = {
      {110000, {11, 0, 0, true}, kTrap | kPriv},
      {110003, {11, 0, 1, true}, kTrap | kPriv},
      {110002, {11, 0, 2, true}, kTrap | kPriv},
      {110001, {11, 0, 3, true}, kTrap | kPriv},
      {110003, {11, 0, 4, true}, kTrap},
      {110500, {11, 5, 0, true}, kTrap},
      {110501, {11, 5, 1, true}, kTrap},
      {110502, {11, 5, 2, true}, kTrap},
      {110503, {11, 5, 3, true}, kTrap},
      {110504, {11, 5, 4, true}, kTrap},
      {110504, {11, 5, 6, true}, kTrap},
      {110700, {11, 7, 0, true}, kTrap},
      {110701, {11, 7, 1, true}, kTrap},
      {110702, {11, 7, 2, true}, kTrap},
      {120000, {12, 0, 0, true}, 0},
      {120001, {12, 0, 1, true}, 0},
      {120500, {12, 1, 0, true}, 0},
      {120501, {12, 1, 1, true}, 0},
  };
  for (const auto& test : kCases) {
    SCOPED_TRACE(test.target);
    SCOPED_TRACE(test.gc_ip.revision);
    auto topology = MakeTopology();
    topology.properties.gfx_ip = {test.target / 10000,
                                  (test.target / 100) % 100, test.target % 100};
    topology.gc_ip = test.gc_ip;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 3u);
    EXPECT_EQ(plans.values[0].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
    EXPECT_EQ(plans.values[0].family.format_features,
              AMDF_GPU_PM4_FORMAT_FEATURE_ACQUIRE_MEM_GCR |
                  AMDF_GPU_PM4_FORMAT_FEATURE_DISPATCH_SCRATCH | test.features);
    EXPECT_EQ(plans.values[1].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(plans.values[1].family.format_features &
                  ~AMDF_GPU_AQL_FORMAT_FEATURE_FRESH_KERNARG_ACQUIRE,
              AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS |
                  AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE);
  }
}

TEST(KfdTargetUserQueueTest, Gfx11Pm4RequiresNativeTrapPolicyIdentity) {
  auto topology = MakeTopology();
  topology.gc_ip = {};
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
  EXPECT_EQ(plans.values[1].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
}

TEST(KfdTargetUserQueueTest, OlderRdnaTopologyKeepsBothComputeFamilies) {
  auto topology = MakeTopology();
  topology.properties.gfx_ip = {11, 0, 1};
  topology.gc_ip = {11, 0, 3, true};
  topology.properties.compute.compute_unit_count = 60;
  topology.properties.topology.shader_engine_count_per_xcc = 3;
  topology.context_save_restore_byte_length = 0;
  topology.control_stack_byte_length = 0;
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 3u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
  EXPECT_EQ(plans.values[1].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
  for (uint32_t i = 0; i < 2; ++i) {
    EXPECT_EQ(plans.values[i].compute.control_stack_byte_length, 24576u);
    EXPECT_EQ(plans.values[i].compute.context_save_restore_byte_length,
              28778496u);
    EXPECT_EQ(plans.values[i].compute.context_storage.byte_length, 28839936u);
  }
  EXPECT_EQ(plans.values[2].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
}

TEST(KfdTargetUserQueueTest,
     RetainedScratchPadsBackingSeparatelyFromWaveLimit) {
  auto topology = MakeTopology();
  topology.properties.compute.compute_unit_count = 38;
  topology.properties.topology.shader_engine_count_per_xcc = 4;
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 3u);
  EXPECT_EQ(plans.values[1].aql.scratch.slot_count_per_xcc, 1280u);
  EXPECT_EQ(plans.values[1].aql.scratch.temporary_ring_wave_count, 320u);

  topology.properties.gfx_ip = {9, 4, 2};
  topology.properties.compute.wavefront_size = 64;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  EXPECT_EQ(plans.values[0].aql.scratch.slot_count_per_xcc, 1280u);
  EXPECT_EQ(plans.values[0].aql.scratch.temporary_ring_wave_count, 1216u);
}

TEST(KfdTargetUserQueueTest, ExtendedAperturesRequireNativeGcIdentity) {
  auto topology = MakeTopology();
  topology.properties.gfx_ip = {12, 5, 0};
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
  EXPECT_EQ(plans.values[1].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
}

TEST(KfdTargetUserQueueTest, SdmaFormatsFollowExactIndependentEngineIp) {
  struct Case {
    // Native SDMA identity, independently discovered from compute IP.
    amdf_gpu_kfd_ip_version_t ip;
    // Optional packet fields shared by this exact engine implementation.
    amdf_queue_format_features_t features;
  };
  constexpr amdf_queue_format_features_t kClassic =
      AMDF_GPU_SDMA_FORMAT_FEATURE_FENCE_MEMORY_TYPE |
      AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR |
      AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT |
      AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT_EXTENDED_Z;
  constexpr amdf_queue_format_features_t kSystem =
      AMDF_GPU_SDMA_FORMAT_FEATURE_FENCE_SYSTEM |
      AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT |
      AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT_WIDE;
  constexpr Case kCases[] = {
      {{4, 4, 0, true}, AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT},
      {{4, 4, 2, true}, AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT},
      {{4, 4, 4, true}, AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT},
      {{4, 4, 5, true}, AMDF_GPU_SDMA_FORMAT_FEATURE_COPY_LINEAR_RECT},
      {{6, 0, 0, true}, kClassic},
      {{6, 0, 1, true}, kClassic},
      {{6, 0, 2, true}, kClassic},
      {{6, 0, 3, true}, kClassic},
      {{6, 1, 0, true}, kClassic},
      {{6, 1, 1, true}, kClassic},
      {{6, 1, 2, true}, kClassic},
      {{6, 1, 3, true}, kClassic},
      {{6, 1, 4, true}, kClassic},
      {{6, 4, 0, true}, kClassic},
      {{7, 0, 0, true}, kSystem | AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR},
      {{7, 0, 1, true}, kSystem | AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR},
      {{7, 1, 0, true}, kSystem | AMDF_GPU_SDMA_FORMAT_FEATURE_MEMORY_SCOPE},
  };
  for (const auto& test : kCases) {
    SCOPED_TRACE(test.ip.major * 10000 + test.ip.minor * 100 +
                 test.ip.revision);
    auto topology = MakeTopology();
    topology.properties = {};
    topology.context_save_restore_byte_length = 0;
    topology.control_stack_byte_length = 0;
    topology.sdma.ip = test.ip;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 1u);
    const auto& plan = plans.values[0];
    EXPECT_EQ(plan.family.command_type, AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
    EXPECT_EQ(plan.family.format_features, test.features);
    EXPECT_EQ(plan.family.user_queue_capabilities,
              AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER |
                  AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER);
    const bool user_gcr =
        (test.features & AMDF_GPU_SDMA_FORMAT_FEATURE_USER_GCR) != 0;
    EXPECT_EQ(plan.family.roles,
              AMDF_QUEUE_ROLE_TRANSFER |
                  (user_gcr ? AMDF_QUEUE_ROLE_CACHE_CONTROL : 0));
    EXPECT_EQ(plan.family.cache_operations,
              user_gcr ? AMDF_CACHE_OPERATIONS_RELEASE_TO_SYSTEM |
                             AMDF_CACHE_OPERATIONS_ACQUIRE_FROM_SYSTEM
                       : 0);
    EXPECT_EQ(plan.family.cache_transition_kinds,
              user_gcr ? AMDF_CACHE_TRANSITION_KINDS_GLOBAL : 0);
    EXPECT_EQ(plan.control.index_bit_count, 64u);
    EXPECT_EQ(plan.control.read_index_mask, UINT64_MAX);
    EXPECT_EQ(plan.family.minimum_ring_byte_length, 4096u);
    EXPECT_EQ(plan.family.maximum_ring_byte_length, UINT64_C(1) << 31);
    EXPECT_EQ(plan.family.ring_byte_length_alignment, 4096u);
    EXPECT_EQ(plan.ring.primary_byte_length, 4096u);
    EXPECT_EQ(plan.ring.storage.byte_length, 4096u);
    EXPECT_EQ(plan.compute.context_storage.byte_length, 0u);
    EXPECT_EQ(plan.compute.end_of_pipe_storage.byte_length, 0u);
  }
}

TEST(KfdTargetUserQueueTest, UnknownSdmaIdentityPreservesComputeFamilies) {
  for (const amdf_gpu_kfd_ip_version_t ip :
       {amdf_gpu_kfd_ip_version_t{4, 4, 1, true},
        {4, 4, 3, true},
        {4, 3, 2, true},
        {6, 0, 4, true},
        {6, 1, 5, true},
        {6, 4, 1, true},
        {6, 2, 0, true},
        {7, 0, 2, true},
        {7, 1, 1, true},
        {8, 0, 0, true},
        {6, 1, 1, false},
        {7, 1, 0, false}}) {
    SCOPED_TRACE(ip.major * 10000 + ip.minor * 100 + ip.revision);
    auto topology = MakeTopology();
    topology.sdma.ip = ip;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 2u);
    EXPECT_EQ(plans.values[0].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
    EXPECT_EQ(plans.values[1].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
  }
}

TEST(KfdTargetUserQueueTest, ComputeAndDmaUseIndependentEngineRequirements) {
  amdf_gpu_kfd_topology_t topology = MakeTopology();
  // A compute layout this implementation cannot initialize must not suppress
  // a supported SDMA engine, which has no compute CWSR storage.
  topology.properties.gfx_ip = {};
  topology.properties.topology.xcc_count = 8;
  topology.context_save_restore_byte_length = 0;
  topology.control_stack_byte_length = 0;
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 1u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
  EXPECT_EQ(plans.values[0].compute.context_storage.byte_length, 0u);

  // Conversely, lack of a native SDMA IP query does not invalidate compute.
  topology = MakeTopology();
  topology.sdma.ip.exact = false;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_PM4);
  EXPECT_EQ(plans.values[1].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
}

TEST(KfdTargetUserQueueTest,
     RejectsUnrepresentableWaveStorageWithoutLosingDma) {
  amdf_gpu_kfd_topology_t topology = MakeTopology();
  topology.properties.compute.compute_unit_count = UINT32_MAX;
  topology.properties.compute.maximum_wave_count_per_compute_unit = UINT32_MAX;
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 1u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
}

TEST(KfdTargetUserQueueTest, ResolvesMultiXccSaveLayoutOnOlderKernels) {
  amdf_gpu_kfd_topology_t topology = MakeTopology();
  topology.properties.gfx_ip = {9, 4, 2};
  topology.properties.compute.wavefront_size = 64;
  topology.properties.compute.compute_unit_count = 304;
  topology.properties.compute.maximum_wave_count_per_compute_unit = 32;
  topology.properties.compute.maximum_scratch_wave_count_per_compute_unit = 32;
  topology.properties.compute.local_data_share_byte_length = 65536;
  topology.properties.topology.xcc_count = 8;
  topology.properties.topology.shader_engine_count_per_xcc = 4;
  topology.context_save_restore_byte_length = 0;
  topology.control_stack_byte_length = 0;
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  const auto& plan = plans.values[0];
  EXPECT_EQ(plan.family.command_type, AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
  EXPECT_EQ(plan.compute.context_count, 8u);
  EXPECT_EQ(plan.compute.control_stack_byte_length, 12288u);
  EXPECT_EQ(plan.compute.context_save_restore_byte_length, 23203840u);
  EXPECT_EQ(plan.compute.debug_byte_offset, 8u * 23203840);
  EXPECT_EQ(plan.compute.debug_byte_length, 389120u);
  EXPECT_EQ(plan.aql.scratch.slot_count_per_xcc, 1280u);
  EXPECT_EQ(plan.aql.scratch.temporary_ring_wave_count, 1280u);
  EXPECT_EQ(plan.compute.end_of_pipe_storage.byte_length, 0u);

  // Explicit native geometry replaces the architectural size calculation.
  topology.context_save_restore_byte_length = 24576000;
  topology.control_stack_byte_length = 16384;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 2u);
  EXPECT_EQ(plans.values[0].compute.context_save_restore_byte_length,
            24576000u);
  EXPECT_EQ(plans.values[0].compute.control_stack_byte_length, 16384u);

  topology.properties.compute.compute_unit_count = 303;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 1u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
}

TEST(KfdTargetUserQueueTest, Cdna2SaveLayoutMatchesReportedNativeGeometry) {
  auto topology = MakeTopology();
  topology.properties.gfx_ip = {9, 0, 10};
  topology.properties.compute.wavefront_size = 64;
  topology.properties.compute.compute_unit_count = 104;
  topology.properties.compute.local_data_share_byte_length = 65536;
  topology.properties.topology.shader_engine_count_per_xcc = 8;
  topology.sdma.ip = {4, 4, 0, true};
  for (bool reported_sizes : {false, true}) {
    SCOPED_TRACE(reported_sizes);
    topology.context_save_restore_byte_length = reported_sizes ? 63508480 : 0;
    topology.control_stack_byte_length = reported_sizes ? 36864 : 0;
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 2u);
    const auto& plan = plans.values[0];
    EXPECT_EQ(plan.family.command_type, AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(plan.family.format_features,
              AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS |
                  AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE |
                  AMDF_GPU_AQL_FORMAT_FEATURE_FRESH_KERNARG_ACQUIRE);
    EXPECT_EQ(plan.compute.context_count, 1u);
    EXPECT_EQ(plan.compute.control_stack_byte_length, 36864u);
    EXPECT_EQ(plan.compute.context_save_restore_byte_length, 63508480u);
    EXPECT_EQ(plan.compute.debug_byte_offset, 63508480u);
    EXPECT_EQ(plan.compute.debug_byte_length, 131072u);
    EXPECT_EQ(plan.compute.end_of_pipe_storage.byte_length, 4096u);
    EXPECT_EQ(plan.aql.scratch.slot_count_per_xcc, 3328u);
    EXPECT_EQ(plan.aql.scratch.temporary_ring_wave_count, 3328u);
    EXPECT_EQ(plans.values[1].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
  }
}

TEST(KfdTargetUserQueueTest, MultiXccAqlFamiliesRetainTransferRole) {
  amdf_gpu_kfd_topology_t topology = MakeTopology();
  topology.properties.gfx_ip = {9, 4, 0};
  topology.properties.compute.wavefront_size = 64;
  topology.properties.compute.compute_unit_count = 304;
  topology.properties.compute.maximum_scratch_wave_count_per_compute_unit = 32;
  topology.properties.compute.local_data_share_byte_length = 65536;
  topology.properties.topology.xcc_count = 8;
  topology.properties.topology.shader_engine_count_per_xcc = 4;
  topology.context_save_restore_byte_length = 0;
  topology.control_stack_byte_length = 0;
  for (uint32_t stepping : {0u, 1u, 2u}) {
    SCOPED_TRACE(stepping);
    topology.properties.gfx_ip.stepping = stepping;
    topology.properties.execution_resources =
        amdf_gpu_kfd_topology_execution_resources(&topology);
    amdf_gpu_kfd_user_queue_plans_t plans;
    amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64,
                                                    &plans);
    ASSERT_EQ(plans.count, 2u);
    const auto& family = plans.values[0].family;
    EXPECT_EQ(family.command_type, AMDF_QUEUE_COMMAND_TYPE_GPU_AQL);
    EXPECT_EQ(family.format_version, AMDF_GPU_AQL_QUEUE_FORMAT_VERSION_1);
    EXPECT_EQ(family.user_queue_capabilities,
              AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER |
                  AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER |
                  AMDF_USER_QUEUE_CAPABILITY_EXECUTION_RESOURCE_SELECTION);
    EXPECT_EQ(family.format_features,
              AMDF_GPU_AQL_FORMAT_FEATURE_BARRIER_VALUE |
                  AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS |
                  AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE |
                  AMDF_GPU_AQL_FORMAT_FEATURE_FRESH_KERNARG_ACQUIRE);
    const amdf_queue_roles_t expected_roles =
        AMDF_QUEUE_ROLE_COMPUTE | AMDF_QUEUE_ROLE_CACHE_CONTROL |
        AMDF_QUEUE_ROLE_TRANSFER | AMDF_QUEUE_ROLE_ATOMIC;
    EXPECT_EQ(family.roles, expected_roles);
    EXPECT_EQ(plans.values[0].compute.context_count, 8u);
    EXPECT_EQ(plans.values[1].family.command_type,
              AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
  }
  topology.properties.gfx_ip.stepping = 3;
  amdf_gpu_kfd_user_queue_plans_t plans;
  amdf_gpu_kfd_target_user_queue_plans_initialize(&topology, 4096, 64, &plans);
  ASSERT_EQ(plans.count, 1u);
  EXPECT_EQ(plans.values[0].family.command_type,
            AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA);
}

}  // namespace
