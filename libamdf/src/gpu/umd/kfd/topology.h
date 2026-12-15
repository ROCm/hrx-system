// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_GPU_UMD_KFD_TOPOLOGY_H_
#define AMDF_SRC_GPU_UMD_KFD_TOPOLOGY_H_

#include "libamdf/src/gpu/endpoint_profile.h"
#include "libamdf/src/platform/endpoint.h"

// Exact IP discovery identity, separate from the compiler's target version.
typedef struct amdf_gpu_kfd_ip_version_t {
  // Native IP major version.
  uint32_t major;
  // Native IP minor version.
  uint32_t minor;
  // Native IP revision.
  uint32_t revision;
  // Whether sysfs supplied a complete, nonzero discovery version.
  bool exact;
} amdf_gpu_kfd_ip_version_t;

// Native facts belonging to one identity-checked DRM endpoint.
typedef struct amdf_gpu_kfd_topology_t {
  // GPU target and compute geometry reported by KFD topology.
  amdf_gpu_endpoint_properties_t properties;
  // KFD node identity used by memory and queue ioctls.
  uint32_t gpu_id;
  // Whether this node participates in KFD's process-wide SVM range API.
  bool supports_svm_api;
  // Exact graphics/compute IP identity from native discovery.
  amdf_gpu_kfd_ip_version_t gc_ip;
  // Read-modify-write AtomicOps widths supported by every CPU-facing route.
  struct {
    // Whether enabled CPU routes support 32-bit AtomicOps transactions.
    bool supports_32;
    // Whether enabled CPU routes support 64-bit AtomicOps transactions.
    bool supports_64;
  } host_atomics;
  // Physical local-memory reachability reported by the installed driver.
  struct {
    // Cached native DRM hive identity; zero when this GPU has no hive.
    uint64_t hive_id;
    // Native xGMI peer mapping policy for this hive.
    bool hive_sharing_enabled;
    // Number of GPU backing owners reachable through directed PCIe links.
    uint32_t count;
    // Owned GPU identities in consumer-to-backing direction, excluding CPUs.
    uint32_t* gpu_ids;
  } memory_peers;
  // Physical placement features supported by the native device.
  amdf_gpu_device_features_t memory_features;
  // Native integrated-package identity, independent of heap admission.
  bool integrated;
  // Unbound GTT allocations share this GPU's only possible NUMA domain.
  bool system_memory_local;
  // Native SR-IOV function identity; KFD cannot expose the HDP remap to VFs.
  bool virtual_function;
  // Cached physical heap totals, independent of current allocation usage.
  struct {
    // Physical VRAM capacity in bytes, not KFD's possibly substituted GTT size.
    uint64_t total_byte_length;
    // CPU-visible VRAM capacity in bytes.
    uint64_t visible_byte_length;
    // CPU-connected XGMI gives VRAM the same cached CPU mapping as GTT.
    bool host_cached;
  } vram;
  // Initialized GTT manager capacity in bytes, independent of current usage
  // and later changes to the module parameter that selected its initial size.
  uint64_t gtt_byte_length;
  // Number of native compute queues exposed by this KFD node.
  uint32_t compute_queue_count;
  // Cooperative scheduling resources exposed by this KFD node, or zero.
  uint32_t global_wave_sync_count;
  // Qualified AQL scalar trap-reservation feature, or zero when unknown.
  amdf_queue_format_features_t aql_scalar_register_features;
  // Native SDMA engines and exact packet-ABI identity.
  struct {
    // Number of ordinary SDMA engines exposed by KFD.
    uint32_t engine_count;
    // Number of XGMI-specialized SDMA engines exposed by KFD.
    uint32_t xgmi_engine_count;
    // Number of constructible queues per SDMA engine.
    uint32_t queue_count_per_engine;
    // Cached IP discovery version used to select exact packet encodings.
    amdf_gpu_kfd_ip_version_t ip;
    // Native driver cannot guarantee correctly routed shader doorbells.
    bool device_producer_restricted;
  } sdma;
  // Native per-XCC context-save/restore bytes, or zero when not reported.
  // Compute queue plans require this group; memory and SDMA do not.
  uint32_t context_save_restore_byte_length;
  // Native per-XCC control-stack bytes, or zero when not reported.
  uint32_t control_stack_byte_length;
  // Ordinary GPU virtual-address interval reported by DRM.
  struct {
    // First usable GPU virtual byte address.
    uint64_t begin;
    // Exclusive end of the usable GPU virtual interval.
    uint64_t end;
    // Required GPU mapping alignment in bytes.
    uint32_t alignment;
    // Native page-table fragment size in bytes; a nonzero power of two.
    uint32_t fragment_size;
  } virtual_address;
} amdf_gpu_kfd_topology_t;

#ifdef __cplusplus
extern "C" {
#endif

// GFX9 targets with a qualified KFD compute queue ABI.
static inline bool amdf_gpu_kfd_topology_supports_gfx9_compute(
    const amdf_gpu_kfd_topology_t* topology) {
  const amdf_gpu_endpoint_properties_t* properties = &topology->properties;
  const uint32_t minor = properties->gfx_ip.minor;
  const uint32_t stepping = properties->gfx_ip.stepping;
  return properties->gfx_ip.major == 9 &&
         ((minor == 0 && stepping == 10) || (minor == 4 && stepping <= 2) ||
          (minor == 5 && stepping == 0));
}

// Native logical mask geometry, or zero when the native mapping is not
// qualified. This query performs no allocation or native operation.
amdf_gpu_execution_resource_geometry_t
amdf_gpu_kfd_topology_execution_resources(
    const amdf_gpu_kfd_topology_t* topology);

// Reads a coherent cached topology snapshot, including physical heap totals
// and owned peer metadata. Success transfers discovery metadata to the caller;
// failure leaves the output unchanged. No execution resources are acquired.
// Memory features and the virtual-address interval are supplied
// separately by native device metadata on the consuming connection.
// A missing KFD node returns UNSUPPORTED; malformed or changing state is an
// error.
amdf_status_t amdf_gpu_kfd_topology_initialize(
    const amdf_platform_endpoint_t* endpoint, amdf_allocator_t host_allocator,
    amdf_gpu_kfd_topology_t* out_topology);

// Releases only peer metadata owned by a successful initialization.
void amdf_gpu_kfd_topology_deinitialize(amdf_gpu_kfd_topology_t* topology,
                                        amdf_allocator_t host_allocator);

// Queries native memory placement and the usable address
// interval of this exact render connection. Failure leaves topology unchanged.
amdf_status_t amdf_gpu_kfd_topology_query_memory(
    int render_descriptor, const amdf_platform_endpoint_t* endpoint,
    amdf_gpu_kfd_topology_t* topology);

// Physical placement supported for this package and its cached heap totals.
amdf_gpu_device_features_t amdf_gpu_kfd_topology_memory_features(
    const amdf_gpu_kfd_topology_t* topology, bool integrated);

// Whether the native SoC backend can expose a KFD HDP register page. Only
// device activation can establish a usable posting read and own the mapping.
bool amdf_gpu_kfd_topology_supports_hdp_remap(
    const amdf_gpu_kfd_topology_t* topology, size_t page_size);

// Base alignment for an owned GPU VA interval. Uses the largest native
// translation fragment that fits the extent, with mapping alignment as a floor.
// This changes only address placement, not backing length or replacement units.
// Stronger caller requirements and other consumers are combined by the owner.
uint64_t amdf_gpu_kfd_topology_memory_alignment(
    const amdf_gpu_kfd_topology_t* topology, uint64_t byte_length);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AMDF_SRC_GPU_UMD_KFD_TOPOLOGY_H_
