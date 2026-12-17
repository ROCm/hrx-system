// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef AMDF_SRC_MEMORY_PROFILE_H_
#define AMDF_SRC_MEMORY_PROFILE_H_

#include "amdf/amdf.h"
#include "libamdf/src/memory_pair.h"

// Construction-only import of a fresh export of platform-owned pages. This
// native consumer role is never a public backing profile or foreign import
// capability: every attachment receives an independently closeable transport.
#define AMDF_MEMORY_NATIVE_PROFILE_ROLE_HOST_IMPORT (UINT32_C(1) << 31)

// Properties of physical backing, independent of a consumer's access.
#define AMDF_MEMORY_BACKING_FLAGS                                      \
  (AMDF_MEMORY_FLAG_HOST_VISIBLE | AMDF_MEMORY_FLAG_DEVICE_LOCAL |     \
   AMDF_MEMORY_FLAG_SHAREABLE | AMDF_MEMORY_FLAG_HOST_MAPPING_SOURCE | \
   AMDF_MEMORY_FLAG_HOST_FILE_IO)

// Properties established separately for each device consumer.
#define AMDF_MEMORY_ACCESS_FLAGS                                       \
  (AMDF_MEMORY_FLAG_QUEUE_STORAGE | AMDF_MEMORY_FLAG_HOST_COHERENT |   \
   AMDF_MEMORY_FLAG_DEVICE_ADDRESS | AMDF_MEMORY_FLAG_MAPPING_SOURCE | \
   AMDF_MEMORY_FLAG_DEVICE_UNCACHED | AMDF_MEMORY_FLAG_HOST_ADDRESS_IDENTITY)

// Reads a native allocation domain for one live source.
typedef amdf_status_t (*amdf_memory_source_sample_fn_t)(
    const void* data, amdf_memory_class_t domain,
    amdf_memory_source_observation_t* out_observation);

// Immutable facts and cold sampling operation embedded in a live backing
// owner. No field may refer to temporary profile-selection storage.
struct amdf_memory_source_t {
  // Native sample operation, or NULL for a source with only static limits.
  amdf_memory_source_sample_fn_t sample_observation;
  // Borrowed provider state used by the sampling operation.
  const void* data;
  // Observed native storage domain. Unified aliases sample one domain.
  amdf_memory_class_t domain;
  // Number of qualified shared limits on owned native bytes.
  uint32_t limit_count;
  // Immutable limit records borrowed from the live owner, or NULL.
  const amdf_memory_limit_t* limits;
};

// One native placement/acquisition contract for a single consumer. Scope
// selection composes these native facts into backing and access capabilities;
// this is not a public allocation owner or an independently owned attachment.
typedef struct amdf_memory_native_profile_t {
  // Dense ordinal within the native implementation's profile set.
  uint32_t ordinal;
  // Physical placement produced by the native operation.
  amdf_memory_class_t memory_class;
  // Supported acquisition, host mapping and transport operations.
  amdf_memory_profile_roles_t roles;
  // Backing and access properties guaranteed by this native operation.
  amdf_memory_flags_t guaranteed_flags;
  // Backing and access properties the native operation can establish.
  amdf_memory_flags_t supported_flags;
  // Cached optional-provider prerequisite status; construction is
  // authoritative.
  amdf_status_t availability;
  // Permissions unconditionally established by this native operation.
  amdf_memory_access_t guaranteed_device_access;
  // Permissions that can be requested from this native operation.
  amdf_memory_access_t supported_device_access;
  // Atomic operations on naturally aligned 32-bit words.
  amdf_atomic_operations_t atomic_operations_32;
  // Atomic operations on naturally aligned 64-bit words.
  amdf_atomic_operations_t atomic_operations_64;
  // Qualifies shader transactions from this selected profile and exact native
  // flags. NULL supplies an empty guarantee. Reads cached construction metadata
  // only; no allocation, native operation, or execution is permitted here.
  amdf_memory_atomic_capabilities_t (*query_program_atomics)(
      const struct amdf_memory_native_profile_t* profile,
      amdf_memory_flags_t flags);
  // Complete numeric envelope common to the produced address kinds.
  amdf_memory_address_capabilities_t device_address;
  // Native allocation limits, or zero without CREATE.
  amdf_memory_construction_capabilities_t allocation;
  // Owner-lifetime aggregate limits and observations, or NULL if unknown.
  const amdf_memory_source_t* source;
  // Borrowed-page registration limits, or zero without REGISTER.
  amdf_memory_construction_capabilities_t registration;
  // External backing import limits, or zero without IMPORT.
  amdf_memory_construction_capabilities_t import;
  // Explicit CPU view limits, or zero without HOST_MAP.
  amdf_host_mapping_capabilities_t host_mapping;
  // Number of initialized transport records.
  uint32_t external_memory_support_count;
  // Native transport contracts accepted by this operation.
  amdf_external_memory_support_t
      external_memory_support[AMDF_MEMORY_PROFILE_EXTERNAL_SUPPORT_CAPACITY];
  // Address interfaces established when DEVICE_ADDRESS is achieved.
  amdf_memory_address_kinds_t address_kinds;
  // Instance-qualified protocol for preparing one backing across consumers.
  struct {
    // Matching non-NULL operations admit qualification through this protocol.
    // Projects the candidate's complete access to the selected backing using
    // cached metadata only. False leaves the output unchanged. The candidate
    // and output may alias. This performs no allocation or native operation.
    bool (*query_access)(const struct amdf_memory_native_profile_t* backing,
                         const struct amdf_memory_native_profile_t* candidate,
                         struct amdf_memory_native_profile_t* out_profile);
    // Immutable native metadata borrowed from the queried endpoint or device.
    const void* data;
  } construction;
  // Immutable visibility policy belonging to this native contract.
  struct {
    // Describes an exact queue site without requiring allocation state. NULL
    // means this contract does not qualify prospective device visibility.
    amdf_status_t (*describe_site)(
        const amdf_memory_site_query_t* query,
        amdf_memory_site_description_t* out_description);
    // Describes the native program's payload-fence protocol and atomic domains.
    // NULL means no program-site protocol is qualified by this profile.
    amdf_memory_site_description_t (*describe_program)(
        amdf_memory_access_t access, const amdf_device_t* device,
        amdf_memory_atomic_capabilities_t operations);
    // Describes host policy for the exact import transport (NONE for owned or
    // registered pages), achieved flags, and the backing mapping properties.
    // NULL means prospective host visibility is unavailable. Mapping creation
    // consumes the same policy after native backing has been established.
    amdf_memory_host_description_t (*describe_host)(
        const void* data, amdf_external_memory_type_t external_memory_type,
        amdf_memory_flags_t flags, amdf_host_memory_properties_t properties);
    // Borrowed immutable native device facts, live for the query's duration.
    const void* data;
  } visibility;
} amdf_memory_native_profile_t;

// Applies native shader policy and permissions at both prospective and achieved
// construction boundaries. The result is retained with an established access.
static inline amdf_memory_atomic_capabilities_t
amdf_memory_native_profile_program_atomics(
    const amdf_memory_native_profile_t* profile, amdf_memory_flags_t flags,
    amdf_memory_access_t access) {
  return amdf_memory_atomic_capabilities_filter(
      profile->query_program_atomics != NULL
          ? profile->query_program_atomics(profile, flags)
          : (amdf_memory_atomic_capabilities_t){0},
      access);
}

// Explicit consumer group selected for one native backing preparation.
typedef struct amdf_memory_native_group_t {
  // Number of participating access records, always at least one.
  uint32_t access_count;
  // Borrowed caller access ordinals, with the native owner first.
  const uint32_t* access_ordinals;
  // Borrowed selected profiles indexed by the original caller access ordinal.
  const amdf_memory_native_profile_t* profiles;
} amdf_memory_native_group_t;

// Validated geometry and permissions passed to one native backing preparer.
typedef struct amdf_memory_native_create_info_t {
  // Exact permissions for the native consumer.
  amdf_memory_access_t device_access;
  // Required backing and native access properties.
  amdf_memory_flags_t required_flags;
  // Requested logical byte length.
  uint64_t byte_length;
  // Requested power-of-two minimum alignment, or zero for profile policy.
  uint64_t minimum_alignment;
  // Borrowed host pages for REGISTER; NULL for allocation.
  void* registered_host_pointer;
  // Optional construction-local output for a shared allocation. The owner
  // may publish a permanent host view of byte zero to peer attachments.
  void** out_host_backing;
  // Construction-local diagnostic, or NULL for a private native caller.
  // A native failure indexes its owner-first group. Common construction
  // translates that index back to the caller's access order before rollback.
  amdf_memory_create_result_t* failure;
} amdf_memory_native_create_info_t;

// Refines the failing operation without altering the native status. Member
// zero is the native owner. UINT32_MAX denotes a group-wide failure.
static inline amdf_status_t amdf_memory_native_create_error(
    const amdf_memory_native_create_info_t* create_info, amdf_status_t status,
    amdf_memory_create_step_t step, uint32_t member) {
  if (create_info->failure != NULL) {
    create_info->failure->failed_step = step;
    create_info->failure->access_ordinal = member;
  }
  return status;
}

// Cache-ownership boundary of a native backing attachment.
typedef enum amdf_memory_native_import_origin_e {
  // External producers retain their explicit publication/synchronization duty.
  AMDF_MEMORY_NATIVE_IMPORT_ORIGIN_EXTERNAL = 0,
  // The common memory_create transaction owns first-device-writer readiness.
  // It exclusively owns all affected cache lines until public publication.
  AMDF_MEMORY_NATIVE_IMPORT_ORIGIN_CONSTRUCTION = 1,
} amdf_memory_native_import_origin_t;

// Validated permissions passed to one native external-backing preparer.
typedef struct amdf_memory_native_import_info_t {
  // Exact permissions for the native consumer.
  amdf_memory_access_t device_access;
  // Required backing and native access properties.
  amdf_memory_flags_t required_flags;
  // Whether initial cache readiness belongs to this unpublished construction.
  amdf_memory_native_import_origin_t origin;
  // Requested power-of-two minimum alignment, or zero for profile policy.
  uint64_t minimum_alignment;
  // Permanent host view of byte zero, if supplied by this construction's
  // backing owner. Released after every attachment. NULL on external import.
  void* host_backing;
} amdf_memory_native_import_info_t;

#endif  // AMDF_SRC_MEMORY_PROFILE_H_
