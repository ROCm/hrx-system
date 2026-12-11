// Copyright 2026 The HRX Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "binding/hip/host_registration.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "iree/base/internal/memory.h"
#include "iree/base/threading/call_once.h"

typedef struct iree_hip_host_registration_t {
  // First byte of the logical HIP registration.
  uintptr_t address;
  // First byte after the logical HIP registration.
  uintptr_t end;
  // First native page covered by the logical registration.
  uintptr_t page_address;
  // First native page after the logical registration.
  uintptr_t page_end;
  // Exact page-level access and visibility policy.
  hrx_mem_pool_host_import_policy_t policy;
  // Next process-wide logical registration.
  struct iree_hip_host_registration_t* next;
} iree_hip_host_registration_t;

static iree_once_flag iree_hip_host_registration_once = IREE_ONCE_FLAG_INIT;
static iree_slim_mutex_t iree_hip_host_registration_mutex;
static iree_hip_host_registration_t* iree_hip_host_registration_head;

static void iree_hip_host_registration_initialize(void) {
  iree_slim_mutex_initialize(&iree_hip_host_registration_mutex);
  iree_hip_host_registration_head = NULL;
}

static bool iree_hip_host_registration_ranges_overlap(uintptr_t first_address,
                                                      uintptr_t first_end,
                                                      uintptr_t second_address,
                                                      uintptr_t second_end) {
  return first_address < second_end && second_address < first_end;
}

static iree_status_t iree_hip_host_registration_page_cover(
    iree_hip_host_registration_t* registration) {
  const iree_host_size_t page_size = iree_memory_query_info().normal_page_size;
  if (page_size == 0 || (page_size & (page_size - 1)) != 0) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "host page size is not a power of two");
  }
  const uintptr_t page_mask = page_size - 1;
  if (registration->end > UINTPTR_MAX - page_mask) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "host registration page cover overflows");
  }
  registration->page_address = registration->address & ~page_mask;
  registration->page_end = (registration->end + page_mask) & ~page_mask;
  return iree_ok_status();
}

static iree_status_t iree_hip_host_registration_query_access(
    const void* pointer, iree_host_size_t length,
    iree_hal_memory_access_t* out_access) {
  if (!pointer || length == 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "host registration range is empty");
  }
  const uintptr_t begin = (uintptr_t)pointer;
  if (length > UINTPTR_MAX - begin) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "host registration range overflows address space");
  }
  const uintptr_t end = begin + length;

  FILE* maps = fopen("/proc/self/maps", "r");
  if (!maps) {
    const int error = errno;
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "cannot inspect host registration mappings: %s",
                            strerror(error));
  }

  uintptr_t cursor = begin;
  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_ALL;
  iree_status_t status = iree_ok_status();
  errno = 0;
  while (cursor < end) {
    uintptr_t low = 0;
    uintptr_t high = 0;
    char permissions[5] = {0};
    const int fields =
        fscanf(maps, "%" SCNxPTR "-%" SCNxPTR " %4s", &low, &high, permissions);
    if (fields == EOF) {
      break;
    }
    int character = 0;
    while ((character = fgetc(maps)) != '\n' && character != EOF) {
    }
    if (fields != 3 || low >= high || strlen(permissions) != 4) {
      status = iree_make_status(IREE_STATUS_DATA_LOSS,
                                "malformed entry in /proc/self/maps");
      break;
    }
    if (high <= cursor) {
      continue;
    }
    if (low > cursor) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "host registration range contains an unmapped address at 0x%" PRIxPTR,
          cursor);
      break;
    }
    if (permissions[0] != 'r') {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "host registration range is not readable at 0x%" PRIxPTR, cursor);
      break;
    }
    if (permissions[1] != 'w') {
      access &= ~IREE_HAL_MEMORY_ACCESS_WRITE;
    }
    cursor = iree_min(high, end);
  }
  if (iree_status_is_ok(status) && ferror(maps)) {
    const int error = errno != 0 ? errno : EIO;
    status = iree_make_status(iree_status_code_from_errno(error),
                              "cannot read host registration mappings: %s",
                              strerror(error));
  }
  if (fclose(maps) != 0 && iree_status_is_ok(status)) {
    const int error = errno;
    status = iree_make_status(iree_status_code_from_errno(error),
                              "cannot close host registration mappings: %s",
                              strerror(error));
  }
  if (iree_status_is_ok(status) && cursor != end) {
    status = iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "host registration range contains an unmapped address at 0x%" PRIxPTR,
        cursor);
  }
  if (iree_status_is_ok(status)) {
    *out_access = access;
  }
  return status;
}

iree_status_t iree_hip_host_registration_reserve(
    const void* pointer, iree_host_size_t length,
    iree_hal_streaming_host_register_flags_t flags,
    iree_hal_memory_access_t* out_access) {
  IREE_ASSERT_ARGUMENT(out_access);
  *out_access = IREE_HAL_MEMORY_ACCESS_NONE;

  iree_hal_memory_access_t access = IREE_HAL_MEMORY_ACCESS_NONE;
  IREE_RETURN_IF_ERROR(
      iree_hip_host_registration_query_access(pointer, length, &access));

  iree_hip_host_registration_t candidate = {
      .address = (uintptr_t)pointer,
      .end = (uintptr_t)pointer + length,
      .policy = iree_hal_streaming_memory_host_import_policy(access, flags),
  };
  IREE_RETURN_IF_ERROR(iree_hip_host_registration_page_cover(&candidate));

  iree_call_once(&iree_hip_host_registration_once,
                 iree_hip_host_registration_initialize);
  iree_slim_mutex_lock(&iree_hip_host_registration_mutex);
  iree_status_t status = iree_ok_status();
  for (const iree_hip_host_registration_t* existing =
           iree_hip_host_registration_head;
       existing; existing = existing->next) {
    const bool logical_overlap = iree_hip_host_registration_ranges_overlap(
        candidate.address, candidate.end, existing->address, existing->end);
    const bool page_overlap = iree_hip_host_registration_ranges_overlap(
        candidate.page_address, candidate.page_end, existing->page_address,
        existing->page_end);
    if (logical_overlap ||
        (page_overlap && candidate.policy != existing->policy)) {
      status = iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                                "host memory range is already registered");
      break;
    }
  }
  if (iree_status_is_ok(status)) {
    iree_hip_host_registration_t* registration = NULL;
    status = iree_allocator_malloc(
        iree_allocator_system(), sizeof(*registration), (void**)&registration);
    if (iree_status_is_ok(status)) {
      *registration = candidate;
      registration->next = iree_hip_host_registration_head;
      iree_hip_host_registration_head = registration;
    }
  }
  iree_slim_mutex_unlock(&iree_hip_host_registration_mutex);

  if (!iree_status_is_ok(status)) {
    return status;
  }
  *out_access = access;
  return iree_ok_status();
}

static iree_hip_host_registration_t**
iree_hip_host_registration_find_link_locked(const void* pointer) {
  const uintptr_t address = (uintptr_t)pointer;
  iree_hip_host_registration_t** link = &iree_hip_host_registration_head;
  while (*link && (*link)->address != address) {
    link = &(*link)->next;
  }
  return link;
}

void iree_hip_host_registration_release(const void* pointer) {
  IREE_ASSERT_ARGUMENT(pointer);
  iree_slim_mutex_lock(&iree_hip_host_registration_mutex);
  iree_hip_host_registration_t** link =
      iree_hip_host_registration_find_link_locked(pointer);
  IREE_ASSERT(*link != NULL);
  iree_hip_host_registration_t* registration = *link;
  *link = registration->next;
  iree_slim_mutex_unlock(&iree_hip_host_registration_mutex);
  iree_allocator_free(iree_allocator_system(), registration);
}

void iree_hip_host_registration_trim(void) {
  iree_call_once(&iree_hip_host_registration_once,
                 iree_hip_host_registration_initialize);
  iree_slim_mutex_lock(&iree_hip_host_registration_mutex);
  iree_hip_host_registration_t* registration = iree_hip_host_registration_head;
  iree_hip_host_registration_head = NULL;
  iree_slim_mutex_unlock(&iree_hip_host_registration_mutex);
  while (registration) {
    iree_hip_host_registration_t* next = registration->next;
    iree_allocator_free(iree_allocator_system(), registration);
    registration = next;
  }
}
