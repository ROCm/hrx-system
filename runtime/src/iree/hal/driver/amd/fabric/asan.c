// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/fabric/asan.h"

#include "iree/base/internal/math.h"
#include "iree/hal/driver/amd/fabric/asan_bounds.h"
#include "iree/hal/driver/amd/status.h"

// Intrusive AVL index over disjoint shadow intervals. Ordered lookup skips
// holes without allocating entries for uncommitted addresses.
struct iree_hal_amd_fabric_asan_interval_t {
  // First shadow byte relative to the device's shadow reservation.
  uint64_t begin;
  // First byte past the interval.
  uint64_t end;
  // Subtrees of earlier (0) and later (1) intervals.
  iree_hal_amd_fabric_asan_interval_t* children[2];
  // Subtree height, one for a leaf.
  int height;
};

typedef struct iree_hal_amd_fabric_asan_shadow_slab_t {
  // Directory entry for this precise mapping.
  iree_hal_amd_fabric_asan_interval_t interval;
  // Ordinary application ranges and pending mapping edits borrowing this slab.
  iree_host_size_t users;
  // Virtual application pages with a successfully installed mapping.
  iree_bitmap_t mapped;
  // Precise physical backing and its persistent CPU write view.
  iree_hal_amd_fabric_memory_t memory;
  // One presence bit per native application mapping unit.
  uint64_t words[];
} iree_hal_amd_fabric_asan_shadow_slab_t;

void iree_hal_amd_fabric_asan_options_initialize(
    iree_hal_amd_fabric_asan_options_t* out_options) {
  *out_options = (iree_hal_amd_fabric_asan_options_t){
      .shadow_mode = IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_SPARSE,
      .shadow_scale_shift = 3,
      .shadow_size = UINT64_C(32) << 40,
      .shadow_slab_size = UINT64_C(128) << 20,
      .owned_application_size = UINT64_C(8) << 40,
      .redzone_size = 256,
      .quarantine_size = UINT64_C(256) << 20,
  };
}

static iree_status_t iree_hal_amd_fabric_asan_validate_options(
    const iree_hal_amd_fabric_asan_options_t* options) {
  if (options->shadow_mode != IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_SPARSE &&
      options->shadow_mode != IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_PREMAPPED) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported ASAN shadow mapping mode");
  }
  if (options->shadow_scale_shift > 7 ||
      !iree_device_size_is_power_of_two(options->shadow_size) ||
      !iree_device_size_is_power_of_two(options->shadow_slab_size) ||
      !iree_device_size_is_power_of_two(options->owned_application_size) ||
      options->shadow_slab_size > options->shadow_size ||
      options->shadow_size > (UINT64_MAX >> options->shadow_scale_shift) ||
      options->owned_application_size >
          (options->shadow_size << options->shadow_scale_shift)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "invalid ASAN shadow/application geometry");
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_amd_fabric_asan_prepare_memory(
    iree_hal_amd_fabric_asan_t* state, amdf_memory_scope_t* scope,
    uint32_t queue_family_ordinal,
    const amdf_memory_reservation_capabilities_t* capabilities,
    bool* out_found) {
  *out_found = false;
  state->access = (amdf_memory_device_access_t){
      .device = state->device,
      .requirements =
          {
              .access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE |
                        capabilities->required_access,
              .flags = AMDF_MEMORY_FLAG_DEVICE_ADDRESS |
                       AMDF_MEMORY_FLAG_MAPPING_SOURCE,
              .address_kinds = UINT64_C(1) << AMDF_MEMORY_ADDRESS_GPU,
          },
  };
  amdf_memory_scope_info_t info = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO,
      .structure_size = sizeof(info),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      state->api->memory_scope_query_info(scope, &info), "ASAN shadow scope"));
  iree_status_t status = iree_ok_status();
  bool found = false;
  for (uint32_t i = 0;
       i < info.memory_profile_count && !found && iree_status_is_ok(status);
       ++i) {
    amdf_memory_profile_t profile = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_PROFILE,
        .structure_size = sizeof(profile),
    };
    amdf_memory_access_capabilities_t access = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES,
        .structure_size = sizeof(access),
    };
    const amdf_status_t native_status =
        state->api->memory_scope_query_device_profile(
            scope, i, 1, &state->access, &profile, &access);
    if (native_status == amdf_make_api_status(AMDF_STATUS_CODE_UNSUPPORTED)) {
      continue;
    }
    status =
        IREE_HAL_AMD_STATUS_FROM_AMDF(native_status, "ASAN shadow profile");
    const amdf_memory_flags_t flags =
        AMDF_MEMORY_FLAG_HOST_VISIBLE | capabilities->required_source_flags;
    if (iree_status_is_ok(status) &&
        iree_all_bits_set(profile.roles,
                          AMDF_MEMORY_PROFILE_ROLE_CREATE |
                              AMDF_MEMORY_PROFILE_ROLE_HOST_MAP) &&
        iree_all_bits_set(profile.supported_flags, flags) &&
        iree_all_bits_set(
            profile.host_mapping.supported_access,
            AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE) &&
        state->config.shadow_slab_size %
                profile.allocation.byte_length_granularity ==
            0) {
      const iree_hal_amd_fabric_memory_options_t memory = {
          .scope = scope,
          .profile = profile,
          .access_count = 1,
          .accesses = &state->access,
          .required_flags = flags,
          .host_access = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE,
      };
      status = iree_hal_amd_fabric_memory_query_host_publication(
          state->api, &memory, 0, queue_family_ordinal, &found);
      if (iree_status_is_ok(status) && found) {
        state->memory = memory;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    *out_found = found;
  }
  return status;
}

static iree_status_t iree_hal_amd_fabric_asan_allocate_shadow(
    iree_hal_amd_fabric_asan_t* state, uint64_t length,
    iree_hal_amd_fabric_memory_t* out_memory) {
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_memory_allocate(
      state->api, &state->memory, length, state->shadow_granularity,
      state->event_sink, out_memory, NULL));
  memset(out_memory->contents.data, IREE_HAL_AMD_ASAN_POISON, length);
  return IREE_HAL_AMD_STATUS_FROM_AMDF(
      state->api->host_mapping_cache_control(
          out_memory->mapping, AMDF_HOST_CACHE_OPERATION_FLUSH, 0, length),
      "ASAN initial shadow publication");
}

static iree_status_t iree_hal_amd_fabric_asan_premap_shadow(
    iree_hal_amd_fabric_asan_t* state);

iree_status_t iree_hal_amd_fabric_asan_initialize(
    const amdf_api_t* api, amdf_instance_t* instance, amdf_device_t* device,
    uint32_t queue_family_ordinal, uint32_t address_domain_ordinal,
    uint32_t shadow_scope_count, amdf_memory_scope_t* const* shadow_scopes,
    const iree_hal_amd_fabric_asan_options_t* options,
    iree_hal_device_event_sink_t event_sink, iree_allocator_t host_allocator,
    iree_hal_amd_fabric_asan_t* out_state) {
  *out_state = (iree_hal_amd_fabric_asan_t){
      .api = api,
      .device = device,
      .host_allocator = host_allocator,
      .event_sink = event_sink,
      .quarantine_limit = options->quarantine_size,
  };
  iree_slim_mutex_initialize(&out_state->shadow_mutex);
  iree_slim_mutex_initialize(&out_state->growth_mutex);
  iree_slim_mutex_initialize(&out_state->application_mutex);
  iree_slim_mutex_initialize(&out_state->quarantine_mutex);
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_asan_validate_options(options));
  out_state->config = (iree_hal_amd_fabric_asan_config_t){
      .record_length = sizeof(out_state->config),
      .flags = 1,
      .shadow_scale_shift = options->shadow_scale_shift,
      .application_window_size = options->shadow_size
                                 << options->shadow_scale_shift,
      .shadow_size = options->shadow_size,
      .shadow_slab_size = options->shadow_slab_size,
  };
  out_state->pool_options = (iree_hal_asan_pool_options_t){
      .mode = IREE_HAL_ASAN_POOL_MODE_SHADOW,
      .shadow_granule_size = UINT64_C(1) << options->shadow_scale_shift,
      .redzone_size = options->redzone_size,
      .quarantine_size = options->quarantine_size,
  };
  IREE_RETURN_IF_ERROR(
      iree_hal_asan_pool_options_validate(&out_state->pool_options));
  amdf_memory_reservation_capabilities_t capabilities = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES,
      .structure_size = sizeof(capabilities),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->device_query_memory_reservation_capabilities(
          device, address_domain_ordinal, &capabilities),
      "ASAN reservation capabilities"));
  if (options->shadow_slab_size % capabilities.mapping_granularity) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "ASAN shadow slab must satisfy native mapping "
                            "granularity %" PRIu64,
                            capabilities.mapping_granularity);
  }
  out_state->application_source_flags = capabilities.required_source_flags;
  const amdf_memory_reservation_access_t access = {
      .device = device,
      .address_domain_ordinal = address_domain_ordinal,
      .access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE |
                capabilities.required_access,
  };
  amdf_memory_reservation_create_info_t create_info = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO,
      .structure_size = sizeof(create_info),
      .byte_length = options->owned_application_size,
      .minimum_alignment = options->shadow_slab_size,
      .access_count = 1,
      .accesses = &access,
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->memory_reservation_create(instance, &create_info,
                                     &out_state->application_reservation),
      "ASAN application reservation"));
  out_state->application_info = (amdf_memory_reservation_access_info_t){
      .type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_ACCESS_INFO,
      .structure_size = sizeof(out_state->application_info),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->memory_reservation_query_access_info(
          out_state->application_reservation, 0, &out_state->application_info),
      "ASAN application address"));
  if (out_state->application_info.address >
      out_state->config.application_window_size -
          options->owned_application_size) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "ASAN application reservation exceeds shadow "
                            "address coverage");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*out_state->application_free_ranges),
      (void**)&out_state->application_free_ranges));
  *out_state->application_free_ranges =
      (iree_hal_amd_fabric_asan_application_range_t){
          .address = out_state->application_info.address,
          .length = options->owned_application_size,
      };
  create_info.byte_length = options->shadow_size;
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->memory_reservation_create(instance, &create_info,
                                     &out_state->shadow_reservation),
      "ASAN shadow reservation"));
  amdf_memory_reservation_access_info_t shadow_info = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_ACCESS_INFO,
      .structure_size = sizeof(shadow_info),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->memory_reservation_query_access_info(out_state->shadow_reservation,
                                                0, &shadow_info),
      "ASAN shadow address"));
  out_state->config.shadow_base = shadow_info.address;
  out_state->shadow_granularity = shadow_info.mapping_granularity;
  bool found = false;
  for (uint32_t i = 0; i < shadow_scope_count && !found; ++i) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_asan_prepare_memory(
        out_state, shadow_scopes[i], queue_family_ordinal, &capabilities,
        &found));
  }
  if (!found) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "ASAN shadow has no host-publishable backing profile");
  }
  if (options->shadow_mode == IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_PREMAPPED) {
    IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_asan_premap_shadow(out_state));
  }
  // Global poison coverage exists only after the initial edit succeeds.
  out_state->shadow_mode = options->shadow_mode;
  return iree_ok_status();
}

static bool iree_hal_amd_fabric_asan_align_address(uint64_t address,
                                                   uint64_t alignment,
                                                   uint64_t* out_address) {
  *out_address = address;
  if (alignment <= 1) {
    return true;
  }
  if (address > UINT64_MAX - (alignment - 1)) {
    return false;
  }
  *out_address = (address + (alignment - 1)) & ~(alignment - 1);
  return true;
}

static iree_status_t iree_hal_amd_fabric_asan_application_range_allocate(
    iree_hal_amd_fabric_asan_t* state, uint64_t address,
    iree_device_size_t length,
    iree_hal_amd_fabric_asan_application_range_t** out_range) {
  *out_range = NULL;
  iree_hal_amd_fabric_asan_application_range_t* range = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(state->host_allocator,
                                             sizeof(*range), (void**)&range));
  range->address = address;
  range->length = length;
  range->next = NULL;
  *out_range = range;
  return iree_ok_status();
}

static void iree_hal_amd_fabric_asan_application_range_free(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_application_range_t* range) {
  iree_allocator_free(state->host_allocator, range);
}

static void iree_hal_amd_fabric_asan_application_range_free_list(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_application_range_t* range) {
  while (range) {
    iree_hal_amd_fabric_asan_application_range_t* next_range = range->next;
    iree_hal_amd_fabric_asan_application_range_free(state, range);
    range = next_range;
  }
}

static void iree_hal_amd_fabric_asan_quarantine_release_list(
    iree_hal_amd_fabric_asan_quarantine_entry_t* entry) {
  while (entry) {
    iree_hal_amd_fabric_asan_quarantine_entry_t* next_entry = entry->next;
    entry->next = NULL;
    entry->release_fn(entry->user_data);
    entry = next_entry;
  }
}

void iree_hal_amd_fabric_asan_flush_quarantine(
    iree_hal_amd_fabric_asan_t* state) {
  iree_slim_mutex_lock(&state->quarantine_mutex);
  iree_hal_amd_fabric_asan_quarantine_entry_t* entry = state->quarantine_head;
  state->quarantine_head = NULL;
  state->quarantine_tail = NULL;
  state->quarantine_size = 0;
  iree_slim_mutex_unlock(&state->quarantine_mutex);
  iree_hal_amd_fabric_asan_quarantine_release_list(entry);
}

void iree_hal_amd_fabric_asan_quarantine(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_quarantine_entry_t* entry,
    iree_device_size_t mapped_size,
    void(IREE_API_PTR* release_fn)(void* user_data), void* user_data) {
  if (state->quarantine_limit == 0) {
    iree_slim_mutex_lock(&state->quarantine_mutex);
    if (state->quarantine_eviction_count < UINT64_MAX) {
      ++state->quarantine_eviction_count;
    }
    iree_slim_mutex_unlock(&state->quarantine_mutex);
    release_fn(user_data);
    return;
  }

  entry->next = NULL;
  entry->mapped_size = mapped_size;
  entry->release_fn = release_fn;
  entry->user_data = user_data;

  iree_hal_amd_fabric_asan_quarantine_entry_t* release_head = NULL;
  iree_hal_amd_fabric_asan_quarantine_entry_t* release_tail = NULL;
  iree_slim_mutex_lock(&state->quarantine_mutex);
  if (state->quarantine_tail) {
    state->quarantine_tail->next = entry;
  } else {
    state->quarantine_head = entry;
  }
  state->quarantine_tail = entry;
  if (mapped_size > IREE_DEVICE_SIZE_MAX - state->quarantine_size) {
    state->quarantine_size = IREE_DEVICE_SIZE_MAX;
  } else {
    state->quarantine_size += mapped_size;
  }

  while (state->quarantine_size > state->quarantine_limit &&
         state->quarantine_head) {
    iree_hal_amd_fabric_asan_quarantine_entry_t* oldest_entry =
        state->quarantine_head;
    state->quarantine_head = oldest_entry->next;
    if (!state->quarantine_head) {
      state->quarantine_tail = NULL;
    }
    oldest_entry->next = NULL;
    state->quarantine_size -=
        iree_min(state->quarantine_size, oldest_entry->mapped_size);
    if (state->quarantine_eviction_count < UINT64_MAX) {
      ++state->quarantine_eviction_count;
    }
    if (release_tail) {
      release_tail->next = oldest_entry;
    } else {
      release_head = oldest_entry;
    }
    release_tail = oldest_entry;
  }
  iree_slim_mutex_unlock(&state->quarantine_mutex);

  iree_hal_amd_fabric_asan_quarantine_release_list(release_head);
}

static iree_status_t iree_hal_amd_fabric_asan_reserve_application_range(
    iree_hal_amd_fabric_asan_t* state, iree_device_size_t length,
    iree_device_size_t alignment, uint64_t* out_application_address,
    iree_hal_amd_fabric_asan_application_range_t** out_application_range) {
  *out_application_address = 0;
  *out_application_range = NULL;
  const uint64_t window_base = state->application_info.address;
  const uint64_t window_end = window_base + state->application_info.byte_length;
  uint64_t application_address = 0;
  iree_hal_amd_fabric_asan_application_range_t* application_range = NULL;
  iree_hal_amd_fabric_asan_application_range_t* suffix_range = NULL;

  iree_slim_mutex_lock(&state->application_mutex);
  iree_status_t status = iree_ok_status();
  iree_hal_amd_fabric_asan_application_range_t** current_range_ptr =
      &state->application_free_ranges;
  iree_hal_amd_fabric_asan_application_range_t* current_range =
      state->application_free_ranges;
  while (current_range) {
    const uint64_t range_end = current_range->address + current_range->length;
    if (iree_hal_amd_fabric_asan_align_address(
            current_range->address, alignment, &application_address) &&
        application_address <= range_end &&
        length <= range_end - application_address) {
      break;
    }
    current_range_ptr = &current_range->next;
    current_range = current_range->next;
  }

  if (!current_range) {
    status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "AMD ASAN application window [0x%016" PRIx64 ", 0x%016" PRIx64
        ") has no space for length %" PRIu64 " with alignment %" PRIu64,
        window_base, window_end, (uint64_t)length, (uint64_t)alignment);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_amd_fabric_asan_application_range_allocate(
        state, application_address, length, &application_range);
  }
  if (iree_status_is_ok(status)) {
    const uint64_t allocation_end = application_address + length;
    const iree_device_size_t prefix_length =
        application_address - current_range->address;
    const uint64_t current_range_end =
        current_range->address + current_range->length;
    const iree_device_size_t suffix_length = current_range_end - allocation_end;
    if (prefix_length > 0 && suffix_length > 0) {
      status = iree_hal_amd_fabric_asan_application_range_allocate(
          state, allocation_end, suffix_length, &suffix_range);
    }
    if (iree_status_is_ok(status)) {
      if (prefix_length > 0 && suffix_length > 0) {
        current_range->length = prefix_length;
        suffix_range->next = current_range->next;
        current_range->next = suffix_range;
        suffix_range = NULL;
      } else if (prefix_length > 0) {
        current_range->length = prefix_length;
      } else if (suffix_length > 0) {
        current_range->address = allocation_end;
        current_range->length = suffix_length;
      } else {
        *current_range_ptr = current_range->next;
        iree_hal_amd_fabric_asan_application_range_free(state, current_range);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    *out_application_address = application_address;
    *out_application_range = application_range;
    application_range = NULL;
  }
  iree_slim_mutex_unlock(&state->application_mutex);
  iree_hal_amd_fabric_asan_application_range_free(state, application_range);
  iree_hal_amd_fabric_asan_application_range_free(state, suffix_range);
  return status;
}

static void iree_hal_amd_fabric_asan_release_application_range(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_application_range_t* application_range) {
  if (!application_range) {
    return;
  }

  iree_slim_mutex_lock(&state->application_mutex);
  iree_hal_amd_fabric_asan_application_range_t** next_range_ptr =
      &state->application_free_ranges;
  iree_hal_amd_fabric_asan_application_range_t* next_range =
      state->application_free_ranges;
  iree_hal_amd_fabric_asan_application_range_t* previous_range = NULL;
  while (next_range && next_range->address < application_range->address) {
    previous_range = next_range;
    next_range_ptr = &next_range->next;
    next_range = next_range->next;
  }

  const uint64_t application_range_end =
      application_range->address + application_range->length;
  if (previous_range) {
    const uint64_t previous_range_end =
        previous_range->address + previous_range->length;
    IREE_ASSERT(previous_range_end <= application_range->address);
    if (previous_range_end == application_range->address) {
      previous_range->length += application_range->length;
      iree_hal_amd_fabric_asan_application_range_free(state, application_range);
      application_range = previous_range;
    }
  }
  if (next_range) {
    IREE_ASSERT(application_range_end <= next_range->address);
    if (application_range_end == next_range->address) {
      if (application_range == previous_range) {
        application_range->length += next_range->length;
        application_range->next = next_range->next;
        iree_hal_amd_fabric_asan_application_range_free(state, next_range);
      } else {
        next_range->address = application_range->address;
        next_range->length += application_range->length;
        iree_hal_amd_fabric_asan_application_range_free(state,
                                                        application_range);
        application_range = NULL;
      }
    }
  }
  if (application_range && application_range != previous_range) {
    application_range->next = next_range;
    *next_range_ptr = application_range;
  }
  iree_slim_mutex_unlock(&state->application_mutex);
}

// Latch under the operation's owning lock, then notify after releasing it.
static bool iree_hal_amd_fabric_asan_latch_failure(
    iree_hal_amd_fabric_asan_t* state, amdf_status_t status) {
  if (amdf_status_is_ok(status)) {
    return false;
  }
  int64_t expected = 0;
  return iree_atomic_compare_exchange_strong(
      &state->failure, &expected, (int64_t)status, iree_memory_order_acq_rel,
      iree_memory_order_acquire);
}

static void iree_hal_amd_fabric_asan_notify_failure(
    iree_hal_amd_fabric_asan_t* state, amdf_status_t status,
    const char* operation) {
  iree_hal_amd_report_failure(state->event_sink, IREE_SV("amd"), status,
                              operation);
  if (state->failure_callback) {
    state->failure_callback(state->failure_user_data,
                            iree_hal_amd_status_code_from_amdf(status));
  }
}

// First interval that contains |offset| or starts after it.
static iree_hal_amd_fabric_asan_interval_t* iree_hal_amd_asan_seek(
    iree_hal_amd_fabric_asan_interval_t* root, uint64_t offset) {
  iree_hal_amd_fabric_asan_interval_t* next = NULL;
  while (root) {
    if (root->end <= offset) {
      root = root->children[1];
    } else if (root->begin > offset) {
      next = root;
      root = root->children[0];
    } else {
      next = root;
      break;
    }
  }
  return next;
}

static int iree_hal_amd_asan_height(
    const iree_hal_amd_fabric_asan_interval_t* root) {
  return root ? root->height : 0;
}

static void iree_hal_amd_asan_update_height(
    iree_hal_amd_fabric_asan_interval_t* root) {
  root->height = 1 + iree_max(iree_hal_amd_asan_height(root->children[0]),
                              iree_hal_amd_asan_height(root->children[1]));
}

static iree_hal_amd_fabric_asan_interval_t* iree_hal_amd_asan_rotate(
    iree_hal_amd_fabric_asan_interval_t* root, int side) {
  iree_hal_amd_fabric_asan_interval_t* pivot = root->children[side];
  root->children[side] = pivot->children[!side];
  pivot->children[!side] = root;
  iree_hal_amd_asan_update_height(root);
  iree_hal_amd_asan_update_height(pivot);
  return pivot;
}

static iree_hal_amd_fabric_asan_interval_t* iree_hal_amd_asan_balance(
    iree_hal_amd_fabric_asan_interval_t* root) {
  iree_hal_amd_asan_update_height(root);
  const int skew = iree_hal_amd_asan_height(root->children[1]) -
                   iree_hal_amd_asan_height(root->children[0]);
  if (skew >= -1 && skew <= 1) {
    return root;
  }
  const int side = skew > 0;
  iree_hal_amd_fabric_asan_interval_t* child = root->children[side];
  if (iree_hal_amd_asan_height(child->children[!side]) >
      iree_hal_amd_asan_height(child->children[side])) {
    root->children[side] = iree_hal_amd_asan_rotate(child, !side);
  }
  return iree_hal_amd_asan_rotate(root, side);
}

static iree_hal_amd_fabric_asan_interval_t* iree_hal_amd_asan_insert(
    iree_hal_amd_fabric_asan_interval_t* root,
    iree_hal_amd_fabric_asan_interval_t* interval) {
  if (!root) {
    interval->children[0] = interval->children[1] = NULL;
    interval->height = 1;
    return interval;
  }
  const int side = interval->begin > root->begin;
  root->children[side] =
      iree_hal_amd_asan_insert(root->children[side], interval);
  return iree_hal_amd_asan_balance(root);
}

static iree_hal_amd_fabric_asan_interval_t* iree_hal_amd_asan_remove(
    iree_hal_amd_fabric_asan_interval_t* root,
    iree_hal_amd_fabric_asan_interval_t* interval) {
  if (root == interval) {
    if (!root->children[0]) {
      return root->children[1];
    }
    if (!root->children[1]) {
      return root->children[0];
    }
    // Move the successor itself. Backing owners have stable addresses.
    root = iree_hal_amd_asan_seek(interval->children[1], interval->end);
    root->children[1] = iree_hal_amd_asan_remove(interval->children[1], root);
    root->children[0] = interval->children[0];
  } else {
    const int side = interval->begin > root->begin;
    root->children[side] =
        iree_hal_amd_asan_remove(root->children[side], interval);
  }
  return iree_hal_amd_asan_balance(root);
}

static amdf_status_t iree_hal_amd_fabric_asan_failure(
    iree_hal_amd_fabric_asan_t* state) {
  return (amdf_status_t)iree_atomic_load(&state->failure,
                                         iree_memory_order_acquire);
}

static void iree_hal_amd_fabric_asan_free_slab(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_shadow_slab_t* slab) {
  iree_hal_amd_fabric_memory_deinitialize(state->api, state->event_sink,
                                          &slab->memory);
  iree_allocator_free(state->host_allocator, slab);
}

typedef enum iree_hal_amd_asan_edit_e {
  IREE_HAL_AMD_ASAN_INSTALL,
  IREE_HAL_AMD_ASAN_REMOVE,
} iree_hal_amd_asan_edit_t;

// The native editor owns growth_mutex. Complete native pages can be shared
// by neighboring windows even when the application addresses are disjoint.
// Find the poison coverage under the precise mappings, limiting each edit
// to one run with the same prior and next backing.
static bool iree_hal_amd_asan_poison_coverage(iree_hal_amd_fabric_asan_t* state,
                                              uint64_t begin, uint64_t* end) {
  if (state->shadow_mode == IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_PREMAPPED) {
    return true;
  }
  const iree_hal_amd_fabric_asan_interval_t* window =
      iree_hal_amd_asan_seek(state->windows, begin);
  if (!window) {
    return false;
  }
  const uint64_t mask = state->shadow_granularity - 1;
  const uint64_t first = window->begin & ~mask;
  if (begin < first) {
    *end = iree_min(*end, first);
    return false;
  }
  *end = iree_min(*end, (window->end + mask) & ~mask);
  return true;
}

// With a precise owner, replace the underlying poison or unmapped run.
// Without one, change only pages unclaimed by other windows and precise
// owners. An alias repeats at its physical length and may start mid-source.
static amdf_status_t iree_hal_amd_fabric_asan_replace_shadow(
    iree_hal_amd_fabric_asan_t* state, uint64_t begin, uint64_t end,
    iree_hal_amd_asan_edit_t edit, amdf_memory_t* precise,
    amdf_status_t* out_failure) {
  amdf_memory_mapping_update_t updates[128];
  uint32_t count = 0;
  amdf_status_t status = AMDF_STATUS_OK;
  uint64_t cursor = begin;
  while (cursor < end && amdf_status_is_ok(status)) {
    uint64_t limit = end;
    const bool covered =
        iree_hal_amd_asan_poison_coverage(state, cursor, &limit);
    if (!precise) {
      if (covered) {
        cursor = limit;
        continue;
      }
      const iree_hal_amd_fabric_asan_interval_t* slab =
          iree_hal_amd_asan_seek(state->slabs, cursor);
      if (slab && slab->begin <= cursor) {
        cursor = slab->end;
        continue;
      }
      if (slab) {
        limit = iree_min(limit, slab->begin);
      }
    }
    uint64_t alias_offset = 0;
    if (covered || !precise) {
      const uint64_t size = state->alias_memory.info.byte_length;
      alias_offset = cursor % size;
      limit = iree_min(limit, cursor + size - alias_offset);
    }
    amdf_memory_t* memory = precise ? precise : state->alias_memory.handle;
    amdf_memory_t* previous = covered ? state->alias_memory.handle : NULL;
    const uint64_t offset = precise ? cursor - begin : alias_offset;
    const uint64_t previous_offset = covered ? alias_offset : 0;
    amdf_memory_t* next = edit == IREE_HAL_AMD_ASAN_INSTALL ? memory : previous;
    updates[count++] = (amdf_memory_mapping_update_t){
        .target_byte_offset = cursor,
        .byte_length = limit - cursor,
        .memory = next,
        .access = next ? state->access.requirements.access : 0,
        .source_byte_offset =
            edit == IREE_HAL_AMD_ASAN_INSTALL ? offset : previous_offset,
        .previous_memory =
            edit == IREE_HAL_AMD_ASAN_INSTALL ? previous : memory,
        .previous_source_byte_offset =
            edit == IREE_HAL_AMD_ASAN_INSTALL ? previous_offset : offset,
    };
    cursor = limit;
    if (count == IREE_ARRAYSIZE(updates)) {
      status = state->api->memory_reservation_update(state->shadow_reservation,
                                                     0, count, updates);
      count = 0;
    }
  }
  if (count) {
    status = state->api->memory_reservation_update(state->shadow_reservation, 0,
                                                   count, updates);
  }
  // A failed edit may have installed a prefix. Keep both sources until
  // reservation destruction and notify only after dropping every lock.
  if (iree_hal_amd_fabric_asan_latch_failure(state, status)) {
    *out_failure = status;
  }
  return status;
}

static iree_status_t iree_hal_amd_fabric_asan_premap_shadow(
    iree_hal_amd_fabric_asan_t* state) {
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_asan_allocate_shadow(
      state, state->config.shadow_slab_size, &state->alias_memory));
  // The reservation is still empty. Use the same native replacement batches
  // as sparse windows, with the entire address space as the initial window.
  amdf_status_t failure = AMDF_STATUS_OK;
  return IREE_HAL_AMD_STATUS_FROM_AMDF(
      iree_hal_amd_fabric_asan_replace_shadow(
          state, 0, state->config.shadow_size, IREE_HAL_AMD_ASAN_INSTALL, NULL,
          &failure),
      "ASAN shared poison aliases");
}

static iree_status_t iree_hal_amd_fabric_asan_commit_slab(
    iree_hal_amd_fabric_asan_t* state, uint64_t begin, uint64_t end,
    amdf_status_t* out_failure) {
  iree_hal_amd_fabric_asan_shadow_slab_t* slab = NULL;
  const uint64_t unit = state->application_info.mapping_granularity >>
                        state->config.shadow_scale_shift;
  const iree_host_size_t pages = (end - begin) / unit;
  const iree_host_size_t size =
      sizeof(*slab) +
      iree_bitmap_calculate_words(pages) * sizeof(slab->words[0]);
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(state->host_allocator, size, (void**)&slab));
  slab->mapped = (iree_bitmap_t){pages, slab->words};
  slab->interval.begin = begin;
  slab->interval.end = end;
  iree_status_t status = iree_hal_amd_fabric_asan_allocate_shadow(
      state, end - begin, &slab->memory);
  if (iree_status_is_ok(status)) {
    // Advice on other backing can fail while this slab is private.
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        iree_hal_amd_fabric_asan_failure(state), "ASAN shadow publication");
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_fabric_asan_free_slab(state, slab);
    return status;
  }
  iree_hal_amd_fabric_asan_replace_shadow(state, begin, end,
                                          IREE_HAL_AMD_ASAN_INSTALL,
                                          slab->memory.handle, out_failure);
  iree_slim_mutex_lock(&state->shadow_mutex);
  state->slabs = iree_hal_amd_asan_insert(state->slabs, &slab->interval);
  ++state->slab_count;
  state->slab_bytes += slab->memory.info.native_allocation_byte_length;
  iree_slim_mutex_unlock(&state->shadow_mutex);
  return IREE_HAL_AMD_STATUS_FROM_AMDF(iree_hal_amd_fabric_asan_failure(state),
                                       "ASAN precise shadow mapping");
}

// The directory no longer exposes this slab. New users of the same address
// will wait for growth_mutex while other committed ranges remain available.
static void iree_hal_amd_fabric_asan_retire_slab(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_shadow_slab_t* slab, amdf_status_t* out_failure) {
  const amdf_status_t status = iree_hal_amd_fabric_asan_replace_shadow(
      state, slab->interval.begin, slab->interval.end, IREE_HAL_AMD_ASAN_REMOVE,
      slab->memory.handle, out_failure);
  iree_slim_mutex_lock(&state->shadow_mutex);
  if (amdf_status_is_ok(status)) {
    --state->slab_count;
    state->slab_bytes -= slab->memory.info.native_allocation_byte_length;
  } else {
    state->slabs = iree_hal_amd_asan_insert(state->slabs, &slab->interval);
  }
  iree_slim_mutex_unlock(&state->shadow_mutex);
  if (amdf_status_is_ok(status)) {
    iree_hal_amd_fabric_asan_free_slab(state, slab);
  }
}

static void iree_hal_amd_fabric_asan_drop_shadow(
    iree_hal_amd_fabric_asan_t* state, uint64_t begin, uint64_t end) {
  amdf_status_t failure = AMDF_STATUS_OK;
  iree_slim_mutex_lock(&state->shadow_mutex);
  while (begin < end) {
    iree_hal_amd_fabric_asan_shadow_slab_t* slab =
        (iree_hal_amd_fabric_asan_shadow_slab_t*)iree_hal_amd_asan_seek(
            state->slabs, begin);
    begin = slab->interval.end;
    if (slab->users > 1 || iree_bitmap_any_set(slab->mapped)) {
      --slab->users;
      continue;
    }
    // Keep this last reference while acquiring exclusive native edit rights.
    iree_slim_mutex_unlock(&state->shadow_mutex);
    iree_slim_mutex_lock(&state->growth_mutex);
    iree_slim_mutex_lock(&state->shadow_mutex);
    if (--slab->users == 0 && iree_bitmap_none_set(slab->mapped) &&
        amdf_status_is_ok(iree_hal_amd_fabric_asan_failure(state))) {
      state->slabs = iree_hal_amd_asan_remove(state->slabs, &slab->interval);
      iree_slim_mutex_unlock(&state->shadow_mutex);
      iree_hal_amd_fabric_asan_retire_slab(state, slab, &failure);
      iree_slim_mutex_lock(&state->shadow_mutex);
    }
    iree_slim_mutex_unlock(&state->growth_mutex);
  }
  iree_slim_mutex_unlock(&state->shadow_mutex);
  if (!amdf_status_is_ok(failure)) {
    iree_hal_amd_fabric_asan_notify_failure(state, failure,
                                            "ASAN precise shadow removal");
  }
}

iree_status_t iree_hal_amd_fabric_asan_acquire_range(
    iree_hal_amd_fabric_asan_t* state, uint64_t address, uint64_t length) {
  if (!length) {
    return iree_ok_status();
  }
  if (address > state->config.application_window_size ||
      length > state->config.application_window_size - address) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "application range is outside ASAN shadow coverage");
  }
  const uint32_t shift = state->config.shadow_scale_shift;
  const uint64_t mask = state->shadow_granularity - 1;
  const uint64_t first = (address >> shift) & ~mask;
  const uint64_t end = (((address + length - 1) >> shift) | mask) + 1;
  uint64_t cursor = first;
  amdf_status_t failure = AMDF_STATUS_OK;
  iree_slim_mutex_lock(&state->shadow_mutex);
  iree_status_t status = IREE_HAL_AMD_STATUS_FROM_AMDF(
      iree_hal_amd_fabric_asan_failure(state), "ASAN shadow publication");
  while (cursor < end && iree_status_is_ok(status)) {
    iree_hal_amd_fabric_asan_interval_t* next =
        iree_hal_amd_asan_seek(state->slabs, cursor);
    if (next && next->begin <= cursor) {
      ++((iree_hal_amd_fabric_asan_shadow_slab_t*)next)->users;
      cursor = next->end;
      continue;
    }
    iree_slim_mutex_unlock(&state->shadow_mutex);
    iree_slim_mutex_lock(&state->growth_mutex);
    // Only the native editor mutates the index. Recheck after acquisition.
    next = iree_hal_amd_asan_seek(state->slabs, cursor);
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        iree_hal_amd_fabric_asan_failure(state), "ASAN shadow publication");
    if (iree_status_is_ok(status) && (!next || cursor < next->begin)) {
      const uint64_t limit =
          (cursor | (state->config.shadow_slab_size - 1)) + 1;
      uint64_t gap_end =
          iree_min(limit, next ? iree_min(end, next->begin) : end);
      // Only the two partially covered native pages can be shared with a
      // disjoint neighbor. Give each its own lifetime so a tiny survivor
      // cannot retain a large retired interior.
      if (cursor == first && address != (first << shift)) {
        gap_end = iree_min(gap_end, first + state->shadow_granularity);
      }
      if (cursor < end - state->shadow_granularity &&
          address + length != (end << shift)) {
        gap_end = iree_min(gap_end, end - state->shadow_granularity);
      }
      status = iree_hal_amd_fabric_asan_commit_slab(state, cursor, gap_end,
                                                    &failure);
    }
    iree_slim_mutex_lock(&state->shadow_mutex);
    iree_slim_mutex_unlock(&state->growth_mutex);
  }
  iree_slim_mutex_unlock(&state->shadow_mutex);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_fabric_asan_drop_shadow(state, first, cursor);
  }
  if (!amdf_status_is_ok(failure)) {
    iree_hal_amd_fabric_asan_notify_failure(state, failure,
                                            "ASAN precise shadow mapping");
  }
  return status;
}

void iree_hal_amd_fabric_asan_release_range(iree_hal_amd_fabric_asan_t* state,
                                            uint64_t address, uint64_t length) {
  if (!length) {
    return;
  }
  const uint32_t shift = state->config.shadow_scale_shift;
  iree_hal_amd_fabric_asan_drop_shadow(state, address >> shift,
                                       ((address + length - 1) >> shift) + 1);
}

// The caller holds shadow_mutex and has committed every intersected slab.
static amdf_status_t iree_hal_amd_fabric_asan_write_shadow(
    iree_hal_amd_fabric_asan_t* state, uint64_t offset, uint64_t length,
    uint8_t value) {
  amdf_status_t status = 0;
  while (length && amdf_status_is_ok(status)) {
    iree_hal_amd_fabric_asan_shadow_slab_t* slab =
        (iree_hal_amd_fabric_asan_shadow_slab_t*)iree_hal_amd_asan_seek(
            state->slabs, offset);
    // Pool advice may not allocate or discover missing shadow after handing
    // the backing to its caller. Slab acquisition establishes this invariant.
    IREE_ASSERT(slab && slab->interval.begin <= offset);
    const uint64_t slab_offset = offset - slab->interval.begin;
    const uint64_t count = iree_min(length, slab->interval.end - offset);
    memset(slab->memory.contents.data + slab_offset, value, count);
    status = state->api->host_mapping_cache_control(
        slab->memory.mapping, AMDF_HOST_CACHE_OPERATION_FLUSH, slab_offset,
        count);
    offset += count;
    length -= count;
  }
  return status;
}

iree_status_t iree_hal_amd_fabric_asan_publish_imported_range(
    iree_hal_amd_fabric_asan_t* state, uint64_t address, uint64_t length) {
  if (!length) {
    return iree_ok_status();
  }
  const uint32_t shift = state->config.shadow_scale_shift;
  const uint64_t end = address + length;
  const uint64_t first_shadow = address >> shift;
  const uint64_t end_shadow = end >> shift;
  const uint8_t tail = (uint8_t)(end & ((UINT64_C(1) << shift) - 1));
  iree_slim_mutex_lock(&state->shadow_mutex);
  amdf_status_t status = iree_hal_amd_fabric_asan_failure(state);
  if (amdf_status_is_ok(status)) {
    status = iree_hal_amd_fabric_asan_write_shadow(
        state, first_shadow, end_shadow - first_shadow, 0);
  }
  if (tail && amdf_status_is_ok(status)) {
    iree_hal_amd_fabric_asan_shadow_slab_t* slab =
        (iree_hal_amd_fabric_asan_shadow_slab_t*)iree_hal_amd_asan_seek(
            state->slabs, end_shadow);
    const uint8_t value =
        slab->memory.contents.data[end_shadow - slab->interval.begin];
    // An addressable granule remains fully addressable. A partial granule may
    // grow; poison becomes the imported range's accessible prefix.
    if (value && (value >= (1u << shift) || value < tail)) {
      status =
          iree_hal_amd_fabric_asan_write_shadow(state, end_shadow, 1, tail);
    }
  }
  const bool notify = iree_hal_amd_fabric_asan_latch_failure(state, status);
  iree_slim_mutex_unlock(&state->shadow_mutex);
  if (notify) {
    iree_hal_amd_fabric_asan_notify_failure(state, status,
                                            "ASAN imported shadow publication");
  }
  return IREE_HAL_AMD_STATUS_FROM_AMDF(status,
                                       "ASAN imported shadow publication");
}

void iree_hal_amd_fabric_asan_advise_range(iree_hal_amd_fabric_asan_t* state,
                                           uint64_t backing_address,
                                           uint64_t backing_length,
                                           uint64_t accessible_offset,
                                           uint64_t accessible_length) {
  if (!backing_length) {
    return;
  }
  const uint32_t shift = state->config.shadow_scale_shift;
  const uint64_t shadow = backing_address >> shift;
  const uint64_t accessible = shadow + (accessible_offset >> shift);
  const uint8_t tail =
      (uint8_t)(accessible_length & ((UINT64_C(1) << shift) - 1));
  iree_slim_mutex_lock(&state->shadow_mutex);
  amdf_status_t status = iree_hal_amd_fabric_asan_write_shadow(
      state, shadow, backing_length >> shift, IREE_HAL_AMD_ASAN_POISON);
  if (accessible_length && amdf_status_is_ok(status)) {
    status = iree_hal_amd_fabric_asan_write_shadow(
        state, accessible, accessible_length >> shift, 0);
    if (tail && amdf_status_is_ok(status)) {
      status = iree_hal_amd_fabric_asan_write_shadow(
          state, accessible + (accessible_length >> shift), 1, tail);
    }
  }
  const bool notify = iree_hal_amd_fabric_asan_latch_failure(state, status);
  iree_slim_mutex_unlock(&state->shadow_mutex);
  if (notify) {
    iree_hal_amd_fabric_asan_notify_failure(state, status,
                                            "ASAN shadow write publication");
  }
}

//===----------------------------------------------------------------------===//
// Virtual reservations
//===----------------------------------------------------------------------===//

typedef struct iree_hal_amd_asan_view_t {
  // Exact interval in this device's shadow, before native page rounding.
  iree_hal_amd_fabric_asan_interval_t window;
  // Device namespace covering this execution address.
  iree_hal_amd_fabric_asan_t* state;
  // Identity of the page table shared by one or more native consumers.
  uint32_t projection;
  // Other checked execution addresses of the same virtual buffer.
  struct iree_hal_amd_asan_view_t* next;
} iree_hal_amd_asan_view_t;

typedef struct iree_hal_amd_asan_reservation_t {
  // Backing interface shared by all subspans of this reservation.
  iree_hal_buffer_range_advice_t advice;
  // Allocator bounds common to all execution addresses.
  iree_hal_amd_asan_bounds_t bounds;
  // Checked addresses, each with its own physical presence.
  iree_hal_amd_asan_view_t* views;
} iree_hal_amd_asan_reservation_t;

// Fully premapped devices already have their poison source. Sparse devices
// share one source across all live windows, including their unbacked holes.
static iree_status_t iree_hal_amd_asan_cover(iree_hal_amd_asan_view_t* view) {
  iree_hal_amd_fabric_asan_t* state = view->state;
  amdf_status_t failure = AMDF_STATUS_OK;
  iree_slim_mutex_lock(&state->growth_mutex);
  iree_status_t status = IREE_HAL_AMD_STATUS_FROM_AMDF(
      iree_hal_amd_fabric_asan_failure(state), "ASAN virtual coverage");
  if (!state->alias_memory.handle && iree_status_is_ok(status)) {
    // Bound the physical cost of untouched space while amortizing the native
    // edit descriptors across large reservations.
    const uint64_t unit =
        iree_max(state->shadow_granularity,
                 state->memory.profile.allocation.byte_length_granularity);
    const uint64_t length = iree_min(state->config.shadow_slab_size,
                                     iree_max(unit, UINT64_C(16) << 20));
    iree_hal_amd_fabric_memory_t memory = {0};
    status = iree_hal_amd_fabric_asan_allocate_shadow(state, length, &memory);
    if (iree_status_is_ok(status)) {
      iree_slim_mutex_lock(&state->shadow_mutex);
      state->alias_memory = memory;
      iree_slim_mutex_unlock(&state->shadow_mutex);
    } else {
      iree_hal_amd_fabric_memory_deinitialize(state->api, state->event_sink,
                                              &memory);
    }
  }
  const uint64_t mask = state->shadow_granularity - 1;
  if (iree_status_is_ok(status)) {
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        iree_hal_amd_fabric_asan_replace_shadow(
            state, view->window.begin & ~mask,
            (view->window.end + mask) & ~mask, IREE_HAL_AMD_ASAN_INSTALL, NULL,
            &failure),
        "ASAN virtual poison mapping");
  }
  if (iree_status_is_ok(status)) {
    state->windows = iree_hal_amd_asan_insert(state->windows, &view->window);
  }
  iree_slim_mutex_unlock(&state->growth_mutex);
  if (!amdf_status_is_ok(failure)) {
    iree_hal_amd_fabric_asan_notify_failure(state, failure,
                                            "ASAN virtual poison mapping");
  }
  return status;
}

static void iree_hal_amd_asan_uncover(iree_hal_amd_asan_view_t* view) {
  iree_hal_amd_fabric_asan_t* state = view->state;
  amdf_status_t failure = AMDF_STATUS_OK;
  const uint64_t mask = state->shadow_granularity - 1;
  iree_slim_mutex_lock(&state->growth_mutex);
  state->windows = iree_hal_amd_asan_remove(state->windows, &view->window);
  if (state->shadow_mode == IREE_HAL_AMD_FABRIC_ASAN_SHADOW_MODE_SPARSE &&
      amdf_status_is_ok(iree_hal_amd_fabric_asan_failure(state))) {
    const amdf_status_t status = iree_hal_amd_fabric_asan_replace_shadow(
        state, view->window.begin & ~mask, (view->window.end + mask) & ~mask,
        IREE_HAL_AMD_ASAN_REMOVE, NULL, &failure);
    if (amdf_status_is_ok(status) && !state->windows) {
      iree_slim_mutex_lock(&state->shadow_mutex);
      iree_hal_amd_fabric_memory_t memory = state->alias_memory;
      state->alias_memory = (iree_hal_amd_fabric_memory_t){0};
      iree_slim_mutex_unlock(&state->shadow_mutex);
      iree_hal_amd_fabric_memory_deinitialize(state->api, state->event_sink,
                                              &memory);
    }
  }
  iree_slim_mutex_unlock(&state->growth_mutex);
  if (!amdf_status_is_ok(failure)) {
    iree_hal_amd_fabric_asan_notify_failure(state, failure,
                                            "ASAN virtual poison removal");
  }
}

typedef enum iree_hal_amd_asan_publication_e {
  IREE_HAL_AMD_ASAN_MAP,
  IREE_HAL_AMD_ASAN_UNMAP,
  IREE_HAL_AMD_ASAN_ADVISE,
} iree_hal_amd_asan_publication_t;

// Update native presence in the same critical section as the intersection
// with logical bounds. Advice skips holes and never edits a poison alias.
static amdf_status_t iree_hal_amd_asan_write_mapped(
    const iree_hal_amd_asan_bounds_t* bounds, iree_hal_amd_asan_view_t* view,
    iree_hal_amd_fabric_asan_shadow_slab_t* slab,
    iree_hal_amd_asan_publication_t publication, uint64_t begin, uint64_t end) {
  iree_hal_amd_fabric_asan_t* state = view->state;
  const uint32_t shift = state->config.shadow_scale_shift;
  const uint64_t unit = state->application_info.mapping_granularity >> shift;
  const uint64_t first = begin - slab->interval.begin;
  const uint64_t last = end - slab->interval.begin;
  uint8_t* target = slab->memory.contents.data;
  if (publication == IREE_HAL_AMD_ASAN_UNMAP) {
    iree_bitmap_reset_span(slab->mapped, first / unit, (last - first) / unit);
    memset(target + first, IREE_HAL_AMD_ASAN_POISON, last - first);
  } else {
    if (publication == IREE_HAL_AMD_ASAN_MAP) {
      iree_bitmap_set_span(slab->mapped, first / unit, (last - first) / unit);
    }
    // Bound bit scans by the edited interval, even for a small extension
    // inside an otherwise fully mapped cache.
    iree_bitmap_t mapped = slab->mapped;
    mapped.bit_count = iree_host_size_ceil_div(last, unit);
    iree_host_size_t page = iree_bitmap_find_first_set(mapped, first / unit);
    if (page == mapped.bit_count) {
      return AMDF_STATUS_OK;
    }
    while (page < mapped.bit_count) {
      const uint64_t start = iree_max(first, page * unit);
      page = iree_bitmap_find_first_unset(mapped, page);
      const uint64_t stop = iree_min(last, page * unit);
      const iree_hal_amd_asan_span_t span = {
          (slab->interval.begin + start - view->window.begin) << shift,
          (slab->interval.begin + stop - view->window.begin) << shift,
      };
      iree_hal_amd_asan_bounds_write(bounds, shift, span, target + start);
      if (page < mapped.bit_count) {
        page = iree_bitmap_find_first_set(mapped, page);
      }
    }
  }
  return state->api->host_mapping_cache_control(slab->memory.mapping,
                                                AMDF_HOST_CACHE_OPERATION_FLUSH,
                                                first, last - first);
}

static amdf_status_t iree_hal_amd_asan_publish(
    iree_hal_amd_asan_bounds_t* bounds, iree_hal_amd_asan_view_t* view,
    iree_hal_amd_asan_publication_t publication,
    iree_hal_amd_asan_span_t span) {
  iree_hal_amd_fabric_asan_t* state = view->state;
  const uint32_t shift = state->config.shadow_scale_shift;
  uint64_t cursor = view->window.begin + (span.begin >> shift);
  const uint64_t end = view->window.begin + (span.end >> shift);
  amdf_status_t status = iree_hal_amd_fabric_asan_failure(state);
  while (cursor < end && amdf_status_is_ok(status)) {
    iree_slim_mutex_lock(&bounds->mutex);
    iree_slim_mutex_lock(&state->shadow_mutex);
    iree_hal_amd_fabric_asan_shadow_slab_t* slab =
        (iree_hal_amd_fabric_asan_shadow_slab_t*)iree_hal_amd_asan_seek(
            state->slabs, cursor);
    bool retire = false;
    const uint64_t begin = slab ? iree_max(cursor, slab->interval.begin) : end;
    if (begin < end) {
      cursor = iree_min(end, slab->interval.end);
      status = iree_hal_amd_asan_write_mapped(bounds, view, slab, publication,
                                              begin, cursor);
      // Transfer a last presence reference to the native retirement path.
      // Other installed ranges can still advance while removal is pending.
      if (publication == IREE_HAL_AMD_ASAN_UNMAP && !slab->users &&
          iree_bitmap_none_set(slab->mapped)) {
        ++slab->users;
        retire = true;
      }
    } else {
      cursor = end;
    }
    const bool notify = iree_hal_amd_fabric_asan_latch_failure(state, status);
    iree_slim_mutex_unlock(&state->shadow_mutex);
    iree_slim_mutex_unlock(&bounds->mutex);
    if (notify) {
      iree_hal_amd_fabric_asan_notify_failure(
          state, status, "ASAN virtual shadow publication");
    }
    if (retire) {
      iree_hal_amd_fabric_asan_drop_shadow(state, begin, cursor);
    }
    status = iree_hal_amd_fabric_asan_failure(state);
  }
  return status;
}

static iree_status_t iree_hal_amd_asan_prepare_virtual(
    void* user_data, const iree_hal_asan_pool_options_t* options,
    iree_hal_buffer_asan_preparation_t* preparation) {
  iree_hal_amd_asan_reservation_t* reservation = user_data;
  if (preparation) {
    preparation->owner = NULL;
  }
  iree_status_t status = iree_ok_status();
  for (iree_hal_amd_asan_view_t* view = reservation->views;
       view && iree_status_is_ok(status); view = view->next) {
    if (options->shadow_granule_size !=
        view->state->pool_options.shadow_granule_size) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "ASAN pool and device shadow granules differ");
    } else {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_fabric_asan_failure(view->state),
          "ASAN virtual range admission");
    }
  }
  if (preparation && iree_status_is_ok(status)) {
    status =
        iree_hal_amd_asan_bounds_prepare(&reservation->bounds, preparation);
  }
  return status;
}

static void iree_hal_amd_asan_advise_virtual(
    void* user_data, iree_device_size_t offset,
    iree_hal_asan_range_advice_flags_t flags,
    const iree_hal_asan_allocation_layout_t* layout) {
  iree_hal_amd_asan_reservation_t* reservation = user_data;
  const iree_hal_amd_asan_span_t span = {offset,
                                         offset + layout->backing_length};
  iree_hal_amd_asan_span_t live = {0};
  if (flags == IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED) {
    live.begin = offset + layout->user_offset;
    live.end = live.begin + layout->user_length;
  }
  const iree_hal_amd_asan_span_t changed =
      iree_hal_amd_asan_bounds_update(&reservation->bounds, span, live);
  for (iree_hal_amd_asan_view_t* view = reservation->views; view;
       view = view->next) {
    // Publish from the current bounds even if another mapping completed
    // between the logical edit and this address. Failures reach the device.
    iree_hal_amd_asan_publish(&reservation->bounds, view,
                              IREE_HAL_AMD_ASAN_ADVISE, changed);
  }
}

iree_status_t iree_hal_amd_fabric_asan_register_virtual(
    iree_hal_amd_fabric_asan_t* state, uint32_t projection, uint64_t address,
    uint64_t length, iree_allocator_t host_allocator,
    const iree_hal_buffer_range_advice_t** inout_advice) {
  const uint64_t limit = state->config.application_window_size;
  if (address > limit || length > limit - address) {
    return iree_make_status(
        IREE_STATUS_OUT_OF_RANGE,
        "virtual reservation exceeds ASAN address coverage");
  }
  const uint32_t shift = state->config.shadow_scale_shift;
  iree_hal_amd_asan_reservation_t* reservation =
      *inout_advice ? (*inout_advice)->user_data : NULL;
  iree_hal_amd_asan_view_t* existing = reservation ? reservation->views : NULL;
  while (existing && (existing->state != state ||
                      existing->window.begin != (address >> shift))) {
    existing = existing->next;
  }
  if (existing) {
    return iree_ok_status();
  }
  if (!reservation) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc(
        host_allocator, sizeof(*reservation), (void**)&reservation));
    iree_hal_amd_asan_bounds_initialize(length, shift, host_allocator,
                                        &reservation->bounds);
    reservation->advice = (iree_hal_buffer_range_advice_t){
        .user_data = reservation,
        .prepare_asan = iree_hal_amd_asan_prepare_virtual,
        .advise_asan = iree_hal_amd_asan_advise_virtual,
    };
  }
  iree_hal_amd_asan_view_t* view = NULL;
  iree_status_t status =
      iree_allocator_malloc(host_allocator, sizeof(*view), (void**)&view);
  if (iree_status_is_ok(status)) {
    view->state = state;
    view->projection = projection;
    view->window.begin = address >> shift;
    view->window.end = (address + length) >> shift;
    status = iree_hal_amd_asan_cover(view);
  }
  if (iree_status_is_ok(status)) {
    // An imported neighbor can keep a precise page alive across VA reuse.
    // Clear only the bytes newly owned by this empty reservation.
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        iree_hal_amd_asan_publish(&reservation->bounds, view,
                                  IREE_HAL_AMD_ASAN_UNMAP,
                                  reservation->bounds.root.span),
        "ASAN initial virtual shadow");
    if (!iree_status_is_ok(status)) {
      iree_hal_amd_asan_uncover(view);
    }
  }
  if (iree_status_is_ok(status)) {
    view->next = reservation->views;
    reservation->views = view;
    *inout_advice = &reservation->advice;
  } else {
    iree_allocator_free(host_allocator, view);
    if (!*inout_advice) {
      iree_hal_amd_asan_bounds_deinitialize(&reservation->bounds);
      iree_allocator_free(host_allocator, reservation);
    }
  }
  return status;
}

void iree_hal_amd_fabric_asan_unregister_virtual(
    const iree_hal_buffer_range_advice_t* advice) {
  iree_hal_amd_asan_reservation_t* reservation = advice->user_data;
  iree_allocator_t host_allocator = reservation->bounds.host_allocator;
  while (reservation->views) {
    iree_hal_amd_asan_view_t* view = reservation->views;
    reservation->views = view->next;
    iree_hal_amd_asan_publish(&reservation->bounds, view,
                              IREE_HAL_AMD_ASAN_UNMAP,
                              reservation->bounds.root.span);
    iree_hal_amd_asan_uncover(view);
    iree_allocator_free(host_allocator, view);
  }
  iree_hal_amd_asan_bounds_deinitialize(&reservation->bounds);
  iree_allocator_free(host_allocator, reservation);
}

void iree_hal_amd_fabric_asan_detach_virtual(
    const iree_hal_buffer_range_advice_t* advice, uint32_t projection) {
  iree_hal_amd_asan_reservation_t* reservation = advice->user_data;
  for (iree_hal_amd_asan_view_t* view = reservation->views; view;
       view = view->next) {
    if (view->projection == projection) {
      // Native detach has proven the application sources releasable. Shadow
      // failure stops checked work without blocking this cleanup path.
      iree_hal_amd_asan_publish(&reservation->bounds, view,
                                IREE_HAL_AMD_ASAN_UNMAP,
                                reservation->bounds.root.span);
    }
  }
}

static bool iree_hal_amd_asan_has_data(
    const amdf_memory_mapping_update_t* update) {
  return update->memory &&
         iree_any_bit_set(update->access,
                          AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE);
}

iree_status_t iree_hal_amd_fabric_asan_update_virtual(
    const iree_hal_buffer_range_advice_t* advice, uint32_t projection,
    amdf_memory_reservation_t* native, uint32_t ordinal, uint32_t count,
    const amdf_memory_mapping_update_t* updates) {
  iree_hal_amd_asan_reservation_t* reservation = advice->user_data;
  iree_status_t status = iree_ok_status();
  // Prepare all checked addresses sharing these native translations before
  // editing a single application page. This also pins overlapping slabs.
  uint64_t acquired = 0;
  for (iree_hal_amd_asan_view_t* view = reservation->views;
       view && iree_status_is_ok(status); view = view->next) {
    if (view->projection != projection) {
      continue;
    }
    const uint64_t base = view->window.begin
                          << view->state->config.shadow_scale_shift;
    for (uint32_t i = 0; i < count && iree_status_is_ok(status); ++i) {
      if (iree_hal_amd_asan_has_data(&updates[i])) {
        status = iree_hal_amd_fabric_asan_acquire_range(
            view->state, base + updates[i].target_byte_offset,
            updates[i].byte_length);
        if (iree_status_is_ok(status)) {
          ++acquired;
        }
      }
    }
  }
  if (iree_status_is_ok(status)) {
    const amdf_api_t* api = reservation->views->state->api;
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        api->memory_reservation_update(native, ordinal, count, updates),
        "memory_reservation_update");
  }
  // A partial native failure invalidates the group. Leave presence unchanged
  // until checked detach. On success publish every affected address before
  // the queue signals completion, then drop exactly the staged references.
  const bool installed = iree_status_is_ok(status);
  for (iree_hal_amd_asan_view_t* view = reservation->views; view;
       view = view->next) {
    if (view->projection != projection) {
      continue;
    }
    const uint64_t base = view->window.begin
                          << view->state->config.shadow_scale_shift;
    for (uint32_t i = 0; i < count && (installed || acquired); ++i) {
      const amdf_memory_mapping_update_t* update = &updates[i];
      const bool mapped = iree_hal_amd_asan_has_data(update);
      if (installed) {
        const iree_hal_amd_asan_span_t span = {
            update->target_byte_offset,
            update->target_byte_offset + update->byte_length};
        iree_hal_amd_asan_publish(
            &reservation->bounds, view,
            mapped ? IREE_HAL_AMD_ASAN_MAP : IREE_HAL_AMD_ASAN_UNMAP, span);
      }
      if (mapped) {
        --acquired;
        iree_hal_amd_fabric_asan_release_range(
            view->state, base + update->target_byte_offset,
            update->byte_length);
      }
    }
    if (iree_status_is_ok(status)) {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          iree_hal_amd_fabric_asan_failure(view->state),
          "ASAN virtual mapping publication");
    }
  }
  return status;
}

//===----------------------------------------------------------------------===//
// Application backing and teardown
//===----------------------------------------------------------------------===//

iree_status_t iree_hal_amd_fabric_asan_map_application(
    iree_hal_amd_fabric_asan_t* state, amdf_memory_t* memory,
    uint32_t memory_access_ordinal, uint64_t length, uint64_t alignment,
    iree_hal_amd_fabric_asan_application_range_t** out_range) {
  *out_range = NULL;
  const uint64_t granularity = state->application_info.mapping_granularity;
  uint64_t address = 0;
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_asan_reserve_application_range(
      state, length, iree_max(alignment, granularity), &address, out_range));
  const amdf_memory_mapping_update_t update = {
      .target_byte_offset = address - state->application_info.address,
      .byte_length = length,
      .memory = memory,
      .memory_access_ordinal = memory_access_ordinal,
      .access = state->application_info.access,
  };
  iree_slim_mutex_lock(&state->application_mutex);
  const amdf_status_t status = state->api->memory_reservation_update(
      state->application_reservation, 0, 1, &update);
  if (!amdf_status_is_ok(status)) {
    // An application mapping failure invalidates the complete native group.
    // Keep proposed backing and native parents alive; no individual-range
    // detach can establish safety for a partially applied failed group.
    state->cleanup_blocked = true;
  }
  const bool notify = iree_hal_amd_fabric_asan_latch_failure(state, status);
  iree_slim_mutex_unlock(&state->application_mutex);
  if (notify) {
    iree_hal_amd_fabric_asan_notify_failure(state, status,
                                            "ASAN application mapping");
  }
  return iree_status_annotate_f(
      IREE_HAL_AMD_STATUS_FROM_AMDF(status, "ASAN application mapping"),
      "offset=%" PRIu64 " length=%" PRIu64 " granularity=%" PRIu64,
      update.target_byte_offset, length, granularity);
}

bool iree_hal_amd_fabric_asan_unmap_application(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_amd_fabric_asan_application_range_t* range, amdf_memory_t* memory,
    uint32_t memory_access_ordinal) {
  if (!range) {
    return true;
  }
  const amdf_memory_mapping_update_t update = {
      .target_byte_offset = range->address - state->application_info.address,
      .byte_length = range->length,
      .previous_memory = memory,
      .previous_memory_access_ordinal = memory_access_ordinal,
  };
  iree_slim_mutex_lock(&state->application_mutex);
  amdf_status_t status = 0;
  bool notify = false;
  if (state->cleanup_blocked) {
    status = amdf_make_api_status(AMDF_STATUS_CODE_FAILED_PRECONDITION);
  } else {
    status = state->api->memory_reservation_update(
        state->application_reservation, 0, 1, &update);
    if (!amdf_status_is_ok(status)) {
      state->cleanup_blocked = true;
      notify = iree_hal_amd_fabric_asan_latch_failure(state, status);
    }
  }
  iree_slim_mutex_unlock(&state->application_mutex);
  if (notify) {
    iree_hal_amd_fabric_asan_notify_failure(state, status,
                                            "ASAN application removal");
  }
  if (!amdf_status_is_ok(status)) {
    return false;
  }
  iree_hal_amd_fabric_asan_release_application_range(state, range);
  return true;
}

void iree_hal_amd_fabric_asan_query_statistics(
    iree_hal_amd_fabric_asan_t* state,
    iree_hal_device_asan_observation_t* out_statistics) {
  *out_statistics = (iree_hal_device_asan_observation_t){
      .flags = IREE_HAL_DEVICE_ASAN_OBSERVATION_FLAG_ALL};
  iree_slim_mutex_lock(&state->quarantine_mutex);
  out_statistics->quarantine_size = state->quarantine_size;
  out_statistics->quarantine_eviction_count = state->quarantine_eviction_count;
  iree_slim_mutex_unlock(&state->quarantine_mutex);
  iree_slim_mutex_lock(&state->shadow_mutex);
  out_statistics->shadow_mapped_slab_count = state->slab_count;
  out_statistics->shadow_committed_size =
      state->slab_bytes +
      state->alias_memory.info.native_allocation_byte_length;
  iree_slim_mutex_unlock(&state->shadow_mutex);
}

bool iree_hal_amd_fabric_asan_deinitialize(iree_hal_amd_fabric_asan_t* state) {
  if (!state->api) {
    return true;
  }
  if (state->cleanup_blocked) {
    return false;
  }
  iree_hal_amd_fabric_asan_flush_quarantine(state);
  if (state->cleanup_blocked) {
    return false;
  }
  amdf_memory_reservation_t** reservations[] = {&state->application_reservation,
                                                &state->shadow_reservation};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(reservations); ++i) {
    if (!*reservations[i]) {
      continue;
    }
    const amdf_status_t status =
        state->api->memory_reservation_destroy(*reservations[i]);
    *reservations[i] = NULL;
    if (!amdf_status_is_ok(status)) {
      state->cleanup_blocked = true;
      if (iree_hal_amd_fabric_asan_latch_failure(state, status)) {
        iree_hal_amd_fabric_asan_notify_failure(state, status,
                                                "ASAN reservation removal");
      }
      return false;
    }
  }
  while (state->slabs) {
    iree_hal_amd_fabric_asan_shadow_slab_t* slab =
        (iree_hal_amd_fabric_asan_shadow_slab_t*)state->slabs;
    state->slabs = iree_hal_amd_asan_remove(state->slabs, &slab->interval);
    iree_hal_amd_fabric_asan_free_slab(state, slab);
  }
  iree_hal_amd_fabric_memory_deinitialize(state->api, state->event_sink,
                                          &state->alias_memory);
  iree_hal_amd_fabric_asan_application_range_free_list(
      state, state->application_free_ranges);
  iree_slim_mutex_deinitialize(&state->quarantine_mutex);
  iree_slim_mutex_deinitialize(&state->application_mutex);
  iree_slim_mutex_deinitialize(&state->growth_mutex);
  iree_slim_mutex_deinitialize(&state->shadow_mutex);
  *state = (iree_hal_amd_fabric_asan_t){0};
  return true;
}
