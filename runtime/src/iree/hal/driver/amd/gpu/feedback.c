// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/amd/gpu/feedback.h"

#include <string.h>

#include "iree/base/internal/atomics.h"
#include "iree/base/internal/debugging.h"
#include "iree/base/internal/math.h"
#include "iree/hal/device.h"
#include "iree/hal/driver/amd/status.h"

// This is the existing device channel capacity, backed once and mapped twice.
#define IREE_HAL_AMD_GPU_FEEDBACK_CAPACITY (2u * 1024u * 1024u)

static iree_status_t iree_hal_amd_gpu_feedback_initialize_ring(
    const iree_hal_amd_fabric_memory_options_t* memory,
    uint32_t address_domain_ordinal, iree_hal_amd_gpu_feedback_t* feedback) {
  const iree_hal_amd_gpu_context_t* context = feedback->context;
  const amdf_api_t* api = context->api;
  amdf_memory_reservation_capabilities_t capabilities[2] = {
      {.type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES,
       .structure_size = sizeof(capabilities[0])},
      {.type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES,
       .structure_size = sizeof(capabilities[1])},
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->instance_query_host_memory_reservation_capabilities(
          context->fabric->instance, &capabilities[0]),
      "feedback host reservation capabilities"));
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->device_query_memory_reservation_capabilities(
          context->device, address_domain_ordinal, &capabilities[1]),
      "feedback device reservation capabilities"));
  uint64_t capacity = IREE_HAL_AMD_GPU_FEEDBACK_CAPACITY;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(capabilities); ++i) {
    capacity = iree_max(capacity, capabilities[i].reservation_granularity);
    capacity = iree_max(capacity, capabilities[i].mapping_granularity);
  }
  capacity = iree_math_round_up_to_pow2_u64(capacity);
  if (!capacity || capacity > UINT64_MAX / 2) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "GPU feedback ring geometry overflows");
  }
  const amdf_memory_access_t permissions =
      AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE;
  amdf_memory_device_access_t access = memory->accesses[0];
  access.requirements.access = permissions | capabilities[1].required_access;
  access.requirements.flags |= AMDF_MEMORY_FLAG_MAPPING_SOURCE;
  iree_hal_amd_fabric_memory_options_t ring_options = *memory;
  ring_options.access_count = 1;
  ring_options.accesses = &access;
  ring_options.host_access = 0;
  ring_options.required_flags |= AMDF_MEMORY_FLAG_HOST_MAPPING_SOURCE |
                                 capabilities[0].required_source_flags |
                                 capabilities[1].required_source_flags;
  amdf_memory_access_capabilities_t access_capabilities = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES,
      .structure_size = sizeof(access_capabilities),
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->memory_scope_query_device_profile(
          memory->scope, memory->profile.ordinal, 1, &access,
          &ring_options.profile, &access_capabilities),
      "feedback ring memory profile"));
  IREE_RETURN_IF_ERROR(iree_hal_amd_fabric_memory_allocate(
      api, &ring_options, capacity, capacity, context->event_sink,
      &feedback->ring_memory, NULL));
  const amdf_memory_reservation_access_t accesses[2] = {
      {.address_domain_ordinal = AMDF_ADDRESS_DOMAIN_ORDINAL_NONE,
       .access = permissions,
       .mapping_granularity = capacity},
      {.device = context->device,
       .address_domain_ordinal = address_domain_ordinal,
       .access = access.requirements.access,
       .mapping_granularity = capacity},
  };
  const amdf_memory_reservation_create_info_t create_info = {
      .type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO,
      .structure_size = sizeof(create_info),
      .byte_length = capacity * 2,
      .minimum_alignment = capacity,
      .access_count = IREE_ARRAYSIZE(accesses),
      .accesses = accesses,
  };
  IREE_RETURN_IF_ERROR(IREE_HAL_AMD_STATUS_FROM_AMDF(
      api->memory_reservation_create(context->fabric->instance, &create_info,
                                     &feedback->reservation),
      "feedback circular reservation"));
  iree_status_t status = iree_ok_status();
  for (uint32_t i = 0;
       i < IREE_ARRAYSIZE(accesses) && iree_status_is_ok(status); ++i) {
    amdf_memory_reservation_access_info_t info = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_ACCESS_INFO,
        .structure_size = sizeof(info),
    };
    status =
        IREE_HAL_AMD_STATUS_FROM_AMDF(api->memory_reservation_query_access_info(
                                          feedback->reservation, i, &info),
                                      "feedback reservation address");
    if (iree_status_is_ok(status) && info.mapping_access_ordinal == i) {
      const amdf_memory_mapping_update_t updates[2] = {
          {.byte_length = capacity,
           .memory = feedback->ring_memory.handle,
           .access = accesses[i].access},
          {.target_byte_offset = capacity,
           .byte_length = capacity,
           .memory = feedback->ring_memory.handle,
           .access = accesses[i].access},
      };
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          api->memory_reservation_update(feedback->reservation, i,
                                         IREE_ARRAYSIZE(updates), updates),
          "feedback circular aliases");
    }
    if (iree_status_is_ok(status)) {
      if (i == 0) {
        feedback->ring = (uint8_t*)(uintptr_t)info.address;
      } else {
        feedback->control->ring_base = info.address;
      }
    }
  }
  if (iree_status_is_ok(status)) {
    feedback->control->ring_capacity = capacity;
    memset(feedback->ring, 0, capacity);
  }
  return status;
}

iree_status_t iree_hal_amd_gpu_feedback_initialize(
    iree_hal_amd_gpu_context_t* context, iree_hal_device_t* device,
    const iree_hal_amd_fabric_memory_options_t* memory,
    uint32_t address_domain_ordinal, iree_allocator_t host_allocator,
    iree_hal_amd_gpu_feedback_t* out_feedback) {
  *out_feedback = (iree_hal_amd_gpu_feedback_t){0};
  // The existing compiler signal ABI uses the same ID for mailbox and sendmsg.
  // Admit only native operands that this ABI represents exactly.
  if (!context->event ||
      context->event_info.format != AMDF_GPU_EVENT_FORMAT_KFD_SIGNAL ||
      context->event_info.format_version != 1 ||
      context->event_info.trigger_data !=
          context->event_info.interrupt_context) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "GPU feedback requires native shader notification "
                            "operands supported by the executable signal ABI");
  }
  out_feedback->context = context;
  out_feedback->device = device;
  out_feedback->device_id = iree_hal_device_id(device);
  iree_hal_amd_gpu_source_context_registry_initialize(host_allocator,
                                                      &out_feedback->sources);
  iree_status_t status = iree_hal_amd_fabric_memory_allocate(
      context->api, memory, 128, 64, context->event_sink,
      &out_feedback->control_memory, NULL);
  if (iree_status_is_ok(status)) {
    amdf_memory_access_info_t access = {
        .type = AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_INFO,
        .structure_size = sizeof(access),
    };
    status = IREE_HAL_AMD_STATUS_FROM_AMDF(
        context->api->memory_query_access_info(
            out_feedback->control_memory.handle, 0, &access),
        "feedback control memory access");
    // Both dropped-packet accounting and shader notification use 64-bit ADD.
    // Coherent ordinary loads/stores do not establish this backing capability.
    if (iree_status_is_ok(status) &&
        !iree_any_bit_set(access.atomic_operations_64,
                          AMDF_ATOMIC_OPERATION_ADD)) {
      status = iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "GPU feedback requires control memory supporting 64-bit atomic "
          "addition; native backing supports operation mask 0x%016" PRIX64,
          access.atomic_operations_64);
    }
  }
  uint64_t control_address = 0;
  if (iree_status_is_ok(status)) {
    if (!iree_all_bits_set(out_feedback->control_memory.host_properties,
                           IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK)) {
      status =
          iree_make_status(IREE_STATUS_UNAVAILABLE,
                           "GPU feedback requires coherent write-back control");
    } else {
      status = IREE_HAL_AMD_STATUS_FROM_AMDF(
          context->api->memory_query_address(
              out_feedback->control_memory.handle, 0, AMDF_MEMORY_ADDRESS_GPU,
              &control_address),
          "feedback control address");
    }
  }
  if (iree_status_is_ok(status)) {
    memset(out_feedback->control_memory.contents.data, 0, 128);
    out_feedback->control = (void*)out_feedback->control_memory.contents.data;
    out_feedback->control->record_length = sizeof(*out_feedback->control);
    out_feedback->control->flags = 1;
    // Native USER signal: kind, value, mailbox, and event ID at ABI offsets.
    uint8_t* signal = out_feedback->control_memory.contents.data + 64;
    out_feedback->notification_value = (iree_atomic_int64_t*)(signal + 8);
    iree_unaligned_store_le_u64(signal, 1);
    iree_unaligned_store_le_u64(signal + 16,
                                context->event_info.mailbox_address);
    iree_unaligned_store_le_u32(signal + 24, context->event_info.trigger_data);
    status = iree_hal_amd_gpu_feedback_initialize_ring(
        memory, address_domain_ordinal, out_feedback);
  }
  if (iree_status_is_ok(status)) {
    out_feedback->config = (iree_hal_amd_gpu_feedback_config_t){
        .record_length = sizeof(out_feedback->config),
        .flags = 1,
        .channel_base = control_address,
        .notify_signal = control_address + 64,
    };
  } else {
    iree_hal_amd_gpu_feedback_deinitialize(out_feedback);
  }
  return status;
}

typedef enum iree_hal_amd_gpu_feedback_drain_mode_e {
  IREE_HAL_AMD_GPU_FEEDBACK_POLL,
  IREE_HAL_AMD_GPU_FEEDBACK_JOINED,
  IREE_HAL_AMD_GPU_FEEDBACK_TERMINAL,
} iree_hal_amd_gpu_feedback_drain_mode_t;

static bool iree_hal_amd_gpu_feedback_drain_packets(
    iree_hal_amd_gpu_feedback_t* feedback,
    iree_hal_amd_gpu_feedback_drain_mode_t mode,
    iree_hal_amd_gpu_completion_scope_t* scope);

bool iree_hal_amd_gpu_feedback_deinitialize(
    iree_hal_amd_gpu_feedback_t* feedback) {
  if (!feedback->context) {
    return true;
  }
  iree_hal_amd_gpu_context_t* context = feedback->context;
  if (feedback->ring) {
    // A producer may have finished a reservation between the terminal
    // broadcast and native inactivation. All producers and consumers have
    // now joined, and both the host aliases and site table are still live.
    iree_hal_amd_gpu_feedback_drain_packets(
        feedback, IREE_HAL_AMD_GPU_FEEDBACK_TERMINAL, NULL);
  }
  if (feedback->control &&
      !iree_atomic_load(&feedback->channel_failure,
                        iree_memory_order_relaxed) &&
      feedback->control->read_tail != feedback->control->reservation_head) {
    iree_status_t status = iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "GPU feedback has an unpublished reservation after producer shutdown");
    iree_hal_amd_gpu_context_report_status(context, feedback->device, status);
    iree_status_free(status);
  }
  if (feedback->reservation) {
    amdf_status_t status =
        context->api->memory_reservation_destroy(feedback->reservation);
    feedback->reservation = NULL;
    if (!amdf_status_is_ok(status)) {
      iree_atomic_store(&context->cleanup_blocked, 1,
                        iree_memory_order_relaxed);
      iree_hal_amd_gpu_context_report(context, status,
                                      "feedback alias removal");
      return false;
    }
  }
  iree_hal_amd_fabric_memory_deinitialize(context->api, context->event_sink,
                                          &feedback->ring_memory);
  iree_hal_amd_fabric_memory_deinitialize(context->api, context->event_sink,
                                          &feedback->control_memory);
  iree_hal_amd_gpu_source_context_registry_deinitialize(&feedback->sources);
  *feedback = (iree_hal_amd_gpu_feedback_t){0};
  return true;
}

static uint64_t iree_hal_amd_gpu_feedback_load(const uint64_t* value) {
  return (uint64_t)iree_atomic_load((const iree_atomic_int64_t*)value,
                                    iree_memory_order_acquire);
}

static iree_status_t iree_hal_amd_gpu_feedback_publish(
    iree_hal_amd_gpu_feedback_t* feedback,
    const iree_hal_amd_gpu_feedback_packet_t* packet,
    iree_hal_amd_gpu_feedback_drain_mode_t mode) {
  const iree_host_size_t length = packet->record_length - packet->header_length;
  const uint8_t* payload = (const uint8_t*)packet + packet->header_length;
  const uint32_t minimum_length = packet->kind == 4 ? 120u : 64u;
  if ((packet->kind != 1 && packet->kind != 4 && packet->kind != 5) ||
      length < minimum_length ||
      iree_unaligned_load_le_u32(payload) < minimum_length ||
      iree_unaligned_load_le_u32(payload) > length ||
      iree_unaligned_load_le_u32(payload + 4) != 0) {
    return iree_make_status(
        IREE_STATUS_DATA_LOSS,
        "unsupported GPU feedback packet kind %u or report layout",
        packet->kind);
  }
  const iree_hal_amd_gpu_source_context_t* source =
      (const void*)(uintptr_t)packet->source_context;
  // Device publication is the handoff from the executable-loading thread.
  IREE_TSAN_ACQUIRE((void*)source);
  iree_hal_device_asan_report_t asan = {0};
  iree_hal_device_tsan_report_t tsan = {0};
  iree_hal_device_ubsan_report_t ubsan = {0};
  // Dispatch-wide diagnostics have no instrumentation site. Zero is a valid
  // site index and must not attribute those reports to the first instruction.
  uint64_t site_id = UINT64_MAX;
  iree_const_byte_span_t report;
  if (packet->kind == 1) {
    const uint32_t access_kind = iree_unaligned_load_le_u32(payload + 8);
    asan = (iree_hal_device_asan_report_t){
        .record_length = sizeof(asan),
        .abi_version = IREE_HAL_DEVICE_ASAN_REPORT_ABI_VERSION_0,
        .access_kind = access_kind <= IREE_HAL_DEVICE_ASAN_ACCESS_KIND_ATOMIC
                           ? access_kind
                           : IREE_HAL_DEVICE_ASAN_ACCESS_KIND_UNKNOWN,
        .flags = iree_unaligned_load_le_u32(payload + 12),
        .fault_address = iree_unaligned_load_le_u64(payload + 16),
        .access_length = iree_unaligned_load_le_u64(payload + 24),
        .site_id = iree_unaligned_load_le_u64(payload + 32),
        .shadow_address = iree_unaligned_load_le_u64(payload + 40),
        .shadow_value = iree_unaligned_load_le_u64(payload + 48),
        .workgroup_id = {packet->source_workgroup_id_x},
        .workitem_id = {packet->source_workitem_id_x},
        .source_dispatch_ptr = packet->source_dispatch_ptr,
    };
    site_id = asan.site_id;
    report = iree_make_const_byte_span(&asan, sizeof(asan));
  } else if (packet->kind == 4) {
    const uint32_t check_kind = iree_unaligned_load_le_u32(payload + 8);
    tsan = (iree_hal_device_tsan_report_t){
        .record_length = sizeof(tsan),
        .abi_version = IREE_HAL_DEVICE_TSAN_REPORT_ABI_VERSION_0,
        .check_kind =
            check_kind <=
                    IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY
                ? check_kind
                : IREE_HAL_DEVICE_TSAN_CHECK_KIND_UNKNOWN,
        .flags = iree_unaligned_load_le_u32(payload + 12),
        .source_dispatch_ptr = packet->source_dispatch_ptr,
    };
    if (tsan.check_kind == IREE_HAL_DEVICE_TSAN_CHECK_KIND_DATA_RACE) {
      const uint32_t memory_space = iree_unaligned_load_le_u32(payload + 16);
      const uint32_t current_access = iree_unaligned_load_le_u32(payload + 20);
      const uint32_t prior_access = iree_unaligned_load_le_u32(payload + 24);
      iree_hal_device_tsan_data_race_report_t* data_race =
          &tsan.detail.data_race;
      *data_race = (iree_hal_device_tsan_data_race_report_t){
          .memory_space =
              memory_space <= IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_PRIVATE
                  ? memory_space
                  : IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_UNKNOWN,
          .current_access_kind =
              current_access <= IREE_HAL_DEVICE_TSAN_ACCESS_KIND_ATOMIC
                  ? current_access
                  : IREE_HAL_DEVICE_TSAN_ACCESS_KIND_UNKNOWN,
          .prior_access_kind =
              prior_access <= IREE_HAL_DEVICE_TSAN_ACCESS_KIND_ATOMIC
                  ? prior_access
                  : IREE_HAL_DEVICE_TSAN_ACCESS_KIND_UNKNOWN,
          .access_length = iree_unaligned_load_le_u32(payload + 28),
          .current_site_id = iree_unaligned_load_le_u64(payload + 32),
          .prior_site_id = iree_unaligned_load_le_u64(payload + 40),
          .memory_address = iree_unaligned_load_le_u64(payload + 48),
          .shadow_address = iree_unaligned_load_le_u64(payload + 56),
          .shadow_value = iree_unaligned_load_le_u64(payload + 64),
      };
      for (uint32_t i = 0; i < 3; ++i) {
        data_race->current_workgroup_id[i] =
            iree_unaligned_load_le_u32(payload + 72 + i * 4);
        data_race->current_workitem_id[i] =
            iree_unaligned_load_le_u32(payload + 84 + i * 4);
        data_race->prior_workgroup_id[i] =
            iree_unaligned_load_le_u32(payload + 96 + i * 4);
        data_race->prior_workitem_id[i] =
            iree_unaligned_load_le_u32(payload + 108 + i * 4);
      }
      site_id = data_race->current_site_id;
    } else if (tsan.check_kind ==
               IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY) {
      iree_hal_device_tsan_shadow_capacity_report_t* capacity =
          &tsan.detail.shadow_capacity;
      *capacity = (iree_hal_device_tsan_shadow_capacity_report_t){
          .shadow_size = iree_unaligned_load_le_u64(payload + 16),
          .required_shadow_end = iree_unaligned_load_le_u64(payload + 24),
          .workgroup_shadow_stride = iree_unaligned_load_le_u64(payload + 32),
          .workgroup_ordinal = iree_unaligned_load_le_u64(payload + 40),
          .workgroup_local_memory_size =
              iree_unaligned_load_le_u32(payload + 48),
          .shadow_cell_size = iree_unaligned_load_le_u32(payload + 52),
          .shadow_history_count = iree_unaligned_load_le_u32(payload + 56),
      };
      for (uint32_t i = 0; i < 3; ++i) {
        capacity->current_workgroup_id[i] =
            iree_unaligned_load_le_u32(payload + 64 + i * 4);
        capacity->current_workitem_id[i] =
            iree_unaligned_load_le_u32(payload + 76 + i * 4);
      }
    } else if (tsan.check_kind ==
               IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY) {
      iree_hal_device_tsan_synchronization_capacity_report_t* capacity =
          &tsan.detail.synchronization_capacity;
      *capacity = (iree_hal_device_tsan_synchronization_capacity_report_t){
          .current_site_id = iree_unaligned_load_le_u64(payload + 16),
          .subgroup_epoch = iree_unaligned_load_le_u32(payload + 24),
          .subgroup_epoch_capacity = iree_unaligned_load_le_u32(payload + 28),
          .wavefront_size = iree_unaligned_load_le_u32(payload + 32),
          .subgroup_id = iree_unaligned_load_le_u32(payload + 36),
          .current_workitem_linear_id =
              iree_unaligned_load_le_u32(payload + 52),
          .subgroup_clock_address = iree_unaligned_load_le_u64(payload + 56),
      };
      for (uint32_t i = 0; i < 3; ++i) {
        capacity->current_workgroup_id[i] =
            iree_unaligned_load_le_u32(payload + 40 + i * 4);
      }
      site_id = capacity->current_site_id;
    }
    report = iree_make_const_byte_span(&tsan, sizeof(tsan));
  } else {
    const uint32_t check_kind = iree_unaligned_load_le_u32(payload + 8);
    ubsan = (iree_hal_device_ubsan_report_t){
        .record_length = sizeof(ubsan),
        .abi_version = IREE_HAL_DEVICE_UBSAN_REPORT_ABI_VERSION_0,
        .check_kind = check_kind <= IREE_HAL_DEVICE_UBSAN_CHECK_KIND_ASSERTION
                          ? check_kind
                          : IREE_HAL_DEVICE_UBSAN_CHECK_KIND_UNKNOWN,
        .flags = iree_unaligned_load_le_u32(payload + 12),
        .site_id = iree_unaligned_load_le_u64(payload + 16),
        .operand0 = iree_unaligned_load_le_u64(payload + 24),
        .operand1 = iree_unaligned_load_le_u64(payload + 32),
        .workgroup_id = {packet->source_workgroup_id_x},
        .workitem_id = {packet->source_workitem_id_x},
        .source_dispatch_ptr = packet->source_dispatch_ptr,
    };
    site_id = ubsan.site_id;
    report = iree_make_const_byte_span(&ubsan, sizeof(ubsan));
  }
  iree_hal_device_event_t event = iree_hal_device_event_default();
  event.type = packet->kind == 1   ? IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT
               : packet->kind == 4 ? IREE_HAL_DEVICE_EVENT_TYPE_TSAN_REPORT
                                   : IREE_HAL_DEVICE_EVENT_TYPE_UBSAN_REPORT;
  event.severity = IREE_HAL_DEVICE_EVENT_SEVERITY_ERROR;
  event.sequence = packet->sequence;
  event.source.device = feedback->device;
  event.source.device_id = feedback->device_id;
  event.source.driver_id = IREE_SV("amd");
  event.source.executable_id =
      iree_hal_amd_gpu_source_context_executable_id(source);
  event.source.physical_device_ordinal = 0;
  iree_hal_device_event_site_t site;
  if (iree_hal_amd_gpu_source_context_resolve(source, site_id, &site)) {
    event.site = &site;
  }
  event.payload = report;
  event.implementation_payload =
      iree_make_const_byte_span(packet, packet->record_length);
  iree_hal_device_event_sink_publish(feedback->context->event_sink, &event);
  // Native failure already owns the queues. Preserve its cause and avoid a
  // second wake of the failed device even under a fail-device policy.
  if (mode == IREE_HAL_AMD_GPU_FEEDBACK_TERMINAL) {
    return iree_ok_status();
  }
  if ((packet->kind == 1 &&
       feedback->asan_report_policy ==
           IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE) ||
      (packet->kind == 4 &&
       feedback->tsan_report_policy ==
           IREE_HAL_AMD_GPU_SANITIZER_REPORT_POLICY_FAIL_DEVICE)) {
    const iree_status_code_t code =
        packet->kind != 4 ? IREE_STATUS_ABORTED
        : (tsan.check_kind == IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY ||
           tsan.check_kind ==
               IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY)
            ? IREE_STATUS_RESOURCE_EXHAUSTED
            : IREE_STATUS_DATA_LOSS;
    // Report the policy decision from the serialized drain before a failed
    // queue can wake a host waiter. Dependent captures propagate the failure
    // without issuing another event for each affected operation.
    if (!iree_atomic_load(&feedback->failure_code, iree_memory_order_acquire)) {
      iree_status_t status = iree_make_status(code, "GPU sanitizer failure");
      iree_hal_amd_gpu_context_report_status(feedback->context,
                                             feedback->device, status);
      iree_status_free(status);
      iree_hal_amd_gpu_feedback_fail(feedback, code);
    }
  }
  return iree_ok_status();
}

void iree_hal_amd_gpu_feedback_fail(void* user_data,
                                    iree_status_code_t status_code) {
  iree_hal_amd_gpu_feedback_t* feedback = user_data;
  int32_t expected = IREE_STATUS_OK;
  if (iree_atomic_compare_exchange_strong(
          &feedback->failure_code, &expected, status_code,
          iree_memory_order_acq_rel, iree_memory_order_acquire) &&
      feedback->failure_callback) {
    feedback->failure_callback(feedback->failure_user_data);
  }
}

static bool iree_hal_amd_gpu_feedback_drain_packets(
    iree_hal_amd_gpu_feedback_t* feedback,
    iree_hal_amd_gpu_feedback_drain_mode_t mode,
    iree_hal_amd_gpu_completion_scope_t* scope) {
  if (iree_atomic_load(&feedback->channel_failure, iree_memory_order_relaxed)) {
    return false;
  }
  iree_hal_amd_gpu_feedback_control_t* control = feedback->control;
  uint64_t position = iree_hal_amd_gpu_feedback_load(&control->read_tail);
  const uint64_t reserved =
      iree_hal_amd_gpu_feedback_load(&control->reservation_head);
  const uint64_t dropped =
      iree_hal_amd_gpu_feedback_load(&control->dropped_packet_count);
  const uint64_t reported = (uint64_t)iree_atomic_load(
      &feedback->reported_drops, iree_memory_order_relaxed);
  if (position == reserved && dropped == reported) {
    return false;
  }
  // This source retains exclusive ownership of the ring while the sink
  // borrows a packet. Other sources remain available for retirement.
  if (scope) {
    iree_hal_amd_gpu_completion_scope_unlock(scope);
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  const uint32_t limit =
      mode == IREE_HAL_AMD_GPU_FEEDBACK_POLL ? 64 : UINT32_MAX;
  iree_status_t status = iree_ok_status();
  uint32_t count = 0;
  while (position != reserved && count < limit && iree_status_is_ok(status)) {
    const iree_hal_amd_gpu_feedback_packet_t* packet =
        (const void*)(feedback->ring +
                      (position & (control->ring_capacity - 1)));
    if (iree_atomic_load((const iree_atomic_int32_t*)&packet->state,
                         iree_memory_order_acquire) != 1 ||
        packet->sequence != position) {
      break;
    }
    const uint32_t length = packet->record_length;
    if (packet->header_length < sizeof(*packet) ||
        length < packet->header_length || length > control->ring_capacity ||
        length > reserved - position || (length & 63u)) {
      status = iree_make_status(
          IREE_STATUS_DATA_LOSS,
          "invalid GPU feedback packet at position %" PRIu64, position);
    } else {
      status = iree_hal_amd_gpu_feedback_publish(feedback, packet, mode);
      if (iree_status_is_ok(status)) {
        position += length;
        iree_atomic_store((iree_atomic_int64_t*)&control->read_tail,
                          (int64_t)position, iree_memory_order_release);
        ++count;
      }
    }
  }
  const iree_status_code_t code = iree_status_code(status);
  if (!iree_status_is_ok(status)) {
    iree_hal_amd_gpu_context_report_status(feedback->context, feedback->device,
                                           status);
    iree_status_free(status);
    if (mode != IREE_HAL_AMD_GPU_FEEDBACK_TERMINAL) {
      iree_hal_amd_gpu_feedback_fail(feedback, code);
    }
    iree_atomic_store(&feedback->channel_failure, code,
                      iree_memory_order_release);
  }
  if (dropped != reported) {
    iree_status_t dropped_status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "GPU feedback ring dropped %" PRIu64 " reports", dropped - reported);
    iree_hal_amd_gpu_context_report_status(feedback->context, feedback->device,
                                           dropped_status);
    iree_status_free(dropped_status);
    iree_atomic_store(&feedback->reported_drops, (int64_t)dropped,
                      iree_memory_order_release);
  }
  IREE_TRACE_ZONE_END(z0);
  // Revisit sources polled before this prefix advanced. An unpublished
  // reservation alone makes no progress and waits for its producer's wake.
  return count != 0 || dropped != reported || code != IREE_STATUS_OK;
}

bool iree_hal_amd_gpu_feedback_poll(
    void* user_data, amdf_status_t wait_status,
    iree_hal_amd_gpu_completion_scope_t* scope,
    iree_hal_amd_gpu_completion_wait_t* out_wait,
    iree_hal_amd_gpu_completion_copy_t* out_copy) {
  iree_hal_amd_gpu_feedback_t* feedback = user_data;
  if (!amdf_status_is_ok(wait_status)) {
    // The worker has stopped and joined all other consumers. The host
    // aliases of system memory and the source registry outlive this round.
    // READY still proves publication even if the native notification failed.
    iree_hal_amd_gpu_feedback_drain_packets(
        feedback, IREE_HAL_AMD_GPU_FEEDBACK_TERMINAL, scope);
    return false;
  }
  // Snapshot before draining so a report arriving during the drain cannot be
  // hidden by a newer notification value. Reports never keep an idle worker
  // polling; native notification wakes it when no GPU source is active.
  *out_wait = (iree_hal_amd_gpu_completion_wait_t){
      .address = feedback->notification_value,
      .value = iree_atomic_load(feedback->notification_value,
                                iree_memory_order_acquire),
      .is_64_bit = true};
  return iree_hal_amd_gpu_feedback_drain_packets(
      feedback, IREE_HAL_AMD_GPU_FEEDBACK_POLL, scope);
}

bool iree_hal_amd_gpu_feedback_retirement_ready(
    const iree_hal_amd_gpu_feedback_t* feedback,
    iree_hal_amd_gpu_feedback_checkpoint_t* checkpoint) {
  const iree_hal_amd_gpu_feedback_control_t* control = feedback->control;
  const uint64_t reserved =
      checkpoint->pending
          ? checkpoint->reservation_head
          : iree_hal_amd_gpu_feedback_load(&control->reservation_head);
  const uint64_t dropped =
      checkpoint->pending
          ? checkpoint->dropped_packet_count
          : iree_hal_amd_gpu_feedback_load(&control->dropped_packet_count);
  const uint64_t delivered =
      iree_hal_amd_gpu_feedback_load(&control->read_tail);
  const uint64_t reported = (uint64_t)iree_atomic_load(
      &feedback->reported_drops, iree_memory_order_acquire);
  // Compare modular distances so a counter wrapping through zero cannot
  // appear to be an already delivered prefix.
  if (((int64_t)(delivered - reserved) < 0 ||
       (int64_t)(reported - dropped) < 0) &&
      !iree_atomic_load(&feedback->channel_failure,
                        iree_memory_order_acquire)) {
    // Later reservations by other queues cannot extend this wait. Nothing
    // is written when delivery already covers the work or is still pending.
    if (!checkpoint->pending) {
      checkpoint->reservation_head = reserved;
      checkpoint->dropped_packet_count = dropped;
      checkpoint->pending = true;
    }
    return false;
  }
  if (checkpoint->pending) {
    checkpoint->pending = false;
  }
  return true;
}

void iree_hal_amd_gpu_feedback_drain(iree_hal_amd_gpu_feedback_t* feedback) {
  iree_hal_amd_gpu_feedback_drain_packets(
      feedback, IREE_HAL_AMD_GPU_FEEDBACK_JOINED, NULL);
}
