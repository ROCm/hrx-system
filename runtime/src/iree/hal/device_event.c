// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/device_event.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

static const char* iree_hal_device_event_type_string(
    iree_hal_device_event_type_t type) {
  switch (type) {
    case IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE:
      return "driver_failure";
    case IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT:
      return "asan_report";
    case IREE_HAL_DEVICE_EVENT_TYPE_UBSAN_REPORT:
      return "ubsan_report";
    case IREE_HAL_DEVICE_EVENT_TYPE_TSAN_REPORT:
      return "tsan_report";
    case IREE_HAL_DEVICE_EVENT_TYPE_PRINTF:
      return "printf";
    case IREE_HAL_DEVICE_EVENT_TYPE_HOST_CALL:
      return "host_call";
    case IREE_HAL_DEVICE_EVENT_TYPE_NONE:
      return "none";
    default:
      return "unknown";
  }
}

static const char* iree_hal_device_event_severity_string(
    iree_hal_device_event_severity_t severity) {
  switch (severity) {
    case IREE_HAL_DEVICE_EVENT_SEVERITY_TRACE:
      return "trace";
    case IREE_HAL_DEVICE_EVENT_SEVERITY_INFO:
      return "info";
    case IREE_HAL_DEVICE_EVENT_SEVERITY_WARNING:
      return "warning";
    case IREE_HAL_DEVICE_EVENT_SEVERITY_ERROR:
      return "error";
    case IREE_HAL_DEVICE_EVENT_SEVERITY_FATAL:
      return "fatal";
    default:
      return "unknown";
  }
}

static const char* iree_hal_device_asan_access_kind_string(
    iree_hal_device_asan_access_kind_t access_kind) {
  switch (access_kind) {
    case IREE_HAL_DEVICE_ASAN_ACCESS_KIND_READ:
      return "read";
    case IREE_HAL_DEVICE_ASAN_ACCESS_KIND_WRITE:
      return "write";
    case IREE_HAL_DEVICE_ASAN_ACCESS_KIND_ATOMIC:
      return "atomic";
    case IREE_HAL_DEVICE_ASAN_ACCESS_KIND_UNKNOWN:
    default:
      return "unknown";
  }
}

static const char* iree_hal_device_ubsan_check_kind_string(
    iree_hal_device_ubsan_check_kind_t check_kind) {
  switch (check_kind) {
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_INTEGER_OVERFLOW:
      return "integer_overflow";
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_DIVIDE_BY_ZERO:
      return "divide_by_zero";
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_ALIGNMENT:
      return "alignment";
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_FLOAT_NAN_CONTRACT:
      return "float_nan_contract";
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_UNREACHABLE:
      return "unreachable";
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_ASSERTION:
      return "assertion";
    case IREE_HAL_DEVICE_UBSAN_CHECK_KIND_UNKNOWN:
    default:
      return "unknown";
  }
}

static const char* iree_hal_device_tsan_check_kind_string(
    iree_hal_device_tsan_check_kind_t check_kind) {
  switch (check_kind) {
    case IREE_HAL_DEVICE_TSAN_CHECK_KIND_DATA_RACE:
      return "data_race";
    case IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY:
      return "shadow_capacity";
    case IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY:
      return "synchronization_capacity";
    case IREE_HAL_DEVICE_TSAN_CHECK_KIND_UNKNOWN:
    default:
      return "unknown";
  }
}

static const char* iree_hal_device_tsan_memory_space_string(
    iree_hal_device_tsan_memory_space_t memory_space) {
  switch (memory_space) {
    case IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_GLOBAL:
      return "global";
    case IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_WORKGROUP:
      return "workgroup";
    case IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_PRIVATE:
      return "private";
    case IREE_HAL_DEVICE_TSAN_MEMORY_SPACE_UNKNOWN:
    default:
      return "unknown";
  }
}

static const char* iree_hal_device_tsan_access_kind_string(
    iree_hal_device_tsan_access_kind_t access_kind) {
  switch (access_kind) {
    case IREE_HAL_DEVICE_TSAN_ACCESS_KIND_READ:
      return "read";
    case IREE_HAL_DEVICE_TSAN_ACCESS_KIND_WRITE:
      return "write";
    case IREE_HAL_DEVICE_TSAN_ACCESS_KIND_READ_WRITE:
      return "read_write";
    case IREE_HAL_DEVICE_TSAN_ACCESS_KIND_ATOMIC:
      return "atomic";
    case IREE_HAL_DEVICE_TSAN_ACCESS_KIND_UNKNOWN:
    default:
      return "unknown";
  }
}

// Batch the small formatted fields. Unbounded strings are emitted directly
// while their storage is still borrowed from the event.
typedef struct iree_hal_event_printer_t {
  // Destination shared with the status formatter.
  iree_status_output_fn_t output_fn;
  // Caller-owned destination state.
  void* user_data;
  // False once the destination refuses a chunk.
  bool accepting;
  // Number of formatted bytes awaiting output.
  iree_host_size_t length;
  // Temporary storage for literal text and numeric fields.
  char buffer[128];
} iree_hal_event_printer_t;

static void iree_hal_event_flush(iree_hal_event_printer_t* printer) {
  if (printer->length && printer->accepting) {
    printer->accepting = printer->output_fn(
        iree_make_string_view(printer->buffer, printer->length),
        printer->user_data);
    printer->length = 0;
  }
}

static void iree_hal_event_put(char c, void* user_data) {
  iree_hal_event_printer_t* printer = user_data;
  if (!printer->accepting) {
    return;
  }
  printer->buffer[printer->length++] = c;
  if (printer->length == sizeof(printer->buffer)) {
    iree_hal_event_flush(printer);
  }
}

IREE_PRINTF_ATTRIBUTE(2, 3)
static void iree_hal_event_print(iree_hal_event_printer_t* printer,
                                 const char* format, ...) {
  if (!printer->accepting) {
    return;
  }
  va_list args;
  va_start(args, format);
  if (iree_vfctprintf(iree_hal_event_put, printer, format, args) < 0) {
    printer->accepting = false;
  }
  va_end(args);
}

static void iree_hal_event_string_or_na(iree_hal_event_printer_t* printer,
                                        iree_string_view_t value) {
  if (!value.data || iree_string_view_is_empty(value)) {
    iree_hal_event_print(printer, "n/a");
    return;
  }
  iree_hal_event_flush(printer);
  if (printer->accepting) {
    printer->accepting = printer->output_fn(value, printer->user_data);
  }
}

static void iree_hal_event_ordinal_or_na(iree_hal_event_printer_t* printer,
                                         uint32_t value) {
  if (value == UINT32_MAX) {
    iree_hal_event_print(printer, "n/a");
    return;
  }
  iree_hal_event_print(printer, "%u", value);
}

static void iree_hal_event_source(
    iree_hal_event_printer_t* printer,
    const iree_hal_device_event_source_t* source) {
  iree_hal_event_print(printer, "  device: driver=");
  iree_hal_event_string_or_na(printer, source->driver_id);
  iree_hal_event_print(printer, " device=");
  iree_hal_event_string_or_na(printer, source->device_id);
  iree_hal_event_print(printer, " physical_device=");
  iree_hal_event_ordinal_or_na(printer, source->physical_device_ordinal);
  iree_hal_event_print(printer, " queue=");
  iree_hal_event_ordinal_or_na(printer, source->queue_ordinal);
  iree_hal_event_print(
      printer, " executable=0x%016" PRIx64 " export=", source->executable_id);
  iree_hal_event_ordinal_or_na(printer, source->export_ordinal);
  iree_hal_event_print(printer, "\n");
}

static void iree_hal_event_site(iree_hal_event_printer_t* printer,
                                const iree_hal_device_event_site_t* site) {
  if (!site) {
    return;
  }
  if (!iree_string_view_is_empty(site->source_file)) {
    iree_hal_event_print(printer, "  source: ");
    iree_hal_event_string_or_na(printer, site->source_file);
    iree_hal_event_print(printer, ":%u:%u-%u:%u\n", site->start_line,
                         site->start_column, site->end_line, site->end_column);
  }
  iree_hal_event_print(printer, "  site: id=0x%016" PRIx64, site->site_id);
  if (!iree_string_view_is_empty(site->function_name)) {
    iree_hal_event_print(printer, " function=");
    iree_hal_event_string_or_na(printer, site->function_name);
  }
  if (!iree_string_view_is_empty(site->operation_name)) {
    iree_hal_event_print(printer, " operation=");
    iree_hal_event_string_or_na(printer, site->operation_name);
  }
  if (!iree_const_byte_span_is_empty(site->producer_payload)) {
    iree_hal_event_print(printer, " payload_bytes=%" PRIhsz,
                         site->producer_payload.data_length);
  }
  iree_hal_event_print(printer, "\n");
}

static void iree_hal_event_asan(iree_hal_event_printer_t* printer,
                                const iree_hal_device_asan_report_t* report,
                                const iree_hal_device_event_site_t* site) {
  if (!site) {
    iree_hal_event_print(printer, "  site: id=0x%016" PRIx64 " unresolved\n",
                         report->site_id);
  }
  iree_hal_event_print(
      printer,
      "  asan: %s access of %" PRIu64 " %s at 0x%016" PRIx64
      "\n"
      "  shadow: address=0x%016" PRIx64 " value=0x%016" PRIx64
      "\n"
      "  work: workgroup=(%u,%u,%u) workitem=(%u,%u,%u) "
      "dispatch=0x%016" PRIx64 "\n",
      iree_hal_device_asan_access_kind_string(report->access_kind),
      report->access_length, report->access_length == 1 ? "byte" : "bytes",
      report->fault_address, report->shadow_address, report->shadow_value,
      report->workgroup_id[0], report->workgroup_id[1], report->workgroup_id[2],
      report->workitem_id[0], report->workitem_id[1], report->workitem_id[2],
      report->source_dispatch_ptr);
}

static void iree_hal_event_ubsan(iree_hal_event_printer_t* printer,
                                 const iree_hal_device_ubsan_report_t* report,
                                 const iree_hal_device_event_site_t* site) {
  if (!site) {
    iree_hal_event_print(printer, "  site: id=0x%016" PRIx64 " unresolved\n",
                         report->site_id);
  }
  iree_hal_event_print(
      printer,
      "  ubsan: check=%s operand0=0x%016" PRIx64 " operand1=0x%016" PRIx64
      "\n"
      "  work: workgroup=(%u,%u,%u) workitem=(%u,%u,%u) "
      "dispatch=0x%016" PRIx64 "\n",
      iree_hal_device_ubsan_check_kind_string(report->check_kind),
      report->operand0, report->operand1, report->workgroup_id[0],
      report->workgroup_id[1], report->workgroup_id[2], report->workitem_id[0],
      report->workitem_id[1], report->workitem_id[2],
      report->source_dispatch_ptr);
}

static void iree_hal_event_tsan(iree_hal_event_printer_t* printer,
                                const iree_hal_device_tsan_report_t* report,
                                const iree_hal_device_event_site_t* site) {
  if (report->check_kind == IREE_HAL_DEVICE_TSAN_CHECK_KIND_SHADOW_CAPACITY) {
    const iree_hal_device_tsan_shadow_capacity_report_t* capacity =
        &report->detail.shadow_capacity;
    iree_hal_event_print(
        printer,
        "  tsan: check=shadow_capacity shadow_size=%" PRIu64
        " required_end=%" PRIu64 " workgroup_stride=%" PRIu64
        "\n"
        "  launch: workgroup_ordinal=%" PRIu64
        " local_memory=%u shadow_cell_size=%u shadow_history_count=%u\n"
        "  work: workgroup=(%u,%u,%u) workitem=(%u,%u,%u) "
        "dispatch=0x%016" PRIx64 "\n",
        capacity->shadow_size, capacity->required_shadow_end,
        capacity->workgroup_shadow_stride, capacity->workgroup_ordinal,
        capacity->workgroup_local_memory_size, capacity->shadow_cell_size,
        capacity->shadow_history_count, capacity->current_workgroup_id[0],
        capacity->current_workgroup_id[1], capacity->current_workgroup_id[2],
        capacity->current_workitem_id[0], capacity->current_workitem_id[1],
        capacity->current_workitem_id[2], report->source_dispatch_ptr);
    return;
  }

  if (report->check_kind ==
      IREE_HAL_DEVICE_TSAN_CHECK_KIND_SYNCHRONIZATION_CAPACITY) {
    const iree_hal_device_tsan_synchronization_capacity_report_t* capacity =
        &report->detail.synchronization_capacity;
    if (!site) {
      iree_hal_event_print(printer, "  site: id=0x%016" PRIx64 " unresolved\n",
                           capacity->current_site_id);
    }
    iree_hal_event_print(
        printer,
        "  tsan: check=synchronization_capacity subgroup_epoch=%u "
        "subgroup_epoch_capacity=%u\n"
        "  shadow: subgroup_clock_address=0x%016" PRIx64
        "\n"
        "  work: workgroup=(%u,%u,%u) subgroup=%u wavefront=%u "
        "workitem_linear=%u dispatch=0x%016" PRIx64 "\n",
        capacity->subgroup_epoch, capacity->subgroup_epoch_capacity,
        capacity->subgroup_clock_address, capacity->current_workgroup_id[0],
        capacity->current_workgroup_id[1], capacity->current_workgroup_id[2],
        capacity->subgroup_id, capacity->wavefront_size,
        capacity->current_workitem_linear_id, report->source_dispatch_ptr);
    return;
  }

  const iree_hal_device_tsan_data_race_report_t* data_race =
      &report->detail.data_race;
  if (!site) {
    iree_hal_event_print(printer, "  site: id=0x%016" PRIx64 " unresolved\n",
                         data_race->current_site_id);
  }
  const bool prior_workitem_linear = iree_all_bits_set(
      report->flags, IREE_HAL_DEVICE_TSAN_REPORT_FLAG_PRIOR_WORKITEM_LINEAR);
  const bool current_workitem_linear = iree_all_bits_set(
      report->flags, IREE_HAL_DEVICE_TSAN_REPORT_FLAG_CURRENT_WORKITEM_LINEAR);
  iree_hal_event_print(
      printer,
      "  tsan: check=%s memory=%s address=0x%016" PRIx64
      " access_length=%u\n"
      "  access: current=%s prior=%s prior_site=0x%016" PRIx64
      "\n"
      "  shadow: address=0x%016" PRIx64 " value=0x%016" PRIx64 "\n",
      iree_hal_device_tsan_check_kind_string(report->check_kind),
      iree_hal_device_tsan_memory_space_string(data_race->memory_space),
      data_race->memory_address, data_race->access_length,
      iree_hal_device_tsan_access_kind_string(data_race->current_access_kind),
      iree_hal_device_tsan_access_kind_string(data_race->prior_access_kind),
      data_race->prior_site_id, data_race->shadow_address,
      data_race->shadow_value);
  if (current_workitem_linear) {
    iree_hal_event_print(
        printer, "  current: workgroup=(%u,%u,%u) workitem_linear=%u\n",
        data_race->current_workgroup_id[0], data_race->current_workgroup_id[1],
        data_race->current_workgroup_id[2], data_race->current_workitem_id[0]);
  } else {
    iree_hal_event_print(
        printer, "  current: workgroup=(%u,%u,%u) workitem=(%u,%u,%u)\n",
        data_race->current_workgroup_id[0], data_race->current_workgroup_id[1],
        data_race->current_workgroup_id[2], data_race->current_workitem_id[0],
        data_race->current_workitem_id[1], data_race->current_workitem_id[2]);
  }
  if (prior_workitem_linear) {
    iree_hal_event_print(
        printer,
        "  prior: workgroup=(%u,%u,%u) workitem_linear=%u "
        "dispatch=0x%016" PRIx64 "\n",
        data_race->prior_workgroup_id[0], data_race->prior_workgroup_id[1],
        data_race->prior_workgroup_id[2], data_race->prior_workitem_id[0],
        report->source_dispatch_ptr);
  } else {
    iree_hal_event_print(
        printer,
        "  prior: workgroup=(%u,%u,%u) workitem=(%u,%u,%u) "
        "dispatch=0x%016" PRIx64 "\n",
        data_race->prior_workgroup_id[0], data_race->prior_workgroup_id[1],
        data_race->prior_workgroup_id[2], data_race->prior_workitem_id[0],
        data_race->prior_workitem_id[1], data_race->prior_workitem_id[2],
        report->source_dispatch_ptr);
  }
}

static void iree_hal_event_printf(iree_hal_event_printer_t* printer,
                                  const iree_hal_device_printf_event_t* event) {
  if (!iree_string_view_is_empty(event->text)) {
    iree_hal_event_print(printer, "  printf: ");
    iree_hal_event_string_or_na(printer, event->text);
    iree_hal_event_print(printer, "\n");
  } else {
    iree_hal_event_print(printer,
                         "  printf: format_id=0x%016" PRIx64
                         " argument_bytes=%" PRIhsz "\n",
                         event->format_id, event->arguments.data_length);
  }
}

static void iree_hal_event_driver_failure(
    iree_hal_event_printer_t* printer,
    const iree_hal_device_driver_failure_event_t* event) {
  iree_hal_event_print(printer,
                       "  driver_failure: status=%s(%d)"
                       " backend_result=0x%016" PRIx64,
                       iree_status_code_string(event->status_code),
                       event->status_code, event->backend_result_code);
  if (!iree_string_view_is_empty(event->message)) {
    iree_hal_event_print(printer, " message=\"");
    iree_hal_event_string_or_na(printer, event->message);
    iree_hal_event_print(printer, "\"");
  }
  iree_hal_event_print(printer, "\n");
}

// Only interpret a versioned family prefix we recognize. The byte span may
// be unaligned, and opaque payloads may not contain valid host pointers.
static void iree_hal_event_payload(iree_hal_event_printer_t* printer,
                                   const iree_hal_device_event_t* event,
                                   const iree_hal_device_event_site_t* site) {
  switch (event->type) {
    case IREE_HAL_DEVICE_EVENT_TYPE_DRIVER_FAILURE: {
      iree_hal_device_driver_failure_event_t record;
      if (iree_hal_device_event_read_payload(
              event->payload,
              IREE_HAL_DEVICE_DRIVER_FAILURE_EVENT_ABI_VERSION_0,
              sizeof(record), &record)) {
        iree_hal_event_driver_failure(printer, &record);
        return;
      }
      break;
    }
    case IREE_HAL_DEVICE_EVENT_TYPE_PRINTF: {
      iree_hal_device_printf_event_t record;
      if (iree_hal_device_event_read_payload(
              event->payload, IREE_HAL_DEVICE_PRINTF_EVENT_ABI_VERSION_0,
              sizeof(record), &record)) {
        iree_hal_event_printf(printer, &record);
        return;
      }
      break;
    }
    case IREE_HAL_DEVICE_EVENT_TYPE_ASAN_REPORT: {
      iree_hal_device_asan_report_t record;
      if (iree_hal_device_event_read_payload(
              event->payload, IREE_HAL_DEVICE_ASAN_REPORT_ABI_VERSION_0,
              sizeof(record), &record)) {
        iree_hal_event_asan(printer, &record, site);
        return;
      }
      break;
    }
    case IREE_HAL_DEVICE_EVENT_TYPE_UBSAN_REPORT: {
      iree_hal_device_ubsan_report_t record;
      if (iree_hal_device_event_read_payload(
              event->payload, IREE_HAL_DEVICE_UBSAN_REPORT_ABI_VERSION_0,
              sizeof(record), &record)) {
        iree_hal_event_ubsan(printer, &record, site);
        return;
      }
      break;
    }
    case IREE_HAL_DEVICE_EVENT_TYPE_TSAN_REPORT: {
      iree_hal_device_tsan_report_t record;
      if (iree_hal_device_event_read_payload(
              event->payload, IREE_HAL_DEVICE_TSAN_REPORT_ABI_VERSION_0,
              sizeof(record), &record)) {
        iree_hal_event_tsan(printer, &record, site);
        return;
      }
      break;
    }
    default:
      break;
  }
  if (!iree_const_byte_span_is_empty(event->payload)) {
    iree_hal_event_print(printer, "  payload: bytes=%" PRIhsz "\n",
                         event->payload.data_length);
  }
}

IREE_API_EXPORT bool iree_hal_device_event_format_to(
    const iree_hal_device_event_t* event, iree_status_output_fn_t output_fn,
    void* user_data) {
  iree_hal_event_printer_t printer = {
      .output_fn = output_fn, .user_data = user_data, .accepting = true};
  if (event->abi_version != IREE_HAL_DEVICE_EVENT_ABI_VERSION_0 ||
      event->record_length < sizeof(*event)) {
    iree_hal_event_print(
        &printer, "IREE HAL device event: unsupported version=%u bytes=%u\n\n",
        event->abi_version, event->record_length);
    iree_hal_event_flush(&printer);
    return printer.accepting;
  }
  iree_hal_event_print(
      &printer,
      "IREE HAL device event: type=%s severity=%s sequence=%" PRIu64 "\n",
      iree_hal_device_event_type_string(event->type),
      iree_hal_device_event_severity_string(event->severity), event->sequence);
  const iree_hal_device_event_site_t* site = event->site;
  if (site && (site->abi_version != IREE_HAL_DEVICE_EVENT_SITE_ABI_VERSION_0 ||
               site->record_length < sizeof(*site))) {
    iree_hal_event_print(&printer, "  site: unsupported version=%u bytes=%u\n",
                         site->abi_version, site->record_length);
    site = NULL;
  }
  iree_hal_event_site(&printer, site);
  iree_hal_event_payload(&printer, event, site);
  iree_hal_event_source(&printer, &event->source);
  iree_hal_event_print(&printer, "\n");
  iree_hal_event_flush(&printer);
  return printer.accepting;
}

static bool iree_hal_event_write_file(iree_string_view_t text,
                                      void* user_data) {
  return fwrite(text.data, 1, text.size, (FILE*)user_data) == text.size;
}

static void IREE_API_PTR iree_hal_device_event_write(
    void* user_data, const iree_hal_device_event_t* event) {
  iree_hal_device_event_format_to(event, iree_hal_event_write_file, user_data);
}

IREE_API_EXPORT iree_hal_device_event_sink_t
iree_hal_device_event_sink_stderr(void) {
  return (iree_hal_device_event_sink_t){.fn = iree_hal_device_event_write,
                                        .user_data = stderr};
}
