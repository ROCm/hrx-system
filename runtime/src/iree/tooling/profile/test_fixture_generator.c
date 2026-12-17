// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <stdio.h>
#include <stdlib.h>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/api.h"
#include "iree/hal/utils/profile_file.h"
#include "iree/io/file_handle.h"

IREE_FLAG(string, output, "", "Output .ireeprof file path.");
IREE_FLAG(string, session_name, "cli-smoke", "Name of the first session.");
IREE_FLAG(bool, omit_dispatch_events, false,
          "Omits device dispatch events from the generated profile.");
IREE_FLAG(bool, unaligned_device_clock, false,
          "Marks device clock samples as unaligned with the host clock.");
IREE_FLAG(bool, duplicate_local_ids, false,
          "Emits a second session reusing every producer-local identifier.");

static const char kUsage[] =
    "Generates deterministic profile fixtures for iree-profile tests.\n"
    "\n"
    "$ test_fixture_generator --output=smoke.ireeprof [options]\n";

static const iree_hal_profile_session_id_t kSmokeSessionId = 1;
static const iree_hal_profile_session_id_t kSecondSmokeSessionId = 2;
static const uint32_t kSmokePhysicalDevice = 0;
static const uint32_t kSmokeQueueOrdinal = 0;
static const uint64_t kSmokeStreamId = 11;
static const uint64_t kSmokeCommandBufferId = 7;
static const uint32_t kSmokeCommandIndex = 2;
static const uint64_t kSmokeExecutableId = 13;
static const uint32_t kSmokeFunctionOrdinal = 1;
static const uint64_t kSmokeAllocationId = 31;
static const uint64_t kSmokeCounterSetId = 37;
static const uint64_t kSmokeMetricSourceId = 41;
static const uint64_t kSmokeSourceSpecificMetricId =
    IREE_HAL_PROFILE_METRIC_ID_PRODUCER_BASE + 1;
static const uint64_t kSmokeSubmissionId = 77;
static const uint64_t kSmokeTimestampFrequencyHz = 100000000;

typedef struct iree_profile_fixture_writer_t {
  // Borrowed file sink receiving all chunks in this session.
  iree_hal_profile_sink_t* sink;
  // Session owning the producer-local identifiers.
  iree_hal_profile_session_id_t session_id;
} iree_profile_fixture_writer_t;

static iree_status_t write_profile_chunk_iovecs(
    const iree_profile_fixture_writer_t* writer,
    iree_string_view_t content_type, iree_string_view_t name,
    iree_host_size_t iovec_count, const iree_const_byte_span_t* iovecs) {
  iree_hal_profile_chunk_metadata_t metadata =
      iree_hal_profile_chunk_metadata_default();
  metadata.content_type = content_type;
  metadata.name = name;
  metadata.session_id = writer->session_id;
  metadata.physical_device_ordinal = kSmokePhysicalDevice;
  metadata.queue_ordinal = kSmokeQueueOrdinal;
  metadata.stream_id = kSmokeStreamId;
  if (iovec_count == 0) {
    return iree_hal_profile_sink_write(writer->sink, &metadata, 0, NULL);
  }
  return iree_hal_profile_sink_write(writer->sink, &metadata, iovec_count,
                                     iovecs);
}

static iree_status_t write_profile_chunk(
    const iree_profile_fixture_writer_t* writer,
    iree_string_view_t content_type, iree_string_view_t name,
    iree_const_byte_span_t payload) {
  if (payload.data_length == 0) {
    return write_profile_chunk_iovecs(writer, content_type, name, 0, NULL);
  }
  return write_profile_chunk_iovecs(writer, content_type, name, 1, &payload);
}

static iree_status_t write_smoke_counters(
    const iree_profile_fixture_writer_t* writer) {
  const uint64_t values[] = {UINT64_C(0x102030405), 17};
  iree_hal_profile_counter_set_record_t set =
      iree_hal_profile_counter_set_record_default();
  set.counter_set_id = kSmokeCounterSetId;
  set.physical_device_ordinal = kSmokePhysicalDevice;
  set.counter_count = 1;
  set.sample_value_count = IREE_ARRAYSIZE(values);
  IREE_RETURN_IF_ERROR(write_profile_chunk(
      writer, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SETS,
      IREE_SV("counter-sets"), iree_make_const_byte_span(&set, sizeof(set))));

  const char name[] = "smoke.cycles";
  iree_hal_profile_counter_record_t counter =
      iree_hal_profile_counter_record_default();
  counter.flags = IREE_HAL_PROFILE_COUNTER_FLAG_RAW;
  counter.unit = IREE_HAL_PROFILE_COUNTER_UNIT_CYCLES;
  counter.physical_device_ordinal = kSmokePhysicalDevice;
  counter.counter_set_id = kSmokeCounterSetId;
  counter.sample_value_count = IREE_ARRAYSIZE(values);
  counter.name_length = sizeof(name) - 1;
  counter.record_length += counter.name_length;
  iree_const_byte_span_t counter_iovecs[] = {
      iree_make_const_byte_span(&counter, sizeof(counter)),
      iree_make_const_byte_span(name, counter.name_length),
  };
  IREE_RETURN_IF_ERROR(write_profile_chunk_iovecs(
      writer, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTERS, IREE_SV("counters"),
      IREE_ARRAYSIZE(counter_iovecs), counter_iovecs));

  iree_hal_profile_counter_sample_record_t sample =
      iree_hal_profile_counter_sample_record_default();
  sample.flags = IREE_HAL_PROFILE_COUNTER_SAMPLE_FLAG_DEVICE_TICK_RANGE;
  sample.scope = IREE_HAL_PROFILE_COUNTER_SAMPLE_SCOPE_DEVICE_TIME_RANGE;
  sample.sample_id = 1;
  sample.counter_set_id = kSmokeCounterSetId;
  sample.start_tick = 120;
  sample.end_tick = 160;
  sample.physical_device_ordinal = kSmokePhysicalDevice;
  sample.sample_value_count = IREE_ARRAYSIZE(values);
  sample.record_length += sizeof(values);
  iree_const_byte_span_t sample_iovecs[] = {
      iree_make_const_byte_span(&sample, sizeof(sample)),
      iree_make_const_byte_span(values, sizeof(values)),
  };
  return write_profile_chunk_iovecs(
      writer, IREE_HAL_PROFILE_CONTENT_TYPE_COUNTER_SAMPLES,
      IREE_SV("counter-samples"), IREE_ARRAYSIZE(sample_iovecs), sample_iovecs);
}

static iree_status_t write_smoke_session(
    iree_hal_profile_sink_t* sink, iree_hal_profile_session_id_t session_id,
    iree_string_view_t session_name, bool include_dispatch_events,
    bool unaligned_device_clock) {
  const bool is_second_session = session_id == kSecondSmokeSessionId;
  const iree_profile_fixture_writer_t writer = {
      .sink = sink,
      .session_id = session_id,
  };
  iree_hal_profile_chunk_metadata_t session_metadata =
      iree_hal_profile_chunk_metadata_default();
  session_metadata.content_type = IREE_HAL_PROFILE_CONTENT_TYPE_SESSION;
  session_metadata.name = session_name;
  session_metadata.session_id = session_id;
  iree_status_t status =
      iree_hal_profile_sink_begin_session(sink, &session_metadata);

  if (iree_status_is_ok(status)) {
    iree_hal_profile_device_record_t device =
        iree_hal_profile_device_record_default();
    device.physical_device_ordinal = kSmokePhysicalDevice;
    device.queue_count = 1;
    device.flags |= IREE_HAL_PROFILE_DEVICE_FLAG_TIMESTAMP_FREQUENCY;
    device.timestamp_frequency_hz = is_second_session
                                        ? kSmokeTimestampFrequencyHz / 2
                                        : kSmokeTimestampFrequencyHz;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICES, IREE_SV("devices"),
        iree_make_const_byte_span(&device, sizeof(device)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_queue_record_t queue =
        iree_hal_profile_queue_record_default();
    queue.physical_device_ordinal = kSmokePhysicalDevice;
    queue.queue_ordinal = kSmokeQueueOrdinal;
    queue.stream_id = kSmokeStreamId;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUES, IREE_SV("queues"),
        iree_make_const_byte_span(&queue, sizeof(queue)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_executable_record_t executable =
        iree_hal_profile_executable_record_default();
    executable.executable_id = kSmokeExecutableId;
    executable.function_count = 1;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLES,
        IREE_SV("executables"),
        iree_make_const_byte_span(&executable, sizeof(executable)));
  }

  if (iree_status_is_ok(status)) {
    const iree_string_view_t function_name =
        is_second_session ? IREE_SV("smoke_function_second")
                          : IREE_SV("smoke_function");
    iree_hal_profile_executable_function_record_t function_record =
        iree_hal_profile_executable_function_record_default();
    function_record.executable_id = kSmokeExecutableId;
    function_record.function_ordinal = kSmokeFunctionOrdinal;
    function_record.binding_count = 3;
    function_record.workgroup_size[0] = 7;
    function_record.workgroup_size[1] = 8;
    function_record.workgroup_size[2] = 9;
    function_record.name_length = function_name.size;
    function_record.record_length =
        sizeof(function_record) + function_record.name_length;
    iree_const_byte_span_t iovecs[2] = {
        iree_make_const_byte_span(&function_record, sizeof(function_record)),
        iree_make_const_byte_span(function_name.data,
                                  function_record.name_length),
    };
    status = write_profile_chunk_iovecs(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_EXECUTABLE_FUNCTIONS,
        IREE_SV("executable-functions"), IREE_ARRAYSIZE(iovecs), iovecs);
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_command_buffer_record_t command_buffer =
        iree_hal_profile_command_buffer_record_default();
    command_buffer.command_buffer_id = kSmokeCommandBufferId;
    command_buffer.queue_family_ordinal = 0;
    command_buffer.physical_device_ordinal = kSmokePhysicalDevice;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_BUFFERS,
        IREE_SV("command-buffers"),
        iree_make_const_byte_span(&command_buffer, sizeof(command_buffer)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_command_operation_record_t command_operation =
        iree_hal_profile_command_operation_record_default();
    command_operation.type = IREE_HAL_PROFILE_COMMAND_OPERATION_TYPE_DISPATCH;
    command_operation.command_index = kSmokeCommandIndex;
    command_operation.command_buffer_id = kSmokeCommandBufferId;
    command_operation.executable_id = kSmokeExecutableId;
    command_operation.function_ordinal = kSmokeFunctionOrdinal;
    command_operation.binding_count = 3;
    command_operation.workgroup_count[0] = 4;
    command_operation.workgroup_count[1] = 5;
    command_operation.workgroup_count[2] = 6;
    command_operation.workgroup_size[0] = 7;
    command_operation.workgroup_size[1] = 8;
    command_operation.workgroup_size[2] = 9;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_COMMAND_OPERATIONS,
        IREE_SV("command-operations"),
        iree_make_const_byte_span(&command_operation,
                                  sizeof(command_operation)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_clock_correlation_record_t clock_samples[2];
    clock_samples[0] = iree_hal_profile_clock_correlation_record_default();
    clock_samples[0].flags =
        IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_DEVICE_TICK |
        IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_CPU_TIMESTAMP |
        IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_HOST_TIME_BRACKET;
    if (unaligned_device_clock) {
      clock_samples[0].flags |=
          IREE_HAL_PROFILE_CLOCK_CORRELATION_FLAG_DEVICE_TICK_UNALIGNED;
    }
    clock_samples[0].physical_device_ordinal = kSmokePhysicalDevice;
    clock_samples[0].sample_id = 1;
    clock_samples[0].device_tick = 100;
    clock_samples[0].host_cpu_timestamp_ns = is_second_session ? 4000 : 1000;
    clock_samples[0].host_time_begin_ns = is_second_session ? 3900 : 900;
    clock_samples[0].host_time_end_ns = is_second_session ? 3910 : 910;
    clock_samples[1] = clock_samples[0];
    clock_samples[1].sample_id = 2;
    clock_samples[1].device_tick = 200;
    clock_samples[1].host_cpu_timestamp_ns = is_second_session ? 6000 : 2000;
    clock_samples[1].host_time_begin_ns = is_second_session ? 5900 : 1900;
    clock_samples[1].host_time_end_ns = is_second_session ? 5910 : 1910;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_CLOCK_CORRELATIONS,
        IREE_SV("clock-correlations"),
        iree_make_const_byte_span(clock_samples, sizeof(clock_samples)));
  }

  if (iree_status_is_ok(status) && include_dispatch_events) {
    iree_hal_profile_dispatch_event_t dispatch =
        iree_hal_profile_dispatch_event_default();
    dispatch.flags = IREE_HAL_PROFILE_DISPATCH_EVENT_FLAG_COMMAND_BUFFER;
    dispatch.event_id = 200;
    dispatch.submission_id = kSmokeSubmissionId;
    dispatch.command_buffer_id = kSmokeCommandBufferId;
    dispatch.executable_id = kSmokeExecutableId;
    dispatch.command_index = kSmokeCommandIndex;
    dispatch.function_ordinal = kSmokeFunctionOrdinal;
    dispatch.workgroup_count[0] = 4;
    dispatch.workgroup_count[1] = 5;
    dispatch.workgroup_count[2] = 6;
    dispatch.workgroup_size[0] = 7;
    dispatch.workgroup_size[1] = 8;
    dispatch.workgroup_size[2] = 9;
    dispatch.start_tick = 120;
    dispatch.end_tick = 160;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_DISPATCH_EVENTS,
        IREE_SV("dispatch-events"),
        iree_make_const_byte_span(&dispatch, sizeof(dispatch)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_queue_event_t queue_event =
        iree_hal_profile_queue_event_default();
    queue_event.type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE;
    queue_event.dependency_strategy =
        IREE_HAL_PROFILE_QUEUE_DEPENDENCY_STRATEGY_DEVICE_BARRIER;
    queue_event.event_id = 100;
    queue_event.host_time_ns = 3000;
    queue_event.ready_host_time_ns = 3050;
    queue_event.submission_id = kSmokeSubmissionId;
    queue_event.command_buffer_id = kSmokeCommandBufferId;
    queue_event.stream_id = kSmokeStreamId;
    queue_event.physical_device_ordinal = kSmokePhysicalDevice;
    queue_event.queue_ordinal = kSmokeQueueOrdinal;
    queue_event.wait_count = 1;
    queue_event.signal_count = 1;
    queue_event.barrier_count = 2;
    queue_event.operation_count = 1;
    queue_event.payload_length = 4096;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_EVENTS,
        IREE_SV("queue-events"),
        iree_make_const_byte_span(&queue_event, sizeof(queue_event)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_queue_device_event_t device_events[3];
    device_events[0] = iree_hal_profile_queue_device_event_default();
    device_events[0].type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE;
    device_events[0].event_id = 101;
    device_events[0].submission_id = kSmokeSubmissionId;
    device_events[0].command_buffer_id = kSmokeCommandBufferId;
    device_events[0].stream_id = kSmokeStreamId;
    device_events[0].payload_length = 4096;
    device_events[0].physical_device_ordinal = kSmokePhysicalDevice;
    device_events[0].queue_ordinal = kSmokeQueueOrdinal;
    device_events[0].operation_count = 1;
    device_events[0].start_tick = 120;
    device_events[0].end_tick = 160;
    device_events[1] = iree_hal_profile_queue_device_event_default();
    device_events[1].type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_ALLOCA;
    device_events[1].event_id = 104;
    device_events[1].submission_id = kSmokeSubmissionId;
    device_events[1].allocation_id = kSmokeAllocationId + 1;
    device_events[1].stream_id = kSmokeStreamId;
    device_events[1].payload_length = 1024;
    device_events[1].physical_device_ordinal = kSmokePhysicalDevice;
    device_events[1].queue_ordinal = kSmokeQueueOrdinal;
    device_events[1].operation_count = 1;
    device_events[1].start_tick = 110;
    device_events[1].end_tick = 115;
    device_events[2] = device_events[1];
    device_events[2].type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DEALLOCA;
    device_events[2].event_id = 105;
    device_events[2].start_tick = 165;
    device_events[2].end_tick = 170;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_QUEUE_DEVICE_EVENTS,
        IREE_SV("queue-device-events"),
        iree_make_const_byte_span(device_events, sizeof(device_events)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_host_execution_event_t host_events[2];
    host_events[0] = iree_hal_profile_host_execution_event_default();
    host_events[0].type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_EXECUTE;
    host_events[0].status_code = IREE_STATUS_OK;
    host_events[0].event_id = 102;
    host_events[0].submission_id = kSmokeSubmissionId;
    host_events[0].command_buffer_id = kSmokeCommandBufferId;
    host_events[0].executable_id = kSmokeExecutableId;
    host_events[0].stream_id = kSmokeStreamId;
    host_events[0].physical_device_ordinal = kSmokePhysicalDevice;
    host_events[0].queue_ordinal = kSmokeQueueOrdinal;
    host_events[0].command_index = kSmokeCommandIndex;
    host_events[0].function_ordinal = kSmokeFunctionOrdinal;
    host_events[0].start_host_time_ns = 3100;
    host_events[0].end_host_time_ns = 3150;
    host_events[0].payload_length = 4096;
    host_events[0].operation_count = 1;
    host_events[1] = host_events[0];
    host_events[1].type = IREE_HAL_PROFILE_QUEUE_EVENT_TYPE_DISPATCH;
    host_events[1].flags =
        IREE_HAL_PROFILE_HOST_EXECUTION_EVENT_FLAG_COMMAND_BUFFER;
    host_events[1].event_id = 103;
    host_events[1].start_host_time_ns = 3110;
    host_events[1].end_host_time_ns = 3140;
    host_events[1].workgroup_count[0] = 4;
    host_events[1].workgroup_count[1] = 5;
    host_events[1].workgroup_count[2] = 6;
    host_events[1].workgroup_size[0] = 7;
    host_events[1].workgroup_size[1] = 8;
    host_events[1].workgroup_size[2] = 9;
    host_events[1].tile_count = 4;
    host_events[1].tile_duration_sum_ns = 30;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_HOST_EXECUTION_EVENTS,
        IREE_SV("host-execution-events"),
        iree_make_const_byte_span(host_events, sizeof(host_events)));
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_memory_event_t memory_events[4];
    memory_events[0] = iree_hal_profile_memory_event_default();
    memory_events[0].type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_ALLOCATE;
    memory_events[0].result = IREE_STATUS_OK;
    memory_events[0].event_id = 300;
    memory_events[0].host_time_ns = 3200;
    memory_events[0].allocation_id = kSmokeAllocationId;
    memory_events[0].pool_id = 23;
    memory_events[0].backing_id = 29;
    memory_events[0].physical_device_ordinal = kSmokePhysicalDevice;
    memory_events[0].length = 2048;
    memory_events[0].alignment = 64;
    memory_events[1] = memory_events[0];
    memory_events[1].type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_BUFFER_FREE;
    memory_events[1].event_id = 301;
    memory_events[1].host_time_ns = 3300;
    memory_events[2] = iree_hal_profile_memory_event_default();
    memory_events[2].type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_QUEUE_ALLOCA;
    memory_events[2].flags = IREE_HAL_PROFILE_MEMORY_EVENT_FLAG_QUEUE_OPERATION;
    memory_events[2].result = IREE_STATUS_OK;
    memory_events[2].event_id = 302;
    memory_events[2].host_time_ns = 3210;
    memory_events[2].allocation_id = kSmokeAllocationId + 1;
    memory_events[2].submission_id = kSmokeSubmissionId;
    memory_events[2].physical_device_ordinal = kSmokePhysicalDevice;
    memory_events[2].queue_ordinal = kSmokeQueueOrdinal;
    memory_events[2].length = 1024;
    memory_events[2].alignment = 64;
    memory_events[3] = memory_events[2];
    memory_events[3].type = IREE_HAL_PROFILE_MEMORY_EVENT_TYPE_QUEUE_DEALLOCA;
    memory_events[3].event_id = 303;
    memory_events[3].host_time_ns = 3290;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_MEMORY_EVENTS,
        IREE_SV("memory-events"),
        iree_make_const_byte_span(memory_events, sizeof(memory_events)));
  }

  if (iree_status_is_ok(status)) {
    const char source_name[] = "smoke.metrics";
    iree_hal_profile_device_metric_source_record_t source_record =
        iree_hal_profile_device_metric_source_record_default();
    source_record.source_id = kSmokeMetricSourceId;
    source_record.physical_device_ordinal = kSmokePhysicalDevice;
    source_record.device_class = IREE_HAL_PROFILE_DEVICE_CLASS_GPU;
    source_record.source_kind = 1;
    source_record.source_revision = 1;
    source_record.metric_count = 2;
    source_record.name_length = sizeof(source_name) - 1;
    source_record.record_length =
        sizeof(source_record) + source_record.name_length;
    iree_const_byte_span_t iovecs[2] = {
        iree_make_const_byte_span(&source_record, sizeof(source_record)),
        iree_make_const_byte_span(source_name, source_record.name_length),
    };
    status = write_profile_chunk_iovecs(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICE_METRIC_SOURCES,
        IREE_SV("device-metric-sources"), IREE_ARRAYSIZE(iovecs), iovecs);
  }

  if (iree_status_is_ok(status)) {
    const iree_hal_profile_metric_descriptor_t* builtin_metric =
        iree_hal_profile_builtin_metric_descriptor_lookup(
            IREE_HAL_PROFILE_BUILTIN_METRIC_ID_ACTIVITY_COMPUTE);
    if (!builtin_metric) {
      status = iree_make_status(IREE_STATUS_INTERNAL,
                                "missing built-in metric descriptor");
    } else {
      const char source_specific_name[] = "smoke.source_specific";
      const char source_specific_description[] =
          "Smoke fixture source-specific metric.";
      iree_hal_profile_device_metric_descriptor_record_t builtin_record =
          iree_hal_profile_device_metric_descriptor_record_default();
      builtin_record.source_id = kSmokeMetricSourceId;
      builtin_record.metric_id = builtin_metric->metric_id;
      builtin_record.unit = builtin_metric->unit;
      builtin_record.value_kind = builtin_metric->value_kind;
      builtin_record.semantic = builtin_metric->semantic;
      builtin_record.plot_hint = builtin_metric->plot_hint;
      builtin_record.name_length = builtin_metric->name.size;
      builtin_record.description_length = builtin_metric->description.size;
      builtin_record.record_length = sizeof(builtin_record) +
                                     builtin_record.name_length +
                                     builtin_record.description_length;

      iree_hal_profile_device_metric_descriptor_record_t
          source_specific_record =
              iree_hal_profile_device_metric_descriptor_record_default();
      source_specific_record.source_id = kSmokeMetricSourceId;
      source_specific_record.metric_id = kSmokeSourceSpecificMetricId;
      source_specific_record.unit = IREE_HAL_PROFILE_METRIC_UNIT_COUNT;
      source_specific_record.value_kind =
          IREE_HAL_PROFILE_METRIC_VALUE_KIND_F64;
      source_specific_record.semantic =
          IREE_HAL_PROFILE_METRIC_SEMANTIC_INSTANT;
      source_specific_record.plot_hint =
          IREE_HAL_PROFILE_METRIC_PLOT_HINT_NUMBER;
      source_specific_record.name_length = sizeof(source_specific_name) - 1;
      source_specific_record.description_length =
          sizeof(source_specific_description) - 1;
      source_specific_record.record_length =
          sizeof(source_specific_record) + source_specific_record.name_length +
          source_specific_record.description_length;

      iree_const_byte_span_t iovecs[6] = {
          iree_make_const_byte_span(&builtin_record, sizeof(builtin_record)),
          iree_make_const_byte_span(builtin_metric->name.data,
                                    builtin_metric->name.size),
          iree_make_const_byte_span(builtin_metric->description.data,
                                    builtin_metric->description.size),
          iree_make_const_byte_span(&source_specific_record,
                                    sizeof(source_specific_record)),
          iree_make_const_byte_span(source_specific_name,
                                    source_specific_record.name_length),
          iree_make_const_byte_span(source_specific_description,
                                    source_specific_record.description_length),
      };
      status = write_profile_chunk_iovecs(
          &writer, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICE_METRIC_DESCRIPTORS,
          IREE_SV("device-metric-descriptors"), IREE_ARRAYSIZE(iovecs), iovecs);
    }
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_device_metric_sample_record_t sample_record =
        iree_hal_profile_device_metric_sample_record_default();
    sample_record.flags =
        IREE_HAL_PROFILE_DEVICE_METRIC_SAMPLE_FLAG_SOURCE_TIMESTAMP;
    sample_record.source_id = kSmokeMetricSourceId;
    sample_record.host_time_begin_ns = 3400;
    sample_record.host_time_end_ns = 3410;
    sample_record.source_timestamp = 500;
    sample_record.source_timestamp_frequency_hz = 1000000;
    sample_record.physical_device_ordinal = kSmokePhysicalDevice;
    sample_record.value_count = 2;
    sample_record.record_length =
        sizeof(sample_record) +
        sample_record.value_count *
            sizeof(iree_hal_profile_device_metric_value_t);
    iree_hal_profile_device_metric_value_t values[2] = {
        {
            .metric_id = IREE_HAL_PROFILE_BUILTIN_METRIC_ID_ACTIVITY_COMPUTE,
            .value_bits = 87500,
            .flags = IREE_HAL_PROFILE_DEVICE_METRIC_VALUE_FLAG_NONE,
        },
        {
            .metric_id = kSmokeSourceSpecificMetricId,
            .flags = IREE_HAL_PROFILE_DEVICE_METRIC_VALUE_FLAG_NONE,
        },
    };
    iree_const_byte_span_t iovecs[2] = {
        iree_make_const_byte_span(&sample_record, sizeof(sample_record)),
        iree_make_const_byte_span(values, sizeof(values)),
    };
    // Write the bits directly so even signaling NaNs reach the file intact.
    static const uint64_t kMetricBits[] = {
        UINT64_C(0x3FF0000000000001),  // Next value above one.
        UINT64_C(0x8000000000000000),  // Negative zero.
        UINT64_C(0x0000000000000001),  // Smallest positive subnormal.
        UINT64_C(0x7FEFFFFFFFFFFFFF),  // Largest finite value.
        UINT64_C(0x7FF0000000000000),  // Positive infinity.
        UINT64_C(0xFFF0000000000000),  // Negative infinity.
        UINT64_C(0x7FF0000000000042),  // Signaling NaN.
        UINT64_C(0xFFF8000000000017),  // Negative quiet NaN.
    };
    for (iree_host_size_t i = 0;
         iree_status_is_ok(status) && i < IREE_ARRAYSIZE(kMetricBits); ++i) {
      sample_record.sample_id = i + 1;
      values[1].value_bits = kMetricBits[i];
      status = write_profile_chunk_iovecs(
          &writer, IREE_HAL_PROFILE_CONTENT_TYPE_DEVICE_METRIC_SAMPLES,
          IREE_SV("device-metric-samples"), IREE_ARRAYSIZE(iovecs), iovecs);
      ++sample_record.source_timestamp;
      sample_record.host_time_begin_ns += 1000;
      sample_record.host_time_end_ns += 1000;
    }
  }

  if (iree_status_is_ok(status)) {
    status = write_smoke_counters(&writer);
  }

  if (iree_status_is_ok(status)) {
    iree_hal_profile_event_relationship_record_t relationship =
        iree_hal_profile_event_relationship_record_default();
    relationship.type =
        IREE_HAL_PROFILE_EVENT_RELATIONSHIP_TYPE_QUEUE_EVENT_HOST_EXECUTION_EVENT;
    relationship.relationship_id = 1;
    relationship.source_type = IREE_HAL_PROFILE_EVENT_ENDPOINT_TYPE_QUEUE_EVENT;
    relationship.target_type =
        IREE_HAL_PROFILE_EVENT_ENDPOINT_TYPE_HOST_EXECUTION_EVENT;
    relationship.physical_device_ordinal = kSmokePhysicalDevice;
    relationship.queue_ordinal = kSmokeQueueOrdinal;
    relationship.stream_id = kSmokeStreamId;
    relationship.source_id = 100;
    relationship.target_id = 102;
    status = write_profile_chunk(
        &writer, IREE_HAL_PROFILE_CONTENT_TYPE_EVENT_RELATIONSHIPS,
        IREE_SV("event-relationships"),
        iree_make_const_byte_span(&relationship, sizeof(relationship)));
  }

  if (iree_status_is_ok(status)) {
    status = iree_hal_profile_sink_end_session(sink, &session_metadata,
                                               IREE_STATUS_OK);
  }
  return status;
}

static iree_status_t write_smoke_profile(iree_string_view_t path,
                                         iree_string_view_t session_name,
                                         bool include_dispatch_events,
                                         bool unaligned_device_clock,
                                         bool duplicate_local_ids) {
  iree_io_file_handle_t* file_handle = NULL;
  IREE_RETURN_IF_ERROR(iree_io_file_handle_create(
      IREE_IO_FILE_MODE_READ | IREE_IO_FILE_MODE_WRITE, path,
      /*initial_size=*/0, iree_allocator_system(), &file_handle));

  iree_hal_profile_sink_t* sink = NULL;
  iree_status_t status = iree_hal_profile_file_sink_create(
      file_handle, iree_allocator_system(), &sink);
  iree_io_file_handle_release(file_handle);
  if (iree_status_is_ok(status)) {
    status =
        write_smoke_session(sink, kSmokeSessionId, session_name,
                            include_dispatch_events, unaligned_device_clock);
  }
  if (iree_status_is_ok(status) && duplicate_local_ids) {
    status = write_smoke_session(
        sink, kSecondSmokeSessionId, IREE_SV("cli-smoke-second"),
        include_dispatch_events, unaligned_device_clock);
  }
  iree_hal_profile_sink_release(sink);
  return status;
}

int main(int argc, char** argv) {
  iree_flags_set_usage("test_fixture_generator", kUsage);
  iree_flags_parse_checked(IREE_FLAGS_PARSE_MODE_DEFAULT, &argc, &argv);

  iree_status_t status = iree_ok_status();
  if (argc != 1) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "expected no positional arguments");
  } else if (!FLAG_output[0]) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "--output is required");
  }

  if (iree_status_is_ok(status)) {
    status = write_smoke_profile(
        iree_make_cstring_view(FLAG_output),
        iree_make_cstring_view(FLAG_session_name), !FLAG_omit_dispatch_events,
        FLAG_unaligned_device_clock, FLAG_duplicate_local_ids);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_fprint(stderr, status);
    iree_status_free(status);
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
