// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/http/model.h"

#include <inttypes.h>

#include "iree/base/printf.h"
#include "loom/runtime/parameter/residency.h"
#include "loom/runtime/program/compilation.h"
#include "loom/runtime/program/variant_pool.h"
#include "loom/runtime/telemetry/stream.h"
#include "loom/serve/service/reasoning.h"
#include "loom/serve/service/service.h"
#include "loom/serve/telemetry/sample.h"
#include "loom/service/inspection.h"
#include "loom/service/kind.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

iree_string_view_t loom_serve_http_model_admission_revision(
    const loom_serve_registered_model_t* model, char storage[36]) {
  const loom_runtime_telemetry_identity_t identity =
      loom_runtime_telemetry_stream_identity(model->stream);
  const int length = iree_snprintf(
      storage, 36, "%016" PRIx64 "-%016" PRIx64 "-%u", identity.created_ns,
      identity.ordinal, model->closed ? 1u : 0u);
  return iree_make_string_view(storage, length);
}

static iree_status_t loom_serve_http_model_write_residency(
    loom_runtime_residency_snapshot_t state, iree_string_builder_t* output) {
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output,
      ",\"active\":%s,\"backing\":\"%s\",\"activations\":"
      "%" PRIu64 ",\"deactivations\":%" PRIu64
      ",\"pins\":%zu,"
      "\"admission\":{\"waiting\":%s,\"count\":%" PRIu64
      ",\"duration_seconds\":%.9f,\"age_seconds\":%.9f}",
      state.active ? "true" : "false", state.elastic ? "elastic" : "fixed",
      state.activity.activations, state.activity.deactivations, state.pin_count,
      state.admission.waiting ? "true" : "false", state.admission.count,
      state.admission.duration_ns / 1e9, state.admission.age_ns / 1e9));
  if (state.elastic) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        ",\"reserved_bytes\":%" PRIu64 ",\"committed_bytes\":%" PRIu64
        ",\"pending_bytes\":%" PRIu64 ",\"releasing_bytes\":%" PRIu64,
        state.memory.reserved_bytes, state.memory.committed_bytes,
        state.memory.pending_bytes, state.memory.releasing_bytes));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_http_model_write_parameters(
    const loom_serve_registered_model_t* model, iree_string_builder_t* output) {
  const loom_serve_parameter_inventory_t inventory =
      loom_serve_registry_parameters(model);
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"trim_blocker\":"));
  const char* blocker = inventory.trim_blocker;
  if (!blocker && !inventory.trimmable) {
    blocker = "Weights already cold";
  }
  if (blocker) {
    IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(
        &stream, iree_make_cstring_view(blocker)));
  } else {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "null"));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"parameters\":{"));
  iree_status_t status = iree_ok_status();
  for (loom_serve_model_component_t component = 0;
       component < LOOM_SERVE_MODEL_COMPONENT_COUNT &&
       iree_status_is_ok(status);
       ++component) {
    if (!loom_serve_registry_has_component(model, component)) {
      continue;
    }
    const loom_serve_registration_parameters_t state =
        inventory.components[component];
    status = iree_string_builder_append_format(
        output, "%s\"%s\":{\"phase\":\"%s\",\"pinned\":%s",
        component ? "," : "", loom_serve_model_component_name(component),
        state.phase ? state.phase : loom_serve_registry_phase(model),
        (model->pinned_components & (1u << component)) ? "true" : "false");
    if (iree_status_is_ok(status) && state.phase &&
        component != LOOM_SERVE_MODEL_COMPONENT_PRIMARY) {
      status = iree_string_builder_append_format(
          output, ",\"preparation_duration_ns\":%" PRIu64,
          state.preparation_duration_ns);
    }
    if (iree_status_is_ok(status) && state.prepared) {
      status = loom_serve_http_model_write_residency(state.parameters, output);
    }
    if (iree_status_is_ok(status) && !iree_status_is_ok(state.status)) {
      status = iree_string_builder_append_format(
          output, ",\"error\":{\"code\":%d,\"message\":",
          iree_status_code(state.status));
      if (iree_status_is_ok(status)) {
        status = loom_json_write_escaped_string(
            &stream, iree_status_message(state.status));
      }
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_cstring(output, "}");
      }
    }
    const loom_runtime_compilation_report_t* report = state.compilation;
    if (iree_status_is_ok(status) && report &&
        (report->commands || report->severities[0] || report->severities[1] ||
         report->severities[2])) {
      status = iree_string_builder_append_cstring(output, ",\"compilation\":");
      if (iree_status_is_ok(status)) {
        status = loom_runtime_compilation_write(report, &stream);
      }
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(output, "}");
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "}");
  }
  return status;
}

static iree_status_t loom_serve_http_model_write_modalities(
    const char* prefix, iree_string_view_list_t modalities,
    bool architecture_output, iree_string_builder_t* output) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, prefix));
  iree_status_t status = iree_ok_status();
  for (iree_host_size_t i = 0;
       i < modalities.count && iree_status_is_ok(status); ++i) {
    if (i) {
      status = iree_string_builder_append_cstring(output, ",");
    }
    if (iree_status_is_ok(status)) {
      iree_string_view_t value = modalities.values[i];
      // llama.cpp clients select decision endpoints using the plural spelling.
      if (architecture_output &&
          iree_string_view_equal(value, IREE_SV("decision"))) {
        value = IREE_SV("decisions");
      }
      status = loom_json_write_escaped_string(&stream, value);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(output, "]");
  }
  return status;
}

iree_status_t loom_serve_http_model_write_json(
    const loom_serve_registered_model_t* admission, bool include_status,
    iree_string_builder_t* output) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(output, &stream);
  const loom_serve_service_t* service = &admission->service;
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
      output, "{\"object\":\"model\",\"id\":"));
  IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(&stream, service->name));
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output, ",\"created\":%" PRId64 ",\"owned_by\":\"local\"",
      admission->registered_unix_seconds));
  const iree_string_view_list_t inputs = service->capabilities.input_modalities;
  const iree_string_view_list_t outputs =
      service->capabilities.output_modalities;
  if (inputs.count || outputs.count) {
    IREE_RETURN_IF_ERROR(loom_serve_http_model_write_modalities(
        ",\"architecture\":{\"input_modalities\":[", inputs, false, output));
    IREE_RETURN_IF_ERROR(loom_serve_http_model_write_modalities(
        ",\"output_modalities\":[", outputs, true, output));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "}"));
  }
  if (inputs.count) {
    IREE_RETURN_IF_ERROR(loom_serve_http_model_write_modalities(
        ",\"input_modalities\":[", inputs, false, output));
  }
  if (outputs.count) {
    IREE_RETURN_IF_ERROR(loom_serve_http_model_write_modalities(
        ",\"output_modalities\":[", outputs, false, output));
  }
  const loom_serve_reasoning_t reasoning = service->capabilities.reasoning;
  if (reasoning.support != LOOM_SERVE_REASONING_UNKNOWN) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"reasoning\":%s",
        reasoning.support == LOOM_SERVE_REASONING_SUPPORTED ? "true"
                                                            : "false"));
  }
  if (reasoning.efforts) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(
        output, ",\"supported_reasoning_levels\":["));
    bool comma = false;
    iree_status_t status = iree_ok_status();
    for (int32_t effort = 0; effort < LOOM_SERVE_REASONING_EFFORT_COUNT &&
                             iree_status_is_ok(status);
         ++effort) {
      if (!(reasoning.efforts & (1u << effort))) {
        continue;
      }
      status = iree_string_builder_append_format(
          output, "%s\"%s\"", comma ? "," : "",
          loom_serve_reasoning_effort_name(
              (loom_serve_reasoning_effort_t)effort));
      comma = true;
    }
    IREE_RETURN_IF_ERROR(status);
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, "],\"default_reasoning_level\":\"%s\"",
        loom_serve_reasoning_effort_name(
            (loom_serve_reasoning_effort_t)reasoning.default_effort)));
  }
  if (service->capabilities.context_length) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"context_length\":%zu",
        service->capabilities.context_length));
  }
  if (service->capabilities.max_output_tokens) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"limits\":{\"max_output_tokens\":%zu",
        service->capabilities.max_output_tokens));
    if (service->capabilities.default_output_tokens) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, ",\"default_output_tokens\":%zu",
          service->capabilities.default_output_tokens));
    }
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "}"));
  }
  IREE_RETURN_IF_ERROR(
      iree_string_builder_append_cstring(output, ",\"loom\":{\"kind\":"));
  IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(
      &stream, iree_make_cstring_view(loom_service_kind_name(service->kind))));
  if (service->http.endpoint) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"endpoint\":"));
    IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(
        &stream, iree_make_cstring_view(service->http.endpoint)));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
      output, ",\"tokenize\":%s", service->tokenizer ? "true" : "false"));
  if (service->capabilities.input_token_count) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"input_tokens\":true"));
  }
  if (service->capabilities.image_edit.max_images > 0) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        ",\"image_edit\":{\"endpoint\":\"/v1/images/edits\","
        "\"max_images\":%" PRIu32
        ",\"mask\":%s,\"auto_size\":%s,"
        "\"max_width\":%" PRIu32 ",\"max_height\":%" PRIu32
        ",\"max_pixels\":%" PRIu64 ",\"max_compressed_bytes\":%" PRIu64
        ",\"max_media_bytes\":%" PRIu64 "}",
        service->capabilities.image_edit.max_images,
        service->capabilities.image_edit.mask ? "true" : "false",
        service->capabilities.image_edit.auto_size ? "true" : "false",
        service->capabilities.image_edit.max_width,
        service->capabilities.image_edit.max_height,
        service->capabilities.image_edit.max_pixels,
        service->capabilities.image_edit.max_compressed_bytes,
        service->capabilities.image_edit.max_media_bytes));
  }
  if (admission->phase == LOOM_SERVE_REGISTRATION_READY &&
      service->reconfiguration.pool) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output, ",\"variants\":{\"selected\":%" PRIu64 ",\"count\":%zu}",
        service->reconfiguration.selected(service->reconfiguration.self),
        loom_runtime_variant_pool_count(service->reconfiguration.pool)));
  }
  if (admission->incarnation) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        ",\"incarnation\":%" PRIu64 ",\"registration\":\"%s\",\"device\":",
        admission->incarnation, loom_serve_registry_phase(admission)));
    IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(
        &stream, admission->configuration.device));
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"pool\":"));
    IREE_RETURN_IF_ERROR(
        loom_json_write_escaped_string(&stream, admission->configuration.pool));
    if (!iree_status_is_ok(admission->status)) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, ",\"error\":{\"code\":%d,\"message\":",
          iree_status_code(admission->status)));
      IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(
          &stream, iree_status_message(admission->status)));
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(output, "}"));
    }
    const loom_runtime_compilation_report_t* report = &admission->compilation;
    if (include_status) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, ",\"preparation_duration_ns\":%" PRIu64,
          loom_serve_registry_preparation_duration_ns(admission)));
    }
    if (include_status && (report->commands || report->severities[0] ||
                           report->severities[1] || report->severities[2])) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(output, ",\"compilation\":"));
      IREE_RETURN_IF_ERROR(loom_runtime_compilation_write(report, &stream));
    }
  }
  if (include_status) {
    if (admission->incarnation && !admission->removal) {
      char storage[36];
      const iree_string_view_t revision =
          loom_serve_http_model_admission_revision(admission, storage);
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output, ",\"admission_revision\":\"%.*s\"", (int)revision.size,
          revision.data));
    }
    if (admission->incarnation) {
      static const char* const operations[] = {"idle", "waiting", "activating",
                                               "deactivating"};
      IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
          output,
          ",\"parameter_operation\":\"%s\",\"parameter_component\":\"%s\"",
          operations[admission->parameter_operation],
          loom_serve_model_component_name(admission->parameter_component)));
      IREE_RETURN_IF_ERROR(
          loom_serve_http_model_write_parameters(admission, output));
    }
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"counters\":"));
    IREE_RETURN_IF_ERROR(loom_serve_telemetry_counters_write_json(
        service->telemetry.counters, output));
    const loom_service_snapshot_t state =
        loom_serve_registry_snapshot(admission);
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_cstring(output, ",\"status\":{\"phase\":"));
    IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(
        &stream, iree_make_cstring_view(state.phase)));
    IREE_RETURN_IF_ERROR(iree_string_builder_append_format(
        output,
        ",\"queued_requests\":%zu,\"active_requests\":%zu,"
        "\"oldest_queued_age_seconds\":%.9f,\"oldest_active_age_seconds\":%."
        "9f,\"admission\":\"%s\",\"held_requests\":%zu,"
        "\"tokenizer_requests\":%zu}",
        state.queued_requests, state.active_requests,
        state.oldest_queued_age / 1e9, state.oldest_active_age / 1e9,
        loom_serve_registry_admission_phase(admission, &state),
        admission->held_count, admission->tokenizer_count));
  }
  return iree_string_builder_append_cstring(output, "}}");
}
