// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/model_registration.h"

#include <string.h>

#include "loom/runtime/storage/memory.h"
#include "loom/runtime/storage/spill_file.h"
#include "loom/runtime/wake.h"
#include "loom/serve/service/finite/http.h"
#include "loom/serve/service/image/http.h"
#include "loom/serve/service/image/model.h"
#include "loom/serve/service/image/service.h"
#include "loom/serve/service/recognition/http.h"
#include "loom/serve/service/recognition/model.h"
#include "loom/serve/service/recognition/service.h"
#include "loom/serve/service/speech/model.h"
#include "loom/serve/service/speech/service.h"
#include "loom/serve/service/speech/voice_load.h"
#include "loom/serve/service/text/cache_policy.h"
#include "loom/serve/service/text/ring_decision.h"
#include "loom/serve/service/text/ring_plan.h"
#include "loom/serve/service/text/ring_suspension.h"
#include "loom/serve/service/text/service.h"
#include "loom/serve/service/text/shard.h"
#include "loom/service/finite/component.h"
#include "loom/service/finite/decision/protocol.h"
#include "loom/service/finite/embedding/protocol.h"
#include "loom/service/finite/model.h"
#include "loom/service/finite/registration.h"
#include "loom/service/finite/service.h"

static loom_serve_registration_parameters_t
loom_serve_registration_prepared_parameters(
    loom_runtime_residency_snapshot_t parameters) {
  return (loom_serve_registration_parameters_t){
      .phase = "ready",
      .prepared = true,
      .deactivatable = parameters.elastic,
      .parameters = parameters};
}

static iree_status_t loom_serve_model_finite_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_service_finite_service_t* service = NULL;
  iree_status_t status = loom_service_finite_registration_prepare(
      self,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVICE_FINITE_LOAD_FLAG_CANCEL
          : 0,
      out_complete, &service, out_report);
  if (iree_status_is_ok(status) && *out_complete) {
    *out_service = loom_serve_finite_http_interface(service);
  }
  return status;
}

static iree_status_t loom_serve_model_finite_retire(void* self,
                                                    bool* out_complete) {
  return loom_service_finite_registration_retire(self, out_complete);
}

static void loom_serve_model_finite_destroy(void* self) {
  loom_service_finite_registration_free(self);
}

static loom_serve_registration_parameters_t loom_serve_model_finite_parameters(
    void* self, loom_serve_model_component_t component) {
  return loom_serve_registration_prepared_parameters(
      loom_service_finite_registration_parameters(self));
}

static void loom_serve_model_finite_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_service_finite_registration_set_pinned(self, pinned);
}

static iree_status_t loom_serve_model_finite_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  return loom_service_finite_registration_deactivate(self, out_complete);
}

static iree_status_t loom_serve_model_finite_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  return loom_service_finite_registration_activate(self, flags, out_phase);
}

static iree_status_t loom_serve_finite_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  const loom_service_finite_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options,
      .specialization_cache = configuration->specialization_cache};
  const loom_service_finite_registration_options_t service_options = {
      .protocol = configuration->kind == LOOM_SERVICE_KIND_EMBEDDING
                      ? loom_service_embedding_protocol()
                      : loom_service_decision_protocol(),
      .name = configuration->name,
      .capacity = configuration->pending_requests,
      .variant_capacity = configuration->variant_capacity,
      .heartbeat_interval = options->heartbeat_interval,
      .stream = stream};
  loom_service_finite_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(loom_service_finite_registration_allocate(
      loom_runtime_device_group_at(options->device_group,
                                   configuration->device_index),
      loom_runtime_device_group_pool_at(options->device_group,
                                        configuration->pool_index),
      &model_options, &service_options, observer, host_allocator,
      &registration));
  *out_registration = (loom_serve_registration_t){
      .self = registration,
      .prepare = loom_serve_model_finite_prepare,
      .retire = loom_serve_model_finite_retire,
      .parameters = loom_serve_model_finite_parameters,
      .set_pinned = loom_serve_model_finite_set_pinned,
      .activate = loom_serve_model_finite_activate,
      .deactivate = loom_serve_model_finite_deactivate,
      .destroy = loom_serve_model_finite_destroy};
  return iree_ok_status();
}

typedef struct loom_serve_image_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_image_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_image_model_t* model;
  // Owned HTTP service, destroyed after CPU and external borrowers retire.
  loom_serve_image_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_image_registration_t;

static iree_status_t loom_serve_image_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_image_registration_t* registration = self;
  iree_status_t status = loom_serve_image_load_advance(
      registration->load,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVE_IMAGE_LOAD_FLAG_CANCEL
          : 0,
      out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_image_load_report(registration->load);
  if (iree_status_is_ok(status)) {
    registration->model = loom_serve_image_load_take_model(registration->load);
    status = loom_serve_image_load_free(registration->load);
    if (iree_status_is_ok(status)) {
      registration->load = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_image_service_options_t service_options = {
        .name = configuration->name,
        .width = configuration->image.width,
        .height = configuration->image.height,
        .pending_capacity = configuration->pending_requests,
        .variant_capacity = configuration->variant_capacity,
        .heartbeat_interval = registration->options->heartbeat_interval};
    status = loom_serve_image_service_allocate(
        loom_runtime_device_host(registration->device),
        loom_serve_image_model_generator(registration->model), &service_options,
        registration->stream, registration->host_allocator,
        &registration->service);
  }
  if (iree_status_is_ok(status)) {
    *out_service = loom_serve_image_http_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_image_registration_retire(void* self,
                                                          bool* out_complete) {
  loom_serve_image_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_image_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_image_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_image_model_retire(registration->model,
                                  registration->observer.wake,
                                  registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_image_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_image_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_image_registration_destroy(void* self) {
  loom_serve_image_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_image_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_image_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_serve_image_model_parameters(registration->model));
}

static void loom_serve_image_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_image_registration_t* registration = self;
  loom_serve_image_model_set_pinned(registration->model, pinned);
}

static iree_status_t loom_serve_image_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_image_registration_t* registration = self;
  return loom_serve_image_model_deactivate(registration->model, out_complete);
}

static iree_status_t loom_serve_image_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_image_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_image_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_image_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_image_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_image_model_options_t model_options = {
      .sources = configuration->sources,
      .checkpoint_directory = configuration->image.checkpoint,
      .adapter_path = configuration->image.adapter,
      .options = configuration->options,
      .height = configuration->image.height,
      .width = configuration->image.width,
      .text_tokens = configuration->image.text_tokens,
      .command_quantum = configuration->image.command_quantum,
      .specialization_cache = configuration->specialization_cache};
  iree_status_t status = loom_serve_image_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_image_registration_prepare,
        .retire = loom_serve_image_registration_retire,
        .parameters = loom_serve_image_registration_parameters,
        .set_pinned = loom_serve_image_registration_set_pinned,
        .activate = loom_serve_image_registration_activate,
        .deactivate = loom_serve_image_registration_deactivate,
        .destroy = loom_serve_image_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_speech_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_speech_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_speech_model_t* model;
  // Owned HTTP service, destroyed after CPU and external borrowers retire.
  loom_serve_speech_service_t* service;
  // Original card recordings, joined before publication or retirement.
  loom_serve_speech_voice_load_t* voices;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_speech_registration_t;

static iree_status_t loom_serve_speech_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_speech_registration_t* registration = self;
  const bool cancel =
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL);
  *out_complete = false;
  iree_status_t status = iree_ok_status();
  if (registration->load) {
    bool loaded = false;
    status = loom_serve_speech_load_advance(
        registration->load, cancel ? LOOM_SERVE_SPEECH_LOAD_FLAG_CANCEL : 0,
        &loaded);
    if (!loaded) {
      return status;
    }
    *out_report = *loom_serve_speech_load_report(registration->load);
    if (iree_status_is_ok(status)) {
      registration->model =
          loom_serve_speech_load_take_model(registration->load);
      status = loom_serve_speech_load_free(registration->load);
      if (iree_status_is_ok(status)) {
        registration->load = NULL;
      }
    }
    if (iree_status_is_ok(status)) {
      const loom_serve_model_configuration_t* configuration =
          registration->configuration;
      const loom_serve_speech_service_options_t service_options = {
          .name = configuration->name,
          .pending_capacity = configuration->pending_requests,
          .heartbeat_interval = registration->options->heartbeat_interval};
      status = loom_serve_speech_service_allocate(
          loom_runtime_device_host(registration->device),
          loom_serve_speech_model_generator(registration->model),
          &service_options, registration->stream, registration->host_allocator,
          &registration->service);
    }
    if (iree_status_is_ok(status)) {
      status = loom_serve_speech_voice_load_allocate(
          loom_runtime_device_host(registration->device),
          &registration->configuration->sources, registration->service,
          registration->observer, registration->host_allocator,
          &registration->voices);
    }
    if (!iree_status_is_ok(status)) {
      *out_complete = true;
      return status;
    }
  }
  status = loom_serve_speech_voice_load_advance(registration->voices, cancel,
                                                out_complete);
  if (*out_complete) {
    loom_serve_speech_voice_load_free(registration->voices);
    registration->voices = NULL;
    if (iree_status_is_ok(status)) {
      *out_service = loom_serve_speech_service_interface(registration->service);
    }
  }
  return status;
}

static iree_status_t loom_serve_speech_registration_retire(void* self,
                                                           bool* out_complete) {
  loom_serve_speech_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_speech_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_speech_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_speech_model_retire(registration->model,
                                   registration->observer.wake,
                                   registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_speech_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_speech_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_speech_registration_destroy(void* self) {
  loom_serve_speech_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_speech_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_speech_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_speech_model_residency(registration->model)));
}

static void loom_serve_speech_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_speech_registration_t* registration = self;
  loom_runtime_residency_set_pinned(
      loom_serve_speech_model_residency(registration->model), pinned);
}

static iree_status_t loom_serve_speech_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_speech_registration_t* registration = self;
  return loom_runtime_residency_deactivate(
      loom_serve_speech_model_residency(registration->model), out_complete);
}

static iree_status_t loom_serve_speech_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_speech_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_speech_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_speech_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_speech_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_speech_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options};
  iree_status_t status = loom_serve_speech_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_speech_registration_prepare,
        .retire = loom_serve_speech_registration_retire,
        .parameters = loom_serve_speech_registration_parameters,
        .set_pinned = loom_serve_speech_registration_set_pinned,
        .activate = loom_serve_speech_registration_activate,
        .deactivate = loom_serve_speech_registration_deactivate,
        .destroy = loom_serve_speech_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_recognition_registration_t {
  // Allocator owning this operation, independent of model allocations.
  iree_allocator_t host_allocator;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Borrowed immutable declaration owned by the stable registration slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback, never an inline model operation.
  loom_runtime_wake_callback_t observer;
  // Borrowed registration-wide history, published only by this shared owner.
  loom_runtime_telemetry_stream_t* stream;
  // Owned unstarted/live/terminal source load, consumed before publication.
  loom_serve_recognition_load_t* load;
  // Owned prepared model, retained through actual consumer retirement.
  loom_serve_recognition_model_t* model;
  // Owned native/HTTP service, destroyed after CPU and external borrowers
  // retire.
  loom_serve_recognition_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have been relinquished with an ownership wake installed.
  bool retiring;
} loom_serve_recognition_registration_t;

static iree_status_t loom_serve_recognition_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_recognition_registration_t* registration = self;
  iree_status_t status = loom_serve_recognition_load_advance(
      registration->load,
      iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)
          ? LOOM_SERVE_RECOGNITION_LOAD_FLAG_CANCEL
          : 0,
      out_complete);
  if (!*out_complete) {
    return status;
  }
  *out_report = *loom_serve_recognition_load_report(registration->load);
  if (iree_status_is_ok(status)) {
    registration->model =
        loom_serve_recognition_load_take_model(registration->load);
    status = loom_serve_recognition_load_free(registration->load);
    if (iree_status_is_ok(status)) {
      registration->load = NULL;
    }
  }
  if (iree_status_is_ok(status)) {
    const loom_serve_model_configuration_t* configuration =
        registration->configuration;
    const loom_serve_recognition_service_options_t service_options = {
        .name = configuration->name,
        .kind = configuration->kind,
        .pending_capacity = configuration->pending_requests,
        .request_limit = 64 * 1024,
        .document_limit = 1024 * 1024,
        .decode_frames = 4096,
        .conversion_limit = 8 * 1024 * 1024};
    status = loom_serve_recognition_service_allocate(
        loom_runtime_device_host(registration->device),
        loom_serve_recognition_model_generator(registration->model),
        &service_options, registration->stream, registration->host_allocator,
        &registration->service);
  }
  if (iree_status_is_ok(status)) {
    *out_service =
        registration->configuration->kind == LOOM_SERVICE_KIND_RECOGNITION
            ? loom_serve_recognition_http_interface(registration->service)
            : loom_serve_recognition_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_recognition_registration_retire(
    void* self, bool* out_complete) {
  loom_serve_recognition_registration_t* registration = self;
  *out_complete = true;
  if (registration->load) {
    IREE_RETURN_IF_ERROR(loom_serve_recognition_load_free(registration->load));
    registration->load = NULL;
  }
  loom_serve_recognition_service_free(registration->service);
  registration->service = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_recognition_model_retire(registration->model,
                                        registration->observer.wake,
                                        registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_recognition_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_recognition_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_recognition_registration_destroy(void* self) {
  loom_serve_recognition_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_recognition_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_recognition_registration_t* registration = self;
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_recognition_model_residency(registration->model)));
}

static void loom_serve_recognition_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_recognition_registration_t* registration = self;
  loom_runtime_residency_set_pinned(
      loom_serve_recognition_model_residency(registration->model), pinned);
}

static iree_status_t loom_serve_recognition_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_recognition_registration_t* registration = self;
  return loom_runtime_residency_deactivate(
      loom_serve_recognition_model_residency(registration->model),
      out_complete);
}

static iree_status_t loom_serve_recognition_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  *out_component_status = iree_ok_status();
  loom_serve_recognition_registration_t* registration = self;
  return loom_runtime_activation_poll(
      &registration->activation,
      loom_serve_recognition_model_residency(registration->model),
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_recognition_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  loom_serve_recognition_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  const loom_serve_recognition_model_options_t model_options = {
      .sources = configuration->sources,
      .asset_directory = configuration->assets,
      .options = configuration->options};
  iree_status_t status = loom_serve_recognition_load_allocate(
      registration->device, pool, &model_options, observer.wake,
      observer.user_data, host_allocator, &registration->load);
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_recognition_registration_prepare,
        .retire = loom_serve_recognition_registration_retire,
        .parameters = loom_serve_recognition_registration_parameters,
        .set_pinned = loom_serve_recognition_registration_set_pinned,
        .activate = loom_serve_recognition_registration_activate,
        .deactivate = loom_serve_recognition_registration_deactivate,
        .destroy = loom_serve_recognition_registration_destroy};
  } else {
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

typedef struct loom_serve_text_registration_t {
  // Allocator owning this registration and its load operation.
  iree_allocator_t host_allocator;
  // Borrowed server capabilities and reporting policy.
  const loom_serve_model_registration_options_t* options;
  // Borrowed device resolved at declaration admission, alive through
  // retirement.
  loom_runtime_device_t* device;
  // Immutable declaration retained by the stable registry slot.
  const loom_serve_model_configuration_t* configuration;
  // Owner scheduling callback; no destruction occurs on its calling thread.
  loom_runtime_wake_callback_t observer;
  // Registration-wide history retained beyond service retirement.
  loom_runtime_telemetry_stream_t* stream;
  // Owned preparation operation, transferred on every terminal outcome.
  loom_serve_text_load_t* load;
  // Partial or prepared model retained through actual consumer retirement.
  loom_serve_text_model_t* model;
  // Owned dormant/on-demand image model, independent of text residency.
  loom_service_finite_component_t* image;
  // Service borrowing model state until all protocol claims are resolved.
  loom_serve_text_service_t* service;
  // Explicit warmup, joined before service/model retirement.
  loom_runtime_activation_t* activation;
  // Model consumers have relinquished views with an ownership wake installed.
  bool retiring;
  // Operator-facing reason this registration has not published, formatted on
  // demand so the status endpoint borrows it without owning a status object.
  char waiting[64];
} loom_serve_text_registration_t;

// Why a sharded deployment is still preparing. A ring whose other shards were
// never registered waits forever and correctly so, which through the phase
// alone is indistinguishable from a slow load; naming the count it is short of
// turns an indefinite silence into something an operator can act on.
static const char* loom_serve_text_registration_waiting(void* self) {
  loom_serve_text_registration_t* registration = self;
  if (registration->service || registration->configuration->shard_count < 2 ||
      loom_serve_shard_ring_is_complete(registration->options->shard_ring)) {
    return NULL;
  }
  iree_host_size_t primed = 0, shards = 0;
  loom_serve_shard_ring_progress(registration->options->shard_ring, &primed,
                                 &shards);
  const int length =
      snprintf(registration->waiting, sizeof(registration->waiting),
               "%" PRIhsz " of %" PRIhsz " shards of this ring have prepared",
               primed, shards);
  if (length < 0 || (size_t)length >= sizeof(registration->waiting)) {
    return NULL;
  }
  return registration->waiting;
}

// Reserves this deployment's ring regions as soon as its source declarations
// exist. Runs on the preparation worker that produced them, which is what keeps
// the reservation off the owner turn; the ring owns the regions, so the shard
// index is all this needs beyond the geometry the model reports.
// The ring's handle on this shard's service. It pushes onto that service's
// arrival queue and returns; the owner that is mid-turn in a sibling service
// advances this one on its own next pass, so nothing here re-enters an advance.
static iree_status_t loom_serve_text_registration_mirror(
    void* self, uint64_t sequence, iree_string_view_t body,
    iree_string_view_t name, iree_string_view_t checkpoint) {
  return loom_serve_text_service_try_open_mirror(self, sequence, body, name,
                                                 checkpoint);
}

static iree_status_t loom_serve_text_registration_check(
    void* self, iree_string_view_t name, iree_string_view_t checkpoint) {
  return loom_serve_text_service_check_mirror(self, name, checkpoint);
}

static iree_status_t loom_serve_text_registration_open_checkpoint(
    void* self, const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control) {
  return loom_serve_text_service_try_open_checkpoint(self, request,
                                                     out_control);
}

static iree_status_t loom_serve_text_registration_shard_regions(
    void* user_data, iree_device_size_t extent, iree_device_size_t alignment,
    iree_hal_buffer_t** out_published, iree_hal_buffer_t** out_consumed,
    iree_hal_buffer_t** out_flags) {
  loom_serve_text_registration_t* registration = user_data;
  return loom_serve_shard_ring_regions(registration->options->shard_ring,
                                       registration->configuration->shard_index,
                                       extent, alignment, out_published,
                                       out_consumed, out_flags);
}

// Live logical requests one ring can track. Rows per shard times shards is the
// real bound and no configuration approaches this; see the claims field.
#define LOOM_SERVE_SHARD_RING_MAX_CLAIMS 256

struct loom_serve_shard_ring_t {
  // Allocation policy for this ring, independent of any registration.
  iree_allocator_t host_allocator;
  // Guards every field below. The shards of a ring are independent
  // deployments whose preparation runs concurrently on different workers, so
  // reserve-or-find has no serialization from its callers: two shards can
  // arrive together and both would otherwise decide they were first.
  iree_slim_mutex_t mutex;
  // Borrowed application group creating the plan and owning its queues.
  loom_runtime_device_group_t* group;
  // Borrowed group-owned ordering pool, or NULL when this machine has no
  // exchange lane on every card.
  loom_runtime_pool_t* flags;
  // Cards in the ring, adopted from the first card that qualifies; zero until
  // one does.
  iree_host_size_t shard_count;
  // Owned flag reservation shared by every shard, one page-granular slot each.
  // Reserved when the first card qualifies, because the slot count is the ring
  // size and no card knows it before one deployment names it.
  iree_hal_buffer_t* slots;
  // Borrowed exchange owner per shard, resolved from the first qualifying
  // deployment's own key. Entry i is required onto card i and holds the
  // partial shard i publishes.
  loom_runtime_pool_t* pools[LOOM_RUNTIME_POOL_MAX_SHARD_COUNT];
  // Whether the set above came from a deployment's ring_pool rather than from
  // its storage owner. A diagnostic has to name the field an operator would
  // edit, and after resolution nothing else records which one that was.
  bool dedicated;
  // Owned published partial per shard, reserved on first request from
  // pools[i]. Entry i is the region shard i writes and shard i+1 reads.
  iree_hal_buffer_t* regions[LOOM_RUNTIME_POOL_MAX_SHARD_COUNT];
  // Declared geometry of one ring root, established by the first requester.
  iree_device_size_t extent;
  // Shards that have primed their slots, as a membership set.
  uint64_t primed;
  // Owner wakes in shard order, retained so the shard that completes the ring
  // can schedule the turns that are holding publication.
  loom_runtime_wake_callback_t observers[LOOM_RUNTIME_POOL_MAX_SHARD_COUNT];
  // Guards the sequence counter, the claim table and the member hooks, and
  // nothing else.
  //
  // Deliberately NOT ring->mutex. That one is held across a device-pool
  // reservation on a preparation worker (see the comment at
  // loom_serve_shard_ring_regions), and a materialize transaction there needs
  // device progress from the serialized owner. An owner turn that blocked on
  // ring->mutex to claim a row could therefore be waiting on work only it can
  // make. Keeping the two locks apart removes that edge entirely; nothing below
  // ever takes both.
  iree_slim_mutex_t claims_mutex;
  // Monotonic ring-wide logical request identity. Never handed out as zero,
  // which is the "not a ring request" value every sharded path keys on.
  uint64_t sequence;
  // Borrowed per-shard mirrored-admission hook; a zeroed entry is detached.
  loom_serve_shard_ring_member_t members[LOOM_RUNTIME_POOL_MAX_SHARD_COUNT];
  // First shard of the ring whose service failed, or IREE_HOST_SIZE_MAX, and
  // its status code.
  iree_host_size_t failed_shard;
  iree_status_code_t failed_code;
  // Row of record per live logical request.
  //
  // A ring needs at most one entry per resident row of one shard, because a
  // claim is taken at admission and released as that request's row is
  // released, and every shard of the ring puts the same request in the same
  // row. The table is sized well above any configured row count; exhaustion is
  // reported rather than resolved by reusing a row a peer still computes in.
  struct {
    // Ring-wide logical request, or zero for a free entry.
    uint64_t sequence;
    // Row every shard of the ring puts that request in.
    iree_host_size_t row;
    // Shards that have claimed and not yet released it, as a membership set.
    uint64_t holders;
  } claims[LOOM_SERVE_SHARD_RING_MAX_CLAIMS];
  // What each submission admits and holds; see placed_rows and submitted in
  // shard.h.
  loom_serve_text_ring_plans_t plans;
  // Eviction decisions every shard applies; see decide in shard.h.
  loom_serve_text_ring_decisions_t decisions;
  // Epochs each shard has submitted; see submitted in shard.h.
  uint64_t submitted[64];
  // Cancelled requests and the submission at which every shard drops them,
  // kept until every shard has released its copy.
  struct {
    uint64_t sequence;
    uint64_t submission;
    uint64_t released;
    // Why a shard rejected it, or OK; see reject in shard.h.
    iree_status_code_t code;
    char message[LOOM_SERVE_TEXT_SHARD_REASON_CAPACITY];
  } cancels[LOOM_SERVE_SHARD_RING_MAX_CLAIMS];
  // Suspended requests; see suspend in shard.h.
  loom_serve_text_ring_suspensions_t suspensions;
};

iree_status_t loom_serve_shard_ring_allocate(
    loom_runtime_device_group_t* group, loom_runtime_pool_t* flags,
    iree_allocator_t host_allocator, loom_serve_shard_ring_t** out_ring) {
  *out_ring = NULL;
  loom_serve_shard_ring_t* ring = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, sizeof(*ring), (void**)&ring));
  ring->host_allocator = host_allocator;
  ring->group = group;
  ring->flags = flags;
  iree_slim_mutex_initialize(&ring->mutex);
  iree_slim_mutex_initialize(&ring->claims_mutex);
  ring->failed_shard = IREE_HOST_SIZE_MAX;
  loom_serve_text_ring_decisions_initialize(&ring->decisions);
  *out_ring = ring;
  return iree_ok_status();
}

void loom_serve_shard_ring_free(loom_serve_shard_ring_t* ring) {
  if (!ring) {
    return;
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->regions); ++i) {
    iree_hal_buffer_release(ring->regions[i]);
  }
  iree_hal_buffer_release(ring->slots);
  loom_serve_text_ring_decisions_deinitialize(&ring->decisions);
  iree_slim_mutex_deinitialize(&ring->claims_mutex);
  iree_slim_mutex_deinitialize(&ring->mutex);
  iree_allocator_free(ring->host_allocator, ring);
}

// Derives a shard set's key prefix from one member's key, which is the whole
// of how a deployment names pools it does not own: a set is keyed
// "<prefix>.<index>", so the member's own index is what its key must end in
// and everything before the separator names its siblings. |field| is the
// deployment field the key came from, so a rejection names what to edit.
static iree_status_t loom_serve_shard_ring_set_prefix(
    iree_host_size_t shard_index, iree_string_view_t member_key,
    const char* field, iree_string_view_t* out_prefix) {
  char suffix[24];
  const int length = snprintf(suffix, sizeof(suffix), ".%" PRIhsz, shard_index);
  if (length < 0 || (size_t)length >= sizeof(suffix) ||
      !iree_string_view_ends_with(
          member_key, iree_make_string_view(suffix,
                                            (iree_host_size_t)length))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "shard %" PRIhsz " names '%.*s' as its %s; a shard set is keyed "
        "'<prefix>.<index>', so this deployment's %s must end in '%s'",
        shard_index, (int)member_key.size, member_key.data, field, field,
        suffix);
  }
  *out_prefix = iree_make_string_view(
      member_key.data, member_key.size - (iree_host_size_t)length);
  return iree_ok_status();
}

// Resolves the whole exchange set from one member's key and checks that the set
// can actually host a peer load.
//
// Placement is load bearing here, not decoration. Region i must come from the
// pool required onto card i, because that requirement is exactly what makes a
// consumer's read of its predecessor cross the link. A configuration that
// placed two shards in one allocation domain would turn a peer load into a
// local read and still produce entirely plausible output, which is the failure
// peer_load_test's distinct-placement guard exists to catch. It is cheaper to
// reject it here than to measure it later and believe the number.
//
// |dedicated| says the set is the deployment's ring_pool rather than its
// storage owner. That changes nothing about the checks above - the exchange
// regions need the same placement either way - and adds the membership check
// below, which only a separated set can get wrong.
static iree_status_t loom_serve_shard_ring_resolve_pools(
    loom_serve_shard_ring_t* ring, iree_host_size_t shard_count,
    iree_host_size_t shard_index, iree_string_view_t pool_key, bool dedicated) {
  const char* field = dedicated ? "ring_pool" : "pool";
  iree_string_view_t prefix = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_serve_shard_ring_set_prefix(shard_index, pool_key,
                                                        field, &prefix));
  ring->dedicated = dedicated;
  const loom_runtime_pool_binding_t* bindings =
      loom_runtime_device_group_pool_bindings(ring->group);
  const iree_host_size_t count =
      loom_runtime_device_group_pool_count(ring->group);
  uint32_t nodes[LOOM_RUNTIME_POOL_MAX_SHARD_COUNT];
  uint64_t masks[LOOM_RUNTIME_POOL_MAX_SHARD_COUNT];
  uint64_t ring_mask = 0;
  for (iree_host_size_t shard = 0; shard < shard_count; ++shard) {
    char key[LOOM_RUNTIME_POOL_MAX_SHARD_PREFIX + 24];
    const int keyed = snprintf(key, sizeof(key), "%.*s.%" PRIhsz,
                               (int)prefix.size, prefix.data, shard);
    if (keyed < 0 || (size_t)keyed >= sizeof(key)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "shard set key for shard %" PRIhsz
                              " does not fit %zu bytes",
                              shard, sizeof(key));
    }
    const iree_string_view_t name =
        iree_make_string_view(key, (iree_host_size_t)keyed);
    iree_host_size_t index = 0;
    while (index < count &&
           !iree_string_view_equal(bindings[index].name, name)) {
      ++index;
    }
    if (index == count) {
      return iree_make_status(IREE_STATUS_NOT_FOUND,
                              "a ring of %" PRIhsz
                              " cards needs %s '%.*s', which this "
                              "machine does not declare",
                              shard_count, field, (int)name.size, name.data);
    }
    ring->pools[shard] = loom_runtime_device_group_pool_at(ring->group, index);
    masks[shard] = bindings[index].device_mask;
    ring_mask |= masks[shard];
    iree_hal_pool_capabilities_t capabilities;
    iree_hal_pool_query_capabilities(
        loom_runtime_pool_storage(ring->pools[shard]), &capabilities);
    if (capabilities.placement.mode != IREE_HAL_POOL_PLACEMENT_REQUIRED) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "%s '%.*s' is not required onto one card, so shard "
          "%" PRIhsz " could not be read as a peer",
          field, (int)name.size, name.data, shard);
    }
    nodes[shard] = capabilities.placement.node;
    for (iree_host_size_t earlier = 0; earlier < shard; ++earlier) {
      if (nodes[earlier] == nodes[shard]) {
        return iree_make_status(
            IREE_STATUS_INVALID_ARGUMENT,
            "shards %" PRIhsz " and %" PRIhsz
            " are both required onto allocation domain %u, so one would read "
            "the other locally instead of over the link",
            earlier, shard, nodes[shard]);
      }
    }
  }
  if (!dedicated) {
    return iree_ok_status();
  }
  // A separated exchange set is checked whole, here, rather than only through
  // the per-card admission query each shard runs as it registers. The whole
  // reason to separate it is that the storage owner may now name one card, so
  // the exchange pools are the only peer-visible storage left and a narrowed
  // one is the single mistake that reintroduces the failure this field exists
  // to avoid. Narrowing reads like a tightening and costs no capacity. Per
  // card, a shard binds only its own region and its predecessor's, so a ring
  // of four would not learn that shard 2's pool was narrowed until shard 2 or
  // shard 3 registered - after a card had uploaded weights. The union of the
  // members' consumer lists is the set's own card list, so a member missing a
  // bit of it names precisely which card it locked out.
  const iree_string_view_list_t names =
      loom_runtime_device_group_names(ring->group);
  for (iree_host_size_t shard = 0; shard < shard_count; ++shard) {
    const uint64_t missing = ring_mask & ~masks[shard];
    if (!missing) {
      continue;
    }
    iree_host_size_t card = 0;
    while (card < 63 && !(missing & (UINT64_C(1) << card))) {
      ++card;
    }
    const iree_string_view_t absent =
        card < names.count ? names.values[card] : IREE_SV("<unnamed>");
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "ring_pool '%.*s.%" PRIhsz "' does not list card '%.*s' among its "
        "devices, but that card is in this ring, so it could not bind shard "
        "%" PRIhsz
        "'s partial to a dispatch. Every member of a ring_pool set names every "
        "card of the ring; only its placement names the one card it is on",
        (int)prefix.size, prefix.data, shard, (int)absent.size, absent.data,
        shard);
  }
  return iree_ok_status();
}

bool loom_serve_shard_ring_is_complete(const loom_serve_shard_ring_t* ring) {
  if (!ring || !ring->shard_count) {
    return false;
  }
  const uint64_t all = ring->shard_count == 64
                           ? UINT64_MAX
                           : (UINT64_C(1) << ring->shard_count) - 1;
  return (ring->primed & all) == all;
}

void loom_serve_shard_ring_progress(const loom_serve_shard_ring_t* ring,
                                    iree_host_size_t* out_primed,
                                    iree_host_size_t* out_shard_count) {
  *out_primed = 0;
  *out_shard_count = ring ? ring->shard_count : 0;
  for (iree_host_size_t i = 0; ring && i < ring->shard_count; ++i) {
    *out_primed += (ring->primed & (UINT64_C(1) << i)) ? 1 : 0;
  }
}

iree_host_size_t loom_serve_shard_ring_shard_count(
    const loom_serve_shard_ring_t* ring) {
  return ring ? ring->shard_count : 0;
}

void loom_serve_shard_ring_set_member(loom_serve_shard_ring_t* ring,
                                      iree_host_size_t shard_index,
                                      loom_serve_shard_ring_member_t member) {
  if (!ring || shard_index >= IREE_ARRAYSIZE(ring->members)) {
    return;
  }
  iree_slim_mutex_lock(&ring->claims_mutex);
  ring->members[shard_index] = member;
  bool attached = false;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->members); ++i) {
    attached |= ring->members[i].self != NULL;
  }
  if (!attached) {
    ring->failed_shard = IREE_HOST_SIZE_MAX;
    ring->failed_code = IREE_STATUS_OK;
    loom_serve_text_ring_decisions_clear(&ring->decisions);
    memset(ring->submitted, 0, sizeof(ring->submitted));
    memset(&ring->plans, 0, sizeof(ring->plans));
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
}

static uint64_t loom_serve_shard_ring_mint(void* self) {
  loom_serve_shard_ring_t* ring = self;
  iree_slim_mutex_lock(&ring->claims_mutex);
  const uint64_t sequence = ++ring->sequence;
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return sequence;
}

static iree_status_t loom_serve_shard_ring_check(void* self,
                                                 iree_host_size_t origin,
                                                 iree_string_view_t name,
                                                 iree_string_view_t checkpoint) {
  loom_serve_shard_ring_t* ring = self;
  iree_status_t deferred = iree_ok_status();
  for (iree_host_size_t i = 0; i < ring->shard_count; ++i) {
    if (i == origin) {
      continue;
    }
    const loom_serve_shard_ring_member_t member = ring->members[i];
    if (!member.self) {
      iree_status_free(deferred);
      return iree_make_status(
          IREE_STATUS_UNAVAILABLE,
          "shard %" PRIhsz
          " of this ring is not accepting requests, so a request cannot be "
          "placed in the same row on every card",
          i);
    }
    iree_status_t status = member.check(member.self, name, checkpoint);
    if (iree_status_is_deferred(status)) {
      iree_status_free(deferred);
      deferred = status;
    } else if (!iree_status_is_ok(status)) {
      iree_status_free(deferred);
      return iree_status_annotate_f(status, "shard %" PRIhsz
                                    " cannot take this request", i);
    }
  }
  return deferred;
}

// A fan-out is all or nothing. A peer that queued a request this call then
// abandons would run a logical request no shard of record holds, and that card
// would compose a packet its peers do not - the same positional mismatch this
// whole change exists to remove. So every peer is asked first whether it can
// take the request, which includes the named checkpoint being present and its
// snapshot resident, and only then is any of them given it. A peer that cannot
// fails the call before the first one has queued anything.
static iree_status_t loom_serve_shard_ring_mirror(
    void* self, iree_host_size_t origin, uint64_t sequence,
    iree_string_view_t body, iree_string_view_t name,
    iree_string_view_t checkpoint) {
  loom_serve_shard_ring_t* ring = self;
  if (!sequence) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "a mirrored request needs a ring sequence");
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_shard_ring_check(self, origin, name, checkpoint));
  for (iree_host_size_t i = 0; i < ring->shard_count; ++i) {
    if (i == origin) {
      continue;
    }
    const loom_serve_shard_ring_member_t member = ring->members[i];
    IREE_RETURN_IF_ERROR(
        member.mirror(member.self, sequence, body, name, checkpoint),
        "mirroring request %" PRIu64 " into shard %" PRIhsz, sequence, i);
    // Pushing onto the peer's arrival queue is not enough. A shard holding no
    // work of its own is waiting on a wake rather than polling, so the owner
    // has to be told there is a turn to run - the same reason the shard that
    // completes a ring wakes every other owner in loom_serve_shard_ring_ready.
    // Without this the mirrored request sits in the peer's pending queue while
    // the accepting shard blocks in the reduce waiting for a card that never
    // ran, which is a deadlock rather than a slow start.
    if (ring->observers[i].wake) {
      ring->observers[i].wake(ring->observers[i].user_data);
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_shard_ring_open_checkpoint(
    void* self, iree_host_size_t shard_index,
    const loom_serve_text_checkpoint_request_t* request,
    loom_serve_text_checkpoint_control_t** out_control) {
  *out_control = NULL;
  loom_serve_shard_ring_t* ring = self;
  const loom_serve_shard_ring_member_t member =
      shard_index < IREE_ARRAYSIZE(ring->members)
          ? ring->members[shard_index]
          : (loom_serve_shard_ring_member_t){0};
  if (!member.self) {
    return iree_make_status(
        IREE_STATUS_UNAVAILABLE,
        "shard %" PRIhsz
        " of this ring is not accepting requests, so a checkpoint cannot be "
        "held on every card",
        shard_index);
  }
  return member.open_checkpoint(member.self, request, out_control);
}

static iree_status_t loom_serve_shard_ring_claim_row(
    void* self, uint64_t sequence, iree_host_size_t shard_index,
    iree_host_size_t candidate, iree_host_size_t row_count,
    iree_host_size_t* out_row) {
  *out_row = LOOM_SERVE_TEXT_SHARD_ROW_NONE;
  loom_serve_shard_ring_t* ring = self;
  if (!sequence || shard_index >= ring->shard_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shard %" PRIhsz
                            " cannot claim a row for request %" PRIu64,
                            shard_index, sequence);
  }
  const uint64_t bit = UINT64_C(1) << shard_index;
  iree_status_t status = iree_ok_status();
  iree_slim_mutex_lock(&ring->claims_mutex);
  iree_host_size_t free_slot = IREE_ARRAYSIZE(ring->claims);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->claims); ++i) {
    if (ring->claims[i].sequence == sequence) {
      // Established by an earlier shard. This shard adopts it even where its
      // own idle set would have offered a different row, which is exactly the
      // disagreement that made peer_reduce sum two different requests.
      ring->claims[i].holders |= bit;
      *out_row = ring->claims[i].row;
      iree_slim_mutex_unlock(&ring->claims_mutex);
      return iree_ok_status();
    }
    if (!ring->claims[i].sequence && free_slot == IREE_ARRAYSIZE(ring->claims)) {
      free_slot = i;
    }
  }
  if (candidate == LOOM_SERVE_TEXT_SHARD_ROW_NONE) {
    // This shard has no idle row to offer and no peer has established one.
    // Nothing is recorded: the request waits and asks again, so a shard under
    // row pressure never pins a row for the ring it cannot itself hold.
    iree_slim_mutex_unlock(&ring->claims_mutex);
    return iree_ok_status();
  }
  if (free_slot == IREE_ARRAYSIZE(ring->claims)) {
    status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED,
        "this ring already tracks %" PRIhsz
        " live requests; raise LOOM_SERVE_SHARD_RING_MAX_CLAIMS",
        IREE_ARRAYSIZE(ring->claims));
  } else {
    // The candidate is this shard's own idle answer, and an idle shard offers
    // the SAME row to every request it has not admitted yet. Giving that row to
    // a second live sequence puts two requests at one packet position, which is
    // the disagreement this table exists to prevent. Take the candidate only
    // when no live claim holds it, else the lowest row none holds.
    iree_host_size_t row = candidate;
    bool taken = false;
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->claims); ++i) {
      if (ring->claims[i].sequence && ring->claims[i].row == row) {
        taken = true;
        break;
      }
    }
    if (taken) {
      row = LOOM_SERVE_TEXT_SHARD_ROW_NONE;
      for (iree_host_size_t r = 0; r < row_count; ++r) {
        bool used = false;
        for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->claims); ++i) {
          if (ring->claims[i].sequence && ring->claims[i].row == r) {
            used = true;
            break;
          }
        }
        if (!used) {
          row = r;
          break;
        }
      }
    }
    if (row == LOOM_SERVE_TEXT_SHARD_ROW_NONE) {
      iree_slim_mutex_unlock(&ring->claims_mutex);
      return iree_ok_status();
    }
    ring->claims[free_slot].sequence = sequence;
    ring->claims[free_slot].row = row;
    ring->claims[free_slot].holders = bit;
    *out_row = row;
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return status;
}

static void loom_serve_shard_ring_release_row(void* self, uint64_t sequence,
                                              iree_host_size_t shard_index) {
  loom_serve_shard_ring_t* ring = self;
  if (!sequence || shard_index >= 64) {
    return;
  }
  const uint64_t bit = UINT64_C(1) << shard_index;
  iree_slim_mutex_lock(&ring->claims_mutex);
  const uint64_t all = ring->shard_count >= 64
                           ? UINT64_MAX
                           : (UINT64_C(1) << ring->shard_count) - 1;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->cancels); ++i) {
    if (ring->cancels[i].sequence == sequence) {
      ring->cancels[i].released |= bit;
      if ((ring->cancels[i].released & all) == all) {
        ring->cancels[i].sequence = 0;
      }
      break;
    }
  }
  loom_serve_text_ring_suspensions_settle(&ring->suspensions, sequence,
                                          shard_index, all);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->claims); ++i) {
    if (ring->claims[i].sequence != sequence) {
      continue;
    }
    ring->claims[i].holders &= ~bit;
    // The row is only free for reassignment once no shard computes in it. A
    // shard that finished early must not let its own LRU hand that row to the
    // next request while a peer is still generating into it.
    if (!ring->claims[i].holders) {
      ring->claims[i].sequence = 0;
      ring->claims[i].row = 0;
    }
    break;
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
}

static iree_status_t loom_serve_shard_ring_decide(
    void* self, uint64_t sequence, uint32_t step, iree_host_size_t shard_index,
    const loom_serve_text_shard_decision_t* proposal,
    loom_serve_text_shard_decision_t* out_decision) {
  loom_serve_shard_ring_t* ring = self;
  return loom_serve_text_ring_decisions_decide(&ring->decisions,
                                               ring->shard_count, sequence,
                                               step, shard_index, proposal,
                                               out_decision);
}

static bool loom_serve_shard_ring_catch_up(
    void* self, iree_host_size_t shard_index,
    const loom_serve_text_shard_sequence_t* held, iree_host_size_t held_count,
    loom_serve_text_shard_decision_t* out_decision) {
  loom_serve_shard_ring_t* ring = self;
  return loom_serve_text_ring_decisions_catch_up(
      &ring->decisions, shard_index, held, held_count, out_decision);
}

static void loom_serve_shard_ring_fail(void* self, iree_host_size_t shard_index,
                                       iree_status_code_t code) {
  loom_serve_shard_ring_t* ring = self;
  iree_slim_mutex_lock(&ring->claims_mutex);
  if (ring->failed_shard == IREE_HOST_SIZE_MAX) {
    ring->failed_shard = shard_index;
    ring->failed_code = code;
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
}

static bool loom_serve_shard_ring_failed(void* self,
                                         iree_host_size_t* out_shard_index,
                                         iree_status_code_t* out_code) {
  loom_serve_shard_ring_t* ring = self;
  iree_slim_mutex_lock(&ring->claims_mutex);
  *out_shard_index = ring->failed_shard;
  *out_code = ring->failed_code;
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return *out_shard_index != IREE_HOST_SIZE_MAX;
}

// See the placed_rows contract in shard.h.
static uint64_t loom_serve_shard_ring_placed_rows(void* self,
                                                  iree_host_size_t shard_index,
                                                  uint64_t submission,
                                                  uint64_t ready,
                                                  const uint64_t* occupants) {
  loom_serve_shard_ring_t* ring = self;
  iree_slim_mutex_lock(&ring->claims_mutex);
  const uint64_t placed = loom_serve_text_ring_plans_placed(
      &ring->plans, ring->shard_count, shard_index, submission, ready,
      occupants);
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return placed;
}

static uint64_t loom_serve_shard_ring_furthest(
    const loom_serve_shard_ring_t* ring) {
  uint64_t furthest = 0;
  for (iree_host_size_t i = 0; i < ring->shard_count && i < 64; ++i) {
    furthest = iree_max(furthest, ring->submitted[i]);
  }
  return furthest;
}

// A cancellation is planned two submissions past the furthest shard: a shard
// may already hold the next packet planned without it, and none can be further.
// A rejection is planned at submission zero, since no shard placed it.
static void loom_serve_shard_ring_record_cancel(loom_serve_shard_ring_t* ring,
                                                uint64_t sequence,
                                                bool rejected,
                                                iree_status_code_t code,
                                                iree_string_view_t message) {
  if (!sequence) {
    return;
  }
  iree_slim_mutex_lock(&ring->claims_mutex);
  iree_host_size_t slot = IREE_ARRAYSIZE(ring->cancels);
  bool found = false;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->cancels); ++i) {
    if (ring->cancels[i].sequence == sequence) {
      found = true;
      slot = i;
      if (rejected) {
        ring->cancels[i].submission = 0;
      }
      break;
    }
    if (!ring->cancels[i].sequence && slot == IREE_ARRAYSIZE(ring->cancels)) {
      slot = i;
    }
  }
  if (!found && slot != IREE_ARRAYSIZE(ring->cancels)) {
    ring->cancels[slot].sequence = sequence;
    ring->cancels[slot].submission =
        rejected ? 0 : loom_serve_shard_ring_furthest(ring) + 2;
    ring->cancels[slot].released = 0;
    ring->cancels[slot].code = IREE_STATUS_OK;
  }
  if (slot != IREE_ARRAYSIZE(ring->cancels) && code &&
      !ring->cancels[slot].code) {
    ring->cancels[slot].code = code;
    snprintf(ring->cancels[slot].message, sizeof(ring->cancels[slot].message),
             "%.*s", (int)message.size, message.data);
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
}

static void loom_serve_shard_ring_cancel(void* self, uint64_t sequence) {
  loom_serve_shard_ring_record_cancel(self, sequence, false, IREE_STATUS_OK,
                                      iree_string_view_empty());
}

static void loom_serve_shard_ring_reject(void* self, uint64_t sequence,
                                         iree_status_code_t code,
                                         iree_string_view_t message) {
  loom_serve_shard_ring_record_cancel(self, sequence, true, code, message);
}

static bool loom_serve_shard_ring_rejection(void* self, uint64_t sequence,
                                            iree_status_code_t* out_code,
                                            char* out_message) {
  loom_serve_shard_ring_t* ring = self;
  *out_code = IREE_STATUS_OK;
  out_message[0] = 0;
  if (!sequence) {
    return false;
  }
  iree_slim_mutex_lock(&ring->claims_mutex);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->cancels); ++i) {
    if (ring->cancels[i].sequence == sequence) {
      *out_code = ring->cancels[i].code;
      memcpy(out_message, ring->cancels[i].message,
             sizeof(ring->cancels[i].message));
      break;
    }
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return *out_code != IREE_STATUS_OK;
}

static bool loom_serve_shard_ring_cancelled(void* self, uint64_t sequence,
                                            uint64_t* out_submission) {
  loom_serve_shard_ring_t* ring = self;
  *out_submission = 0;
  if (!sequence) {
    return false;
  }
  bool found = false;
  iree_slim_mutex_lock(&ring->claims_mutex);
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->cancels); ++i) {
    if (ring->cancels[i].sequence == sequence) {
      *out_submission = ring->cancels[i].submission;
      found = true;
      break;
    }
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return found;
}

static bool loom_serve_shard_ring_submitted(void* self,
                                            iree_host_size_t shard_index,
                                            uint64_t count, uint64_t plan) {
  loom_serve_shard_ring_t* ring = self;
  if (shard_index >= 64) {
    return true;
  }
  iree_slim_mutex_lock(&ring->claims_mutex);
  ring->submitted[shard_index] = count;
  iree_host_size_t peer = shard_index;
  const bool agreed = loom_serve_text_ring_plans_submitted(
      &ring->plans, shard_index, count, plan, &peer);
  if (!agreed && ring->failed_shard == IREE_HOST_SIZE_MAX) {
    ring->failed_shard = shard_index;
    ring->failed_code = IREE_STATUS_DATA_LOSS;
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return agreed;
}

static void loom_serve_shard_ring_suspend(void* self, uint64_t sequence,
                                          uint64_t beneficiary,
                                          iree_host_size_t shard_index) {
  loom_serve_shard_ring_t* ring = self;
  if (!sequence) {
    return;
  }
  iree_slim_mutex_lock(&ring->claims_mutex);
  uint64_t held = 0;
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(ring->claims); ++i) {
    if (ring->claims[i].sequence == sequence) {
      held = ring->claims[i].holders;
      break;
    }
  }
  const bool recorded = loom_serve_text_ring_suspensions_suspend(
      &ring->suspensions, sequence, beneficiary,
      loom_serve_shard_ring_furthest(ring), held);
  if (!recorded && ring->failed_shard == IREE_HOST_SIZE_MAX) {
    ring->failed_shard = shard_index;
    ring->failed_code = IREE_STATUS_RESOURCE_EXHAUSTED;
  }
  iree_slim_mutex_unlock(&ring->claims_mutex);
}

static bool loom_serve_shard_ring_suspended(void* self, uint64_t sequence,
                                            iree_host_size_t shard_index,
                                            uint64_t* out_submission,
                                            uint64_t* out_beneficiary) {
  loom_serve_shard_ring_t* ring = self;
  iree_slim_mutex_lock(&ring->claims_mutex);
  const bool suspended = loom_serve_text_ring_suspensions_lookup(
      &ring->suspensions, sequence, shard_index, out_submission,
      out_beneficiary);
  iree_slim_mutex_unlock(&ring->claims_mutex);
  return suspended;
}

static void loom_serve_shard_ring_resumed(void* self, uint64_t sequence,
                                          iree_host_size_t shard_index) {
  loom_serve_shard_ring_t* ring = self;
  iree_slim_mutex_lock(&ring->claims_mutex);
  const uint64_t all = ring->shard_count >= 64
                           ? UINT64_MAX
                           : (UINT64_C(1) << ring->shard_count) - 1;
  loom_serve_text_ring_suspensions_settle(&ring->suspensions, sequence,
                                          shard_index, all);
  iree_slim_mutex_unlock(&ring->claims_mutex);
}

const struct loom_serve_text_shard_vtable_t*
loom_serve_shard_ring_text_vtable(void) {
  static const loom_serve_text_shard_vtable_t vtable = {
      .mint = loom_serve_shard_ring_mint,
      .mirror = loom_serve_shard_ring_mirror,
      .check = loom_serve_shard_ring_check,
      .open_checkpoint = loom_serve_shard_ring_open_checkpoint,
      .claim_row = loom_serve_shard_ring_claim_row,
      .release_row = loom_serve_shard_ring_release_row,
      .placed_rows = loom_serve_shard_ring_placed_rows,
      .decide = loom_serve_shard_ring_decide,
      .catch_up = loom_serve_shard_ring_catch_up,
      .fail = loom_serve_shard_ring_fail,
      .failed = loom_serve_shard_ring_failed,
      .cancel = loom_serve_shard_ring_cancel,
      .reject = loom_serve_shard_ring_reject,
      .cancelled = loom_serve_shard_ring_cancelled,
      .rejection = loom_serve_shard_ring_rejection,
      .submitted = loom_serve_shard_ring_submitted,
      .suspend = loom_serve_shard_ring_suspend,
      .suspended = loom_serve_shard_ring_suspended,
      .resumed = loom_serve_shard_ring_resumed,
  };
  return &vtable;
}

iree_status_t loom_serve_shard_ring_ready(
    loom_serve_shard_ring_t* ring, iree_host_size_t shard_index,
    loom_runtime_wake_callback_t observer) {
  if (!ring || !ring->shard_count || shard_index >= ring->shard_count) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "shard %" PRIhsz " has not qualified its ring",
                            shard_index);
  }
  const uint64_t bit = UINT64_C(1) << shard_index;
  if (ring->primed & bit) {
    return iree_make_status(IREE_STATUS_ALREADY_EXISTS,
                            "shard %" PRIhsz " already primed this ring",
                            shard_index);
  }
  ring->observers[shard_index] = observer;
  ring->primed |= bit;
  if (!loom_serve_shard_ring_is_complete(ring)) {
    return iree_ok_status();
  }
  // The shards holding publication are waiting on a wake rather than polling,
  // so the one that completes the ring schedules every other owner turn.
  for (iree_host_size_t i = 0; i < ring->shard_count; ++i) {
    if (i != shard_index && ring->observers[i].wake) {
      ring->observers[i].wake(ring->observers[i].user_data);
    }
  }
  return iree_ok_status();
}

// Borrowed inventory key of a group-owned pool, for a diagnostic that holds a
// pool and has to name what an operator authored.
static iree_string_view_t loom_serve_shard_ring_pool_name(
    loom_serve_shard_ring_t* ring, const loom_runtime_pool_t* pool) {
  const loom_runtime_pool_binding_t* bindings =
      loom_runtime_device_group_pool_bindings(ring->group);
  const iree_host_size_t count =
      loom_runtime_device_group_pool_count(ring->group);
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (loom_runtime_device_group_pool_at(ring->group, i) == pool) {
      return bindings[i].name;
    }
  }
  return IREE_SV("<unnamed>");
}

// Checks that a shard joining an already-resolved ring names the same exchange
// set the ring resolved, by looking up its own member and comparing it against
// the entry this ring will hand it. Cheap, and it turns a silently ignored
// declaration into a rejection at registration.
static iree_status_t loom_serve_shard_ring_member_agrees(
    loom_serve_shard_ring_t* ring, iree_host_size_t shard_index,
    iree_string_view_t member_key, bool dedicated) {
  const char* field = dedicated ? "ring_pool" : "pool";
  if (ring->dedicated != dedicated) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "shard %" PRIhsz
        " names its exchange set in '%s' while this ring resolved its set from "
        "'%s'; every shard of one ring has to separate its exchange regions "
        "the same way",
        shard_index, field, ring->dedicated ? "ring_pool" : "pool");
  }
  iree_string_view_t prefix = iree_string_view_empty();
  IREE_RETURN_IF_ERROR(loom_serve_shard_ring_set_prefix(shard_index, member_key,
                                                        field, &prefix));
  const loom_runtime_pool_binding_t* bindings =
      loom_runtime_device_group_pool_bindings(ring->group);
  const iree_host_size_t count =
      loom_runtime_device_group_pool_count(ring->group);
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (!iree_string_view_equal(bindings[i].name, member_key)) {
      continue;
    }
    if (loom_runtime_device_group_pool_at(ring->group, i) ==
        ring->pools[shard_index]) {
      return iree_ok_status();
    }
    break;
  }
  const iree_string_view_t resolved =
      loom_serve_shard_ring_pool_name(ring, ring->pools[shard_index]);
  return iree_make_status(
      IREE_STATUS_INVALID_ARGUMENT,
      "shard %" PRIhsz " names '%.*s' as its %s, but this ring holds shard "
      "%" PRIhsz "'s partial in '%.*s'; the set is resolved once from the "
      "first shard to register, so a second spelling would be ignored rather "
      "than honoured",
      shard_index, (int)member_key.size, member_key.data, field, shard_index,
      (int)resolved.size, resolved.data);
}

// Both payload regions this card binds: the partial it publishes, and the
// predecessor's partial it adopts and reads in place. A pool admits usage per
// queue family, and iree_hal_buffer_family_usage returns zero for a family
// outside the buffer's scope - not a reduced mask, zero - so a region reserved
// from a pool this card does not consume reaches its first dispatch as a
// buffer that allows nothing at all. That surfaces as a bind-time
// PERMISSION_DENIED on a card which has already uploaded its weights, the most
// expensive place there is to learn it.
//
// Placement and consumer membership are separate declarations and only one of
// them is about capacity. Requiring an exchange pool onto one card is what
// keeps its bytes in that card's own memory; listing every card of the ring
// among its devices is what lets a peer read them. Narrowing that list to the
// owning card reads like a tightening and is the single change that makes a
// peer load impossible, which is why it is checked here and not inferred.
//
// The pools asked are the ring's exchange set, which is the deployment's
// ring_pool when it named one. A deployment that did not keeps its storage
// owner in that role and this check is the one it has always had. A deployment
// that did is asking only of tens of megabytes, and its storage owner is never
// asked at all - that is the entire point of separating them, because the
// answer here is what forces a pool into a peer's address space in whole.
//
// Each card validates only the two pools it binds. That is not weaker than
// validating the whole set: a ring publishes only once every shard has
// qualified, and each pool is some card's own and some card's predecessor, so
// the union of the per-card checks covers every pool from every card that
// binds it. A query, not a reservation, which is what keeps it safe on the
// owner turn.
static iree_status_t loom_serve_shard_ring_qualify_regions(
    loom_serve_shard_ring_t* ring, loom_runtime_device_t* device,
    iree_host_size_t shard_index) {
  const iree_hal_queue_family_t* dispatch =
      iree_hal_queue_family(loom_runtime_device_dispatch_queue(device));
  const iree_host_size_t bound[2] = {
      shard_index, (shard_index + ring->shard_count - 1) % ring->shard_count};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(bound); ++i) {
    const iree_string_view_t name =
        loom_serve_shard_ring_pool_name(ring, ring->pools[bound[i]]);
    IREE_RETURN_IF_ERROR(
        iree_hal_pool_validate_family_usage(
            loom_runtime_pool_storage(ring->pools[bound[i]]), dispatch,
            IREE_HAL_BUFFER_USAGE_STORAGE),
        "device '%.*s' cannot bind shard %" PRIhsz
        "'s partial to a dispatch; %s '%.*s' does not admit this "
        "card's dispatch family, so that region would allow no usage at all "
        "here. An exchange pool is placed on one card by its placement, but "
        "every card in the ring has to appear among its devices",
        (int)loom_runtime_device_name(device).size,
        loom_runtime_device_name(device).data, bound[i],
        ring->dedicated ? "ring_pool" : "pool", (int)name.size, name.data);
  }
  return iree_ok_status();
}

iree_status_t loom_serve_shard_ring_qualify(loom_serve_shard_ring_t* ring,
                                            loom_runtime_device_t* device,
                                            iree_host_size_t shard_count,
                                            iree_host_size_t shard_index,
                                            iree_string_view_t pool_key,
                                            iree_string_view_t ring_key) {
  if (!ring) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "this application hosts no tensor-parallel ring");
  }
  if (!ring->flags) {
    return iree_make_status(IREE_STATUS_UNAVAILABLE,
                            "no card here offers an exchange lane, so a ring "
                            "of %" PRIhsz " cards cannot be ordered",
                            shard_count);
  }
  if (shard_count < 2 || shard_count > LOOM_RUNTIME_POOL_MAX_FLAG_SLOT_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "a ring of %" PRIhsz " cards has no flag slots",
                            shard_count);
  }
  if (shard_index >= shard_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "shard %" PRIhsz " is outside a ring of %" PRIhsz
                            " cards",
                            shard_index, shard_count);
  }
  // The ordering word is published and observed by this card's own dispatches,
  // so its storage has to admit that card's dispatch family for binding. The
  // pool qualified exactly one family per member when it was created; this asks
  // whether that family is the one models dispatch on here. A query, not a
  // reservation, which is what makes it safe on the owner turn.
  IREE_RETURN_IF_ERROR(
      iree_hal_pool_validate_family_usage(
          loom_runtime_pool_storage(ring->flags),
          iree_hal_queue_family(loom_runtime_device_dispatch_queue(device)),
          IREE_HAL_BUFFER_USAGE_STORAGE),
      "device '%.*s' cannot bind cross-device ordering storage to a dispatch; "
      "its exchange lane is not the family its models dispatch on",
      (int)loom_runtime_device_name(device).size,
      loom_runtime_device_name(device).data);
  // One key names the exchange set. A deployment that separated its exchange
  // regions from its bulk names them in ring_pool; one that did not keeps them
  // in its storage owner, and every path below is then the path it took before
  // the field existed.
  const bool dedicated = ring_key.size != 0;
  const iree_string_view_t exchange_key = dedicated ? ring_key : pool_key;
  iree_slim_mutex_lock(&ring->mutex);
  iree_status_t status = iree_ok_status();
  if (ring->shard_count && ring->shard_count != shard_count) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "a ring of %" PRIhsz
                              " cards already hosts one of %" PRIhsz,
                              shard_count, ring->shard_count);
  } else if (!ring->shard_count) {
    status = loom_serve_shard_ring_resolve_pools(ring, shard_count, shard_index,
                                                 exchange_key, dedicated);
    if (iree_status_is_ok(status)) {
      ring->shard_count = shard_count;
    }
  } else {
    // The set belongs to the ring, resolved once from whichever shard
    // registered first, so a later shard that names a different one would have
    // its own declaration silently ignored and bind the first shard's regions
    // instead. Shards of a ring are independent deployments and nothing else
    // compares their exchange keys, so the disagreement is caught here.
    status = loom_serve_shard_ring_member_agrees(ring, shard_index,
                                                 exchange_key, dedicated);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_shard_ring_qualify_regions(ring, device, shard_index);
  }
  iree_slim_mutex_unlock(&ring->mutex);
  return status;
}

iree_status_t loom_serve_shard_ring_regions(loom_serve_shard_ring_t* ring,
                                            iree_host_size_t shard_index,
                                            iree_device_size_t extent,
                                            iree_device_size_t alignment,
                                            iree_hal_buffer_t** out_published,
                                            iree_hal_buffer_t** out_consumed,
                                            iree_hal_buffer_t** out_flags) {
  *out_published = NULL;
  *out_consumed = NULL;
  *out_flags = NULL;
  if (!ring || !extent || !alignment) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "a ring root needs a ring, a positive extent and "
                            "a positive alignment");
  }
  iree_slim_mutex_lock(&ring->mutex);
  iree_status_t status = iree_ok_status();
  if (!ring->shard_count || shard_index >= ring->shard_count) {
    status = iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                              "shard %" PRIhsz " has not qualified its ring",
                              shard_index);
  } else if (ring->extent && ring->extent != extent) {
    status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "shard %" PRIhsz " declares a %" PRIdsz
                              "-byte ring root; its ring moves %" PRIdsz,
                              shard_index, extent, ring->extent);
  }
  // Reserved under the lock, on a preparation worker. A device-pool
  // reservation submits a materialize transaction that needs device progress,
  // so this must never run on the serialized owner turn AT ANY TIMEOUT: the
  // owner is the thread that would have had to make that progress, and
  // pool.h's timeout bounds the capacity wait and the death-frontier wait, not
  // the materialize. Shortening it is the fix a reader reaches for and it does
  // not work. Holding the lock across the reservation keeps two shards from
  // both reserving the same index; it is a cold path taken once per shard.
  if (iree_status_is_ok(status)) {
    ring->extent = extent;
    if (!ring->slots) {
      status = iree_hal_pool_allocate_buffer(
          loom_runtime_pool_storage(ring->flags),
          loom_runtime_pool_flag_reservation(ring->shard_count),
          iree_immediate_timeout(), &ring->slots);
      if (!iree_status_is_ok(status)) {
        status = iree_status_annotate_f(
            status, "reserving %" PRIhsz " ordering slots for this ring",
            ring->shard_count);
      }
    }
  }
  // This shard's own region and its predecessor's, both from the exchange set
  // qualification resolved - the deployment's ring_pool when it named one, so
  // these tens of megabytes are the only peer-visible storage a ring needs.
  // Reserving both here is what removes the dependency between shards; the
  // ring direction is fixed by the model program's handshake and mirrored here
  // only to decide which of the two a shard adopts.
  const iree_host_size_t previous =
      ring->shard_count
          ? (shard_index + ring->shard_count - 1) % ring->shard_count
          : 0;
  const iree_host_size_t needed[2] = {shard_index, previous};
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(needed) && iree_status_is_ok(status); ++i) {
    if (ring->regions[needed[i]]) {
      continue;
    }
    status = iree_hal_pool_allocate_buffer(
        loom_runtime_pool_storage(ring->pools[needed[i]]),
        iree_hal_make_pool_reservation_request(extent, alignment),
        iree_immediate_timeout(), &ring->regions[needed[i]]);
    if (!iree_status_is_ok(status)) {
      status = iree_status_annotate_f(
          status,
          "reserving shard %" PRIhsz "'s published partial of %" PRIdsz
          " bytes; raise this pool's memory_bytes if its budget is exhausted",
          needed[i], extent);
    }
  }
  if (iree_status_is_ok(status)) {
    *out_published = ring->regions[shard_index];
    *out_consumed = ring->regions[previous];
    *out_flags = ring->slots;
  }
  iree_slim_mutex_unlock(&ring->mutex);
  return status;
}

static iree_status_t loom_serve_text_registration_prepare(
    void* self, loom_serve_registration_prepare_flags_t flags,
    bool* out_complete, loom_serve_service_t* out_service,
    loom_runtime_compilation_report_t* out_report) {
  loom_serve_text_registration_t* registration = self;
  loom_serve_text_load_flags_t load_flags = 0;
  if (iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)) {
    load_flags |= LOOM_SERVE_TEXT_LOAD_FLAG_CANCEL;
  }
  if (iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_DEMAND)) {
    load_flags |= LOOM_SERVE_TEXT_LOAD_FLAG_DEMAND;
  }
  const loom_serve_model_configuration_t* configuration =
      registration->configuration;
  const bool sharded = configuration->shard_count > 1;
  iree_status_t status = iree_ok_status();
  if (registration->load) {
    status = loom_serve_text_load_advance(registration->load, load_flags,
                                          out_complete);
    if (!*out_complete) {
      return status;
    }
    *out_report = *loom_serve_text_load_report(registration->load);
    registration->model = loom_serve_text_load_take_model(registration->load);
    loom_serve_text_load_free(registration->load);
    registration->load = NULL;
    // This shard's roots exist and its slots are filled, so it can take part
    // in the handshake; whether the ring may run is a property of every shard.
    if (iree_status_is_ok(status) && sharded) {
      status = loom_serve_shard_ring_ready(registration->options->shard_ring,
                                           configuration->shard_index,
                                           registration->observer);
    }
  }
  // A ring publishes all at once or not at all. Removal still completes, so a
  // held shard retires with the rest rather than pinning the registry open.
  if (iree_status_is_ok(status) && sharded &&
      !loom_serve_shard_ring_is_complete(registration->options->shard_ring)) {
    if (!iree_any_bit_set(flags, LOOM_SERVE_REGISTRATION_PREPARE_FLAG_CANCEL)) {
      *out_complete = false;
      return iree_ok_status();
    }
    status = iree_make_status(IREE_STATUS_CANCELLED,
                              "shard %" PRIhsz
                              " was removed before its ring completed",
                              configuration->shard_index);
  }
  *out_complete = true;
  if (iree_status_is_ok(status)) {
    const loom_serve_text_configuration_t* text = &configuration->text;
    const loom_serve_text_cache_selection_t cache =
        loom_serve_text_model_cache_selection(registration->model);
    const loom_serve_text_service_options_t options = {
        .name = configuration->name,
        .image = registration->image,
        .row_count = text->rows,
        .max_sessions = text->max_sessions,
        .variant_capacity = configuration->variant_capacity,
        .chunk_size = text->prefill_capacity,
        .default_max_tokens = text->max_tokens,
        .pending_capacity = configuration->pending_requests,
        .session_cache_capacity = cache.session_capacity,
        .prefix_cache_capacity = cache.prefix_capacity,
        .admission_overtakes = text->admission_overtakes,
        .heartbeat_interval = registration->options->heartbeat_interval,
        .schedule_mode = LOOM_SERVICE_TEXT_SCHEDULE_PACKED,
        .packing_mode = LOOM_SERVICE_TEXT_PACKING_MIXED,
        .continuation_epochs = text->continuation_epochs,
        // A ring publishes all at once, so by the time this runs every shard
        // has primed and the ring's size is settled. An unsharded deployment
        // leaves this zeroed and every sharded path inert.
        .shard =
            sharded
                ? (loom_serve_text_shard_t){
                      .self = registration->options->shard_ring,
                      .vtable = loom_serve_shard_ring_text_vtable(),
                      .index = configuration->shard_index,
                      .count = configuration->shard_count,
                  }
                : (loom_serve_text_shard_t){0}};
    status = loom_serve_text_service_allocate(
        registration->model, &options, registration->stream,
        registration->host_allocator, &registration->service);
  }
  if (iree_status_is_ok(status) && sharded) {
    // A ring publishes all at once, so by the time any shard's service accepts
    // a request every sibling's hook is installed. Publishing here rather than
    // at creation is what makes that true.
    loom_serve_shard_ring_set_member(
        registration->options->shard_ring, configuration->shard_index,
        (loom_serve_shard_ring_member_t){
            .self = registration->service,
            .mirror = loom_serve_text_registration_mirror,
            .check = loom_serve_text_registration_check,
            .open_checkpoint = loom_serve_text_registration_open_checkpoint});
  }
  if (iree_status_is_ok(status)) {
    *out_service = loom_serve_text_service_interface(registration->service);
  }
  return status;
}

static iree_status_t loom_serve_text_registration_retire(void* self,
                                                         bool* out_complete) {
  loom_serve_text_registration_t* registration = self;
  *out_complete = true;
  // Detach before the free so a sibling's fan-out cannot reach a dead service.
  // A ring retires as a unit, but the shards retire in some order and the
  // first one gone must not be reachable.
  if (registration->configuration->shard_count > 1) {
    loom_serve_shard_ring_set_member(
        registration->options->shard_ring,
        registration->configuration->shard_index,
        (loom_serve_shard_ring_member_t){0});
  }
  loom_serve_text_service_free(registration->service, IREE_STATUS_OK);
  registration->service = NULL;
  // Join one retirement domain before arming the other so a terminal cleanup
  // error leaves no outstanding callback on the retained registration.
  IREE_RETURN_IF_ERROR(
      loom_service_finite_component_retire(registration->image, out_complete));
  if (!*out_complete) {
    return iree_ok_status();
  }
  loom_service_finite_component_free(registration->image);
  registration->image = NULL;
  if (registration->model && !registration->retiring) {
    loom_serve_text_model_retire(registration->model,
                                 registration->observer.wake,
                                 registration->observer.user_data);
    registration->retiring = true;
  }
  if (!loom_serve_text_model_is_retired(registration->model)) {
    *out_complete = false;
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(loom_serve_text_model_free_retired(registration->model));
  registration->model = NULL;
  return iree_ok_status();
}

static void loom_serve_text_registration_destroy(void* self) {
  loom_serve_text_registration_t* registration = self;
  iree_allocator_free(registration->host_allocator, registration);
}

static loom_serve_registration_parameters_t
loom_serve_text_registration_parameters(
    void* self, loom_serve_model_component_t component) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    static const char* const phases[] = {"declared", "preparing", "ready",
                                         "failed",   "releasing", "retired"};
    loom_serve_registration_parameters_t state = {
        .phase =
            phases[loom_service_finite_component_phase(registration->image)],
        .deactivatable = true,
        .status = loom_service_finite_component_status(registration->image),
        .compilation =
            loom_service_finite_component_report(registration->image),
        .preparation_duration_ns =
            loom_service_finite_component_preparation_duration_ns(
                registration->image)};
    state.prepared = loom_service_finite_component_parameters(
        registration->image, &state.parameters);
    return state;
  }
  return loom_serve_registration_prepared_parameters(
      loom_runtime_residency_snapshot(
          loom_serve_text_model_residency(registration->model)));
}

static void loom_serve_text_registration_set_pinned(
    void* self, loom_serve_model_component_t component, bool pinned) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    loom_service_finite_component_set_pinned(registration->image, pinned);
  } else {
    loom_runtime_residency_set_pinned(
        loom_serve_text_model_residency(registration->model), pinned);
  }
}

static iree_status_t loom_serve_text_registration_deactivate(
    void* self, loom_serve_model_component_t component, bool* out_complete) {
  loom_serve_text_registration_t* registration = self;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE) {
    *out_complete = false;
    if (loom_service_finite_component_is_pending(registration->image)) {
      return iree_ok_status();
    }
    loom_serve_text_service_release_projector(registration->service);
    return loom_service_finite_component_trim(registration->image,
                                              out_complete);
  }
  return loom_serve_text_model_deactivate(registration->model, out_complete);
}

static iree_status_t loom_serve_text_registration_activate(
    void* self, loom_serve_model_component_t component,
    loom_runtime_activation_flags_t flags,
    loom_runtime_activation_phase_t* out_phase,
    iree_status_t* out_component_status) {
  loom_serve_text_registration_t* registration = self;
  *out_component_status = iree_ok_status();
  *out_phase = LOOM_RUNTIME_ACTIVATION_COMPLETE;
  loom_runtime_residency_t* residency = NULL;
  if (component == LOOM_SERVE_MODEL_COMPONENT_IMAGE &&
      !registration->activation) {
    if (iree_any_bit_set(flags, LOOM_RUNTIME_ACTIVATION_FLAG_CANCEL)) {
      return iree_ok_status();
    }
    loom_service_finite_model_t* model = NULL;
    *out_component_status =
        loom_service_finite_component_prepare(registration->image, &model);
    if (!iree_status_is_ok(*out_component_status)) {
      return iree_ok_status();
    }
    if (!model) {
      *out_phase = LOOM_RUNTIME_ACTIVATION_WAITING;
      return iree_ok_status();
    }
    residency = loom_service_finite_model_residency(model);
  } else if (component == LOOM_SERVE_MODEL_COMPONENT_PRIMARY) {
    residency = loom_serve_text_model_residency(registration->model);
  }
  // An accepted image activation already owns its residency borrow. Joining
  // cancellation must not reenter component preparation during removal.
  return loom_runtime_activation_poll(
      &registration->activation, residency,
      loom_runtime_host_proactor_pool(
          loom_runtime_device_host(registration->device)),
      registration->observer.wake, registration->observer.user_data, flags,
      registration->host_allocator, out_phase);
}

static iree_status_t loom_serve_text_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  const loom_serve_model_registration_options_t* options = self;
  const loom_serve_text_configuration_t* text = &configuration->text;
  loom_runtime_pool_t* pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->pool_index);
  loom_runtime_pool_t* state_pool = loom_runtime_device_group_pool_at(
      options->device_group, configuration->state_pool_index);
  const uint64_t state_bytes = loom_runtime_pool_region_bytes(state_pool);
  if (loom_runtime_pool_memory(state_pool) || !state_bytes) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "state_pool '%.*s' must use \"pool_backing\":\"fixed\" and set "
        "memory_bytes, the size of the K/V region committed at load",
        (int)configuration->state_pool.size, configuration->state_pool.data);
  }
  uint64_t host_memory_bytes = 0;
  if (text->spill_directory.size && !text->spill_ram_bytes_set) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_host_memory_query(&host_memory_bytes),
        "unable to size the RAM tier; set 'spill_ram_bytes' explicitly");
  }
  uint64_t identity = 0;
  if (text->spill_directory.size) {
    const iree_string_view_t reference = configuration->sources.reference.path;
    iree_string_view_t root = configuration->sources.base_directory;
    if (reference.size) {
      const iree_host_size_t slash = iree_string_view_find_last_of(
          reference, IREE_SV("/"), IREE_STRING_VIEW_NPOS);
      root = slash == IREE_STRING_VIEW_NPOS
                 ? IREE_SV(".")
                 : iree_string_view_substr(reference, 0, slash);
    }
    if (root.size) {
      IREE_RETURN_IF_ERROR(loom_runtime_spill_identity_of_tree(root, &identity),
                           "naming the files parked K/V belongs to");
    }
    identity ^= (uint64_t)configuration->shard_count << 32 |
                (uint64_t)configuration->shard_index;
  }
  loom_runtime_snapshot_store_options_t spill;
  IREE_RETURN_IF_ERROR(loom_serve_text_configuration_resolve_spill(
      text, configuration->name, configuration->shard_index, host_memory_bytes,
      identity, &spill));
  loom_serve_text_registration_t* registration = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, sizeof(*registration), (void**)&registration));
  registration->host_allocator = host_allocator;
  registration->options = options;
  registration->device = loom_runtime_device_group_at(
      options->device_group, configuration->device_index);
  registration->configuration = configuration;
  registration->observer = observer;
  registration->stream = stream;
  // Ordering storage is qualified against this card, and the ring's slots
  // reserved, before any model state exists: a ring this host cannot observe
  // from a dispatch fails here rather than at the first binding of a flag
  // word, and never on one card of a ring and not another.
  const bool sharded = configuration->shard_count > 1;
  if (sharded) {
    iree_status_t qualified = loom_serve_shard_ring_qualify(
        options->shard_ring, registration->device, configuration->shard_count,
        configuration->shard_index, configuration->pool,
        configuration->ring_pool);
    if (!iree_status_is_ok(qualified)) {
      iree_allocator_free(host_allocator, registration);
      return qualified;
    }
  }
  const loom_serve_text_options_t model_options = {
      .mode = configuration->kind == LOOM_SERVICE_KIND_SEQUENCE
                  ? LOOM_SERVE_TEXT_MODE_ENCODE
                  : LOOM_SERVE_TEXT_MODE_GENERATE,
      .sources = configuration->sources,
      .prefill_capacity = text->prefill_capacity,
      .context_capacity = text->context_capacity,
      .state_pool = state_pool,
      .state_bytes = state_bytes,
      .span_capacity = text->max_sessions ? iree_min(text->max_sessions,
                                                     text->prefill_capacity)
                                          : text->prefill_capacity,
      .draft_depth = text->draft_depth,
      .kernel_sanitizer = {.type = LOOMC_STRUCTURE_TYPE_SANITIZER_OPTIONS,
                           .structure_size = sizeof(loomc_sanitizer_options_t)},
      .weights_path = text->weights,
      .tokenizer_path = text->tokenizer,
      .nonspecial_tokens = text->nonspecial_tokens,
      .row_count = text->rows,
      .checkpoint_capacity = text->checkpoint_capacity,
      .shards = configuration->shard_count,
      .shard = configuration->shard_index,
      .shard_regions =
          sharded ? loom_serve_text_registration_shard_regions : NULL,
      .shard_user_data = registration,
      .spill = spill,
      .cache = {.target_bytes =
                    text->cache_target_bytes == IREE_HOST_SIZE_MAX
                        ? loom_serve_text_cache_default_target(state_bytes)
                        : text->cache_target_bytes,
                .session_capacity = text->session_cache_capacity,
                .prefix_capacity = text->prefix_cache_capacity},
      .options = configuration->options};
  iree_status_t status = iree_ok_status();
  if (text->image.contract || text->image.prepare.size) {
    loom_service_finite_model_options_t image_options = {
        .sources = configuration->sources,
        .asset_directory = text->image.assets,
        .options = text->image.options,
        .specialization_cache = text->image.specialization_cache};
    image_options.sources.component = text->image.contract;
    image_options.sources.prepare = text->image.prepare;
    image_options.sources.control = text->image.control;
    status = loom_service_finite_component_allocate(
        registration->device, pool, &image_options, observer, host_allocator,
        &registration->image);
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_text_load_allocate(
        registration->device, pool, &model_options, observer.wake,
        observer.user_data, host_allocator, &registration->load);
  }
  if (iree_status_is_ok(status)) {
    *out_registration = (loom_serve_registration_t){
        .self = registration,
        .prepare = loom_serve_text_registration_prepare,
        .waiting = loom_serve_text_registration_waiting,
        .retire = loom_serve_text_registration_retire,
        .parameters = loom_serve_text_registration_parameters,
        .set_pinned = loom_serve_text_registration_set_pinned,
        .activate = loom_serve_text_registration_activate,
        .deactivate = loom_serve_text_registration_deactivate,
        .destroy = loom_serve_text_registration_destroy};
  } else {
    loom_service_finite_component_free(registration->image);
    iree_allocator_free(host_allocator, registration);
  }
  return status;
}

static iree_status_t loom_serve_model_registration_create(
    void* self, const loom_serve_model_configuration_t* configuration,
    loom_runtime_wake_callback_t observer,
    loom_runtime_telemetry_stream_t* stream, iree_allocator_t host_allocator,
    loom_serve_registration_t* out_registration) {
  static iree_status_t (*const create[])(
      void*, const loom_serve_model_configuration_t*,
      loom_runtime_wake_callback_t, loom_runtime_telemetry_stream_t*,
      iree_allocator_t, loom_serve_registration_t*) = {
      [LOOM_SERVICE_KIND_TEXT] = loom_serve_text_registration_create,
      [LOOM_SERVICE_KIND_SEQUENCE] = loom_serve_text_registration_create,
      [LOOM_SERVICE_KIND_IMAGE] = loom_serve_image_registration_create,
      [LOOM_SERVICE_KIND_EMBEDDING] = loom_serve_finite_registration_create,
      [LOOM_SERVICE_KIND_DECISION] = loom_serve_finite_registration_create,
      [LOOM_SERVICE_KIND_SPEECH] = loom_serve_speech_registration_create,
      [LOOM_SERVICE_KIND_RECOGNITION] =
          loom_serve_recognition_registration_create,
      [LOOM_SERVICE_KIND_ACTIVITY] = loom_serve_recognition_registration_create,
  };
  return create[configuration->kind](self, configuration, observer, stream,
                                     host_allocator, out_registration);
}

static iree_status_t loom_serve_model_registration_query_status(void* self) {
  const loom_serve_model_registration_options_t* options = self;
  const iree_host_size_t pool_count =
      loom_runtime_device_group_pool_count(options->device_group);
  for (iree_host_size_t i = 0; i < pool_count; ++i) {
    loom_runtime_memory_pool_t* pool = loom_runtime_pool_memory(
        loom_runtime_device_group_pool_at(options->device_group, i));
    if (pool) {
      IREE_RETURN_IF_ERROR(loom_runtime_memory_pool_query_status(pool));
    }
  }
  return iree_ok_status();
}

loom_serve_registration_factory_t loom_serve_model_registration_factory(
    const loom_serve_model_registration_options_t* options) {
  return (loom_serve_registration_factory_t){
      .self = (void*)options,
      .kinds =
          (1u << LOOM_SERVICE_KIND_EMBEDDING) |
          (1u << LOOM_SERVICE_KIND_DECISION) | (1u << LOOM_SERVICE_KIND_IMAGE) |
          (1u << LOOM_SERVICE_KIND_SPEECH) |
          (1u << LOOM_SERVICE_KIND_RECOGNITION) |
          (1u << LOOM_SERVICE_KIND_ACTIVITY) |
          (1u << LOOM_SERVICE_KIND_SEQUENCE) | (1u << LOOM_SERVICE_KIND_TEXT),
      .device_names = loom_runtime_device_group_names(options->device_group),
      .pool_count = loom_runtime_device_group_pool_count(options->device_group),
      .pools = loom_runtime_device_group_pool_bindings(options->device_group),
      .resolution_sink =
          loom_runtime_host_compiler_sink(loom_runtime_device_host(
              loom_runtime_device_group_at(options->device_group, 0))),
      .create = loom_serve_model_registration_create,
      .query_status = loom_serve_model_registration_query_status};
}
