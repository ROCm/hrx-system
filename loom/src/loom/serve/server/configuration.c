// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/serve/server/configuration.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(IREE_PLATFORM_WINDOWS)
#include <windows.h>
#else
#include <unistd.h>
#endif  // IREE_PLATFORM_WINDOWS

#include "iree/base/internal/json.h"
#include "iree/base/internal/path.h"
#include "iree/base/internal/unicode.h"
#include "iree/io/file_contents.h"
#include "loom/runtime/storage/spill_file.h"
#include "loom/serve/service/text/cache_policy.h"
#include "loom/service/kind.h"
#include "loom/service/text/schedule.h"
#include "loom/util/json.h"
#include "loom/util/stream.h"

typedef struct loom_serve_model_configuration_field_t {
  // Literal model key; escaped keys are rejected.
  const char* name;
  // Required JSON type for this field.
  iree_json_value_type_t type;
  // Raw borrowed JSON value, with null data marking an absent field.
  iree_string_view_t value;
  // Allowed model kinds as bit positions, or zero for common fields.
  uint32_t kinds;
} loom_serve_model_configuration_field_t;

typedef struct loom_serve_model_configuration_fields_t {
  // Number of mutable declared fields.
  iree_host_size_t count;
  // Borrowed field destinations for this object.
  loom_serve_model_configuration_field_t* values;
} loom_serve_model_configuration_fields_t;

static iree_status_t loom_serve_model_configuration_field_visit(
    void* self, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_model_configuration_fields_t* fields = self;
  for (iree_host_size_t i = 0; i < fields->count; ++i) {
    loom_serve_model_configuration_field_t* field = &fields->values[i];
    if (!iree_string_view_equal(key, iree_make_cstring_view(field->name))) {
      continue;
    }
    if (field->value.data || field->type != type) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "duplicate or wrongly typed model field '%s'",
                              field->name);
    }
    field->value = value;
    return iree_ok_status();
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "unknown model field '%.*s'", (int)key.size,
                          key.data);
}

static iree_status_t loom_serve_model_configuration_string(
    const loom_serve_model_configuration_field_t* field,
    iree_allocator_t host_allocator, iree_string_view_t* out_value) {
  if (!field->value.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model requires nonempty '%s'", field->name);
  }
  char* data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(
      host_allocator, field->value.size + 1, (void**)&data));
  iree_host_size_t length = 0;
  iree_status_t status =
      iree_json_unescape_string(field->value, field->value.size, data, &length);
  const iree_string_view_t value = iree_make_string_view(data, length);
  if (iree_status_is_ok(status) &&
      (!length || !iree_unicode_utf8_validate(value) ||
       memchr(data, 0, length))) {
    status =
        iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                         "model strings must be nonempty UTF-8 without NUL");
  }
  if (iree_status_is_ok(status)) {
    data[length] = 0;
    *out_value = value;
  } else {
    iree_allocator_free(host_allocator, data);
  }
  return status;
}

static iree_status_t loom_serve_model_configuration_size(
    const loom_serve_model_configuration_field_t* field, uint64_t minimum,
    uint64_t maximum, iree_host_size_t* value) {
  if (!field->value.data) {
    return iree_ok_status();
  }
  uint64_t number = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(field->value, &number));
  if (number < minimum || number > maximum) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model field '%s' must be in [%" PRIu64 ", %" PRIu64
                            "]",
                            field->name, minimum, maximum);
  }
  *value = (iree_host_size_t)number;
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_duration_ms(
    const loom_serve_model_configuration_field_t* field,
    iree_duration_t* value) {
  if (!field->value.data) {
    return iree_ok_status();
  }
  uint64_t milliseconds = 0;
  IREE_RETURN_IF_ERROR(iree_json_parse_uint64(field->value, &milliseconds));
  const uint64_t maximum =
      (uint64_t)(IREE_TIME_INFINITE_FUTURE - 1) / 1000000ull;
  if (milliseconds > maximum) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model field '%s' must be in [0, %" PRIu64 "]",
                            field->name, maximum);
  }
  *value = iree_make_duration_ms((int64_t)milliseconds);
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_validate_name(
    iree_string_view_t name) {
  for (iree_host_size_t i = 0; i < name.size; ++i) {
    const uint8_t c = (uint8_t)name.data[i];
    if (c < 0x21 || c > 0x7e) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "model names must fit a visible ASCII HTTP header selector; "
          "use a deployment document to supply a routing alias");
    }
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_options(
    const loom_serve_model_configuration_field_t* field,
    iree_allocator_t host_allocator, iree_string_view_t* out_value) {
  const iree_string_view_t value =
      field->value.data ? field->value : IREE_SV("{}");
  char* data = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_clone(
      host_allocator, iree_make_const_byte_span(value.data, value.size),
      (void**)&data));
  *out_value = iree_make_string_view(data, value.size);
  return iree_ok_status();
}

// Members the deployment authored in its options object, counted so a shard
// identity can be prepended without emitting an empty or doubled separator.
typedef struct loom_serve_model_configuration_options_scan_t {
  // Authored members, independent of their types.
  iree_host_size_t count;
} loom_serve_model_configuration_options_scan_t;

// Options members the service owns. A deployment that authors one of them would
// hand prepare two spellings of the same fact.
//
// Every member synthesized here has to be tolerated by EVERY consumer of the
// options object, not only by the prepare program that the identity is for.
// The object is also the chat policy's sampling defaults, so a source whose
// request-defaults entry validates members one by one rejects an injected
// member as an invalid sampling option - a failure that reads as a sampling
// bug rather than a missing tolerance. Adding a member here therefore means
// checking the model package's prepare parser and its chat policy together.
static const char* const loom_serve_model_configuration_shard_keys[] = {
    "loom.shards", "loom.shard", "loom.sampling_decomposable"};

static iree_status_t loom_serve_model_configuration_options_member(
    void* self, iree_string_view_t key, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_model_configuration_options_scan_t* scan = self;
  for (iree_host_size_t i = 0;
       i < IREE_ARRAYSIZE(loom_serve_model_configuration_shard_keys); ++i) {
    if (iree_string_view_equal(
            key, iree_make_cstring_view(
                     loom_serve_model_configuration_shard_keys[i]))) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "model options cannot author the service-owned shard key '%s'",
          loom_serve_model_configuration_shard_keys[i]);
    }
  }
  ++scan->count;
  return iree_ok_status();
}

// Resolves the deployment's tensor-parallel identity and publishes it to the
// source prepare program as two reserved members of its options object. The
// service has no other channel into prepare: prepare calls the config imports,
// so the identity has to arrive as an ordinary bootstrap input the program can
// forward to its own stages. A whole-model deployment declares no shards and
// keeps its authored options byte for byte, so single-card deployments reach
// prepare exactly as before.
static iree_status_t loom_serve_model_configuration_shards(
    const loom_serve_model_configuration_field_t* shards,
    const loom_serve_model_configuration_field_t* shard,
    const loom_serve_model_configuration_field_t* decomposable,
    iree_allocator_t host_allocator, loom_serve_model_configuration_t* model) {
  if (shard->value.data && !shards->value.data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model field 'shard' requires 'shards'");
  }
  if (decomposable->value.data && !shards->value.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model field 'sampling_decomposable' requires 'shards'");
  }
  // Spelled as the integer the reserved member itself carries, because a field
  // here accepts one JSON type and the wire form is 0 or 1.
  iree_host_size_t asserted = 0;
  IREE_RETURN_IF_ERROR(
      loom_serve_model_configuration_size(decomposable, 0, 1, &asserted));
  model->sampling_decomposable = asserted != 0;
  // The ceiling is the storage-set bound a shard ring is addressed through, not
  // a list of counts this service implements; an unimplemented count is
  // diagnosed by the model program that receives it.
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      shards, 1, LOOM_RUNTIME_POOL_MAX_SHARD_COUNT, &model->shard_count));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      shard, 0, model->shard_count ? model->shard_count - 1 : 0,
      &model->shard_index));
  // Every deployment is scanned, sharded or not, and before the whole-model
  // return below. The reserved keys are refused on the strength of the service
  // owning them rather than on this deployment having declared a ring: a
  // deployment that omits 'shards' and authors 'loom.shards' in its options
  // instead reaches the model program with a shard count the service never
  // qualified a ring for, so the program enables its reduce points while no
  // ordering words exist and no partial regions were reserved. Its first
  // dispatch then waits on a counter nothing advances - registration reports
  // ready, every request hangs, and nothing on either side reports an error.
  // Scanning only sharded deployments left exactly that spelling open.
  iree_string_view_t options = model->options;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&options, &object));
  loom_serve_model_configuration_options_scan_t scan = {0};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_model_configuration_options_member, &scan));
  // A whole-model deployment keeps its authored options byte for byte: the
  // scan above reads them and the rewrite below is what it never reaches.
  if (model->shard_count < 2) {
    return iree_ok_status();
  }
  // Omission is not an abbreviation of zero, it is the whole safety property:
  // a vocabulary-sliced head is only correct for sampling whose result survives
  // the split. Greedy, top_k == 1, and plain top_k 0 / top_p 1 survive it,
  // because the sampler's per-block maxima and exponential race are
  // associative, so an argmax over the union equals the maximum of the
  // per-shard argmaxes. top_p < 1 and top_k > 1 do not, because those rows
  // sample over the global distribution and a card holding one slice of the
  // vocabulary would answer from the wrong support. Getting this wrong costs
  // wrong tokens rather than throughput, so the member is published only when
  // a deployment explicitly asserts it.
  char identity[160];
  const int length = snprintf(
      identity, sizeof(identity),
      "{\"loom.shards\":%" PRIhsz ",\"loom.shard\":%" PRIhsz "%s%s",
      model->shard_count, model->shard_index,
      model->sampling_decomposable ? ",\"loom.sampling_decomposable\":1" : "",
      scan.count ? "," : "");
  if (length < 0 || (size_t)length >= sizeof(identity)) {
    return iree_make_status(IREE_STATUS_INTERNAL,
                            "shard identity does not fit %zu bytes",
                            sizeof(identity));
  }
  // The consumed span begins at the opening brace and ends after the closing
  // one, so the authored members are everything between them.
  const iree_string_view_t members =
      iree_make_string_view(object.data + 1, object.size - 2);
  const iree_host_size_t size = (iree_host_size_t)length + members.size + 1;
  char* data = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(host_allocator, size + 1, (void**)&data));
  memcpy(data, identity, (size_t)length);
  memcpy(data + length, members.data, members.size);
  data[size - 1] = '}';
  data[size] = 0;
  iree_allocator_free(host_allocator, (void*)model->options.data);
  model->options = iree_make_string_view(data, size);
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_specialization_cache(
    iree_string_view_t value, loom_runtime_variant_cache_options_t* cache) {
  *cache = (loom_runtime_variant_cache_options_t){
      .capacity = 16, .max_bytes = 16 * 1024 * 1024};
  if (!value.data) {
    return iree_ok_status();
  }
  loom_serve_model_configuration_field_t fields[] = {
      {"capacity", IREE_JSON_VALUE_TYPE_NUMBER},
      {"max_bytes", IREE_JSON_VALUE_TYPE_NUMBER}};
  loom_serve_model_configuration_fields_t context = {IREE_ARRAYSIZE(fields),
                                                     fields};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, loom_serve_model_configuration_field_visit, &context));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[0], 0, INT32_MAX, &cache->capacity));
  return loom_serve_model_configuration_size(&fields[1], 0, IREE_HOST_SIZE_MAX,
                                             &cache->max_bytes);
}

static iree_status_t loom_serve_model_configuration_component(
    iree_string_view_t value, bool card, const loom_model_component_t* contract,
    loom_serve_finite_component_configuration_t* component,
    iree_allocator_t host_allocator) {
  loom_serve_model_configuration_field_t fields[] = {
      {"prepare", IREE_JSON_VALUE_TYPE_STRING},
      {"control", IREE_JSON_VALUE_TYPE_STRING},
      {"assets", IREE_JSON_VALUE_TYPE_STRING},
      {"options", IREE_JSON_VALUE_TYPE_OBJECT},
      {"specialization_cache", IREE_JSON_VALUE_TYPE_OBJECT}};
  loom_serve_model_configuration_fields_t context = {IREE_ARRAYSIZE(fields),
                                                     fields};
  component->contract = contract;
  if (value.data) {
    IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
        value, loom_serve_model_configuration_field_visit, &context));
  }
  if (card) {
    for (iree_host_size_t i = 0; i < 3; ++i) {
      if (fields[i].value.data) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "component '%s' belongs to the model card",
                                fields[i].name);
      }
    }
    if (contract) {
      loom_serve_model_configuration_field_t defaults[] = {
          {"specialization_cache", IREE_JSON_VALUE_TYPE_OBJECT}};
      loom_serve_model_configuration_fields_t default_context = {1, defaults};
      IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
          contract->execution, loom_serve_model_configuration_field_visit,
          &default_context));
      if (!fields[3].value.data) {
        fields[3].value = contract->options;
      }
      if (!fields[4].value.data) {
        fields[4].value = defaults[0].value;
      }
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[0], host_allocator, &component->prepare));
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[1], host_allocator, &component->control));
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[2], host_allocator, &component->assets));
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_options(
      &fields[3], host_allocator, &component->options));
  return loom_serve_model_configuration_specialization_cache(
      fields[4].value, &component->specialization_cache);
}

static iree_status_t loom_serve_model_configuration_source_count(
    void* self, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  if (type != IREE_JSON_VALUE_TYPE_STRING || !value.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "sources must contain nonempty path strings");
  }
  *(iree_host_size_t*)self = index + 1;
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_source(
    void* self, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_serve_model_configuration_t* model = self;
  loom_serve_model_configuration_field_t field = {"sources", type, value};
  return loom_serve_model_configuration_string(
      &field, model->host_allocator,
      &((iree_string_view_t*)model->sources.values)[index]);
}

typedef enum loom_serve_model_definition_field_e {
  DEFINITION_KIND,
  DEFINITION_PREPARE,
  DEFINITION_CONTROL,
  DEFINITION_WEIGHTS,
  DEFINITION_TOKENIZER,
  DEFINITION_ROWS,
  DEFINITION_MAX_SESSIONS,
  DEFINITION_CONTEXT_CAPACITY,
  DEFINITION_PREFILL_CAPACITY,
  DEFINITION_CHECKPOINT_CAPACITY,
  DEFINITION_PENDING_REQUESTS,
  DEFINITION_MAX_TOKENS,
  DEFINITION_DRAFT_DEPTH,
  DEFINITION_CONTINUATION_EPOCHS,
  DEFINITION_SCHEDULING_QUANTUM_MS,
  DEFINITION_CHECKPOINT,
  DEFINITION_ADAPTER,
  DEFINITION_WIDTH,
  DEFINITION_HEIGHT,
  DEFINITION_TEXT_TOKENS,
  DEFINITION_ASSETS,
  DEFINITION_OPTIONS,
  DEFINITION_SOURCES,
  DEFINITION_SESSION_CACHE_CAPACITY,
  DEFINITION_ADMISSION_OVERTAKES,
  DEFINITION_PREFIX_CACHE_CAPACITY,
  DEFINITION_CACHE_TARGET_BYTES,
  DEFINITION_COMMAND_QUANTUM,
  DEFINITION_VARIANT_CAPACITY,
  DEFINITION_SPECIALIZATION_CACHE,
  DEFINITION_IMAGE,
  DEFINITION_SPILL_DIRECTORY,
  DEFINITION_SPILL_RAM_PERCENT,
  DEFINITION_SPILL_RAM_BYTES,
  DEFINITION_SPILL_DISK_PERCENT,
  DEFINITION_SPILL_DISK_BYTES,
  DEFINITION_SPILL_FILE_PREFIX,
} loom_serve_model_definition_field_t;

static iree_status_t loom_serve_model_configuration_text(
    const loom_serve_model_configuration_field_t* fields, bool encodes,
    const loom_runtime_sources_t* sources,
    loom_serve_text_configuration_t* text, iree_allocator_t host_allocator) {
  const bool pending = sources->reference.path.size != 0;
  const bool card = sources->card || pending;
  *text = (loom_serve_text_configuration_t){
      .rows = 4,
      .context_capacity = 16384,
      .prefill_capacity = 512,
      .session_cache_capacity = encodes ? 0 : LOOM_SERVE_TEXT_CACHE_AUTOMATIC,
      .prefix_cache_capacity = encodes ? 0 : LOOM_SERVE_TEXT_CACHE_AUTOMATIC,
      .cache_target_bytes = IREE_HOST_SIZE_MAX,
      .max_tokens = encodes ? 0 : 512,
      .continuation_epochs = 1,
      .spill_ram_percent = LOOM_SERVE_TEXT_SPILL_RAM_PERCENT_DEFAULT,
      .spill_disk_percent = LOOM_SERVE_TEXT_SPILL_DISK_PERCENT_DEFAULT};
  if (!card) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_WEIGHTS], host_allocator, &text->weights));
  }
  if (!encodes && !card) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_TOKENIZER], host_allocator, &text->tokenizer));
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_ROWS], 1, INT32_MAX, &text->rows));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_MAX_SESSIONS], 1, INT32_MAX, &text->max_sessions));
  if (text->max_sessions) {
    text->rows = iree_min(text->rows, text->max_sessions);
  }
  text->admission_overtakes = text->rows;
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_ADMISSION_OVERTAKES], 0, INT32_MAX,
      &text->admission_overtakes));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_CONTEXT_CAPACITY], 1, INT32_MAX,
      &text->context_capacity));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_PREFILL_CAPACITY], 1, INT32_MAX,
      &text->prefill_capacity));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_CHECKPOINT_CAPACITY], 0, INT32_MAX,
      &text->checkpoint_capacity));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_SESSION_CACHE_CAPACITY], 0, INT32_MAX - 1,
      &text->session_cache_capacity));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_PREFIX_CACHE_CAPACITY], 0, INT32_MAX,
      &text->prefix_cache_capacity));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_CACHE_TARGET_BYTES], 0, IREE_HOST_SIZE_MAX - 1,
      &text->cache_target_bytes));
  const iree_host_size_t prefix_capacity =
      text->prefix_cache_capacity == LOOM_SERVE_TEXT_CACHE_AUTOMATIC
          ? 0
          : text->prefix_cache_capacity;
  const iree_host_size_t session_capacity =
      text->session_cache_capacity == LOOM_SERVE_TEXT_CACHE_AUTOMATIC
          ? 0
          : text->session_cache_capacity;
  const uint64_t endpoint_capacity =
      (uint64_t)text->checkpoint_capacity + prefix_capacity +
      (session_capacity ? session_capacity + 1 : 0);
  if (endpoint_capacity > INT32_MAX) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "combined endpoint capacity exceeds INT32_MAX");
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_MAX_TOKENS], 1, INT32_MAX, &text->max_tokens));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_DRAFT_DEPTH], 0,
      LOOM_SERVICE_TEXT_MAX_EPOCH_OUTPUTS - 1, &text->draft_depth));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_CONTINUATION_EPOCHS], 1, 2,
      &text->continuation_epochs));
  if (fields[DEFINITION_SPILL_DIRECTORY].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_SPILL_DIRECTORY], host_allocator,
        &text->spill_directory));
  } else if (fields[DEFINITION_SPILL_RAM_PERCENT].value.data ||
             fields[DEFINITION_SPILL_RAM_BYTES].value.data ||
             fields[DEFINITION_SPILL_DISK_PERCENT].value.data ||
             fields[DEFINITION_SPILL_DISK_BYTES].value.data ||
             fields[DEFINITION_SPILL_FILE_PREFIX].value.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model fields 'spill_ram_percent', 'spill_ram_bytes', "
        "'spill_disk_percent', 'spill_disk_bytes' and 'spill_file_prefix' "
        "require 'spill_directory'");
  }
  if (fields[DEFINITION_SPILL_FILE_PREFIX].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_SPILL_FILE_PREFIX], host_allocator,
        &text->spill_file_prefix));
    IREE_RETURN_IF_ERROR(
        loom_runtime_spill_prefix_validate(text->spill_file_prefix),
        "model field 'spill_file_prefix'");
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_SPILL_DISK_PERCENT], 0, 100,
      &text->spill_disk_percent));
  iree_host_size_t spill_disk_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_SPILL_DISK_BYTES], 0, IREE_HOST_SIZE_MAX,
      &spill_disk_bytes));
  text->spill_disk_bytes = spill_disk_bytes;
  text->spill_disk_bytes_set = fields[DEFINITION_SPILL_DISK_BYTES].value.data;
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_SPILL_RAM_PERCENT], 0, 100, &text->spill_ram_percent));
  iree_host_size_t spill_ram_bytes = 0;
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_SPILL_RAM_BYTES], 0, IREE_HOST_SIZE_MAX,
      &spill_ram_bytes));
  text->spill_ram_bytes = spill_ram_bytes;
  text->spill_ram_bytes_set = fields[DEFINITION_SPILL_RAM_BYTES].value.data;
  if (!pending && (text->prefill_capacity < text->draft_depth + 1 ||
                   (text->continuation_epochs == 2 && !text->draft_depth))) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "drafting requires capacity for an anchor and "
                            "every proposal; two-epoch continuation requires "
                            "nonzero draft depth");
  }
  const loom_model_component_t* image =
      sources->card
          ? loom_model_selection_component(
                loom_model_card_selection(sources->card), IREE_SV("image"))
          : NULL;
  if (sources->card && !image && fields[DEFINITION_IMAGE].value.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "selected text service does not declare an image component");
  }
  if (image || fields[DEFINITION_IMAGE].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_component(
        fields[DEFINITION_IMAGE].value, card, image, &text->image,
        host_allocator));
  }
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_image(
    const loom_serve_model_configuration_field_t* fields, bool card,
    loom_serve_image_configuration_t* image, iree_allocator_t host_allocator) {
  if (!card) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_CHECKPOINT], host_allocator, &image->checkpoint));
  }
  if (fields[DEFINITION_ADAPTER].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_ADAPTER], host_allocator, &image->adapter));
  }
  iree_host_size_t width = 384, height = 384, text_tokens = 512;
  iree_host_size_t command_quantum = 0;
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_WIDTH], 1, UINT32_MAX, &width));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_HEIGHT], 1, UINT32_MAX, &height));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_TEXT_TOKENS], 1, UINT32_MAX, &text_tokens));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_COMMAND_QUANTUM], 0, UINT32_MAX, &command_quantum));
  image->width = (uint32_t)width;
  image->height = (uint32_t)height;
  image->text_tokens = (uint32_t)text_tokens;
  image->command_quantum = (uint32_t)command_quantum;
  return iree_ok_status();
}

static iree_status_t loom_serve_model_configuration_definition_parse(
    iree_string_view_t value, loom_serve_model_configuration_t* model,
    iree_allocator_t host_allocator) {
  const uint32_t retained_kinds =
      (1u << LOOM_SERVICE_KIND_TEXT) | (1u << LOOM_SERVICE_KIND_SEQUENCE);
  loom_serve_model_configuration_field_t fields[] = {
      [DEFINITION_KIND] = {"kind", IREE_JSON_VALUE_TYPE_STRING},
      [DEFINITION_PREPARE] = {"prepare", IREE_JSON_VALUE_TYPE_STRING},
      [DEFINITION_CONTROL] = {"control", IREE_JSON_VALUE_TYPE_STRING},
      [DEFINITION_WEIGHTS] = {"weights", IREE_JSON_VALUE_TYPE_STRING,
                              .kinds = retained_kinds},
      [DEFINITION_TOKENIZER] = {"tokenizer", IREE_JSON_VALUE_TYPE_STRING,
                                .kinds = (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_ROWS] = {"rows", IREE_JSON_VALUE_TYPE_NUMBER,
                           .kinds = retained_kinds},
      [DEFINITION_MAX_SESSIONS] = {"max_sessions", IREE_JSON_VALUE_TYPE_NUMBER,
                                   .kinds = retained_kinds},
      [DEFINITION_CONTEXT_CAPACITY] = {"context_capacity",
                                       IREE_JSON_VALUE_TYPE_NUMBER,
                                       .kinds = retained_kinds},
      [DEFINITION_PREFILL_CAPACITY] = {"prefill_capacity",
                                       IREE_JSON_VALUE_TYPE_NUMBER,
                                       .kinds = retained_kinds},
      [DEFINITION_CHECKPOINT_CAPACITY] = {"checkpoint_capacity",
                                          IREE_JSON_VALUE_TYPE_NUMBER,
                                          .kinds = retained_kinds},
      [DEFINITION_PENDING_REQUESTS] = {"pending_requests",
                                       IREE_JSON_VALUE_TYPE_NUMBER},
      [DEFINITION_MAX_TOKENS] = {"max_tokens", IREE_JSON_VALUE_TYPE_NUMBER,
                                 .kinds = (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_DRAFT_DEPTH] = {"draft_depth", IREE_JSON_VALUE_TYPE_NUMBER,
                                  .kinds = (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_CONTINUATION_EPOCHS] = {"continuation_epochs",
                                          IREE_JSON_VALUE_TYPE_NUMBER,
                                          .kinds =
                                              (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_SCHEDULING_QUANTUM_MS] = {"scheduling_quantum_ms",
                                            IREE_JSON_VALUE_TYPE_NUMBER,
                                            .kinds =
                                                (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_CHECKPOINT] = {"checkpoint", IREE_JSON_VALUE_TYPE_STRING,
                                 .kinds = (1u << LOOM_SERVICE_KIND_IMAGE)},
      [DEFINITION_ADAPTER] = {"adapter", IREE_JSON_VALUE_TYPE_STRING,
                              .kinds = (1u << LOOM_SERVICE_KIND_IMAGE)},
      [DEFINITION_WIDTH] = {"width", IREE_JSON_VALUE_TYPE_NUMBER,
                            .kinds = (1u << LOOM_SERVICE_KIND_IMAGE)},
      [DEFINITION_HEIGHT] = {"height", IREE_JSON_VALUE_TYPE_NUMBER,
                             .kinds = (1u << LOOM_SERVICE_KIND_IMAGE)},
      [DEFINITION_TEXT_TOKENS] = {"text_tokens", IREE_JSON_VALUE_TYPE_NUMBER,
                                  .kinds = (1u << LOOM_SERVICE_KIND_IMAGE)},
      [DEFINITION_ASSETS] = {"assets", IREE_JSON_VALUE_TYPE_STRING,
                             .kinds = (1u << LOOM_SERVICE_KIND_EMBEDDING) |
                                      (1u << LOOM_SERVICE_KIND_DECISION) |
                                      (1u << LOOM_SERVICE_KIND_SPEECH) |
                                      (1u << LOOM_SERVICE_KIND_RECOGNITION) |
                                      (1u << LOOM_SERVICE_KIND_ACTIVITY)},
      [DEFINITION_OPTIONS] = {"options", IREE_JSON_VALUE_TYPE_OBJECT},
      [DEFINITION_SOURCES] = {"sources", IREE_JSON_VALUE_TYPE_ARRAY},
      [DEFINITION_SESSION_CACHE_CAPACITY] = {"session_cache_capacity",
                                             IREE_JSON_VALUE_TYPE_NUMBER,
                                             .kinds = retained_kinds},
      [DEFINITION_ADMISSION_OVERTAKES] = {"admission_overtakes",
                                          IREE_JSON_VALUE_TYPE_NUMBER,
                                          .kinds = retained_kinds},
      [DEFINITION_PREFIX_CACHE_CAPACITY] = {"prefix_cache_capacity",
                                            IREE_JSON_VALUE_TYPE_NUMBER,
                                            .kinds =
                                                (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_CACHE_TARGET_BYTES] = {"cache_target_bytes",
                                         IREE_JSON_VALUE_TYPE_NUMBER,
                                         .kinds =
                                             (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_COMMAND_QUANTUM] = {"command_quantum",
                                      IREE_JSON_VALUE_TYPE_NUMBER,
                                      .kinds = (1u << LOOM_SERVICE_KIND_IMAGE)},
      [DEFINITION_VARIANT_CAPACITY] = {"variant_capacity",
                                       IREE_JSON_VALUE_TYPE_NUMBER,
                                       .kinds =
                                           retained_kinds |
                                           (1u << LOOM_SERVICE_KIND_IMAGE) |
                                           (1u << LOOM_SERVICE_KIND_EMBEDDING) |
                                           (1u << LOOM_SERVICE_KIND_DECISION)},
      [DEFINITION_IMAGE] = {"image", IREE_JSON_VALUE_TYPE_OBJECT,
                            .kinds = (1u << LOOM_SERVICE_KIND_TEXT)},
      [DEFINITION_SPILL_DIRECTORY] = {"spill_directory",
                                      IREE_JSON_VALUE_TYPE_STRING,
                                      .kinds = retained_kinds},
      [DEFINITION_SPILL_RAM_PERCENT] = {"spill_ram_percent",
                                        IREE_JSON_VALUE_TYPE_NUMBER,
                                        .kinds = retained_kinds},
      [DEFINITION_SPILL_RAM_BYTES] = {"spill_ram_bytes",
                                      IREE_JSON_VALUE_TYPE_NUMBER,
                                      .kinds = retained_kinds},
      [DEFINITION_SPILL_DISK_PERCENT] = {"spill_disk_percent",
                                         IREE_JSON_VALUE_TYPE_NUMBER,
                                         .kinds = retained_kinds},
      [DEFINITION_SPILL_DISK_BYTES] = {"spill_disk_bytes",
                                       IREE_JSON_VALUE_TYPE_NUMBER,
                                       .kinds = retained_kinds},
      [DEFINITION_SPILL_FILE_PREFIX] = {"spill_file_prefix",
                                        IREE_JSON_VALUE_TYPE_STRING,
                                        .kinds = retained_kinds},
      [DEFINITION_SPECIALIZATION_CACHE] = {
          "specialization_cache", IREE_JSON_VALUE_TYPE_OBJECT,
          .kinds = (1u << LOOM_SERVICE_KIND_EMBEDDING) |
                   (1u << LOOM_SERVICE_KIND_DECISION) |
                   (1u << LOOM_SERVICE_KIND_IMAGE)}};
  loom_serve_model_configuration_fields_t context = {IREE_ARRAYSIZE(fields),
                                                     fields};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, loom_serve_model_configuration_field_visit, &context));
  const bool card = model->sources.card || model->sources.reference.path.size;
  if (model->sources.card) {
    const loom_model_selection_t* selection =
        loom_model_card_selection(model->sources.card);
    if (fields[DEFINITION_KIND].value.data &&
        !iree_string_view_equal(fields[DEFINITION_KIND].value,
                                selection->kind)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "deployment kind '%.*s' does not match selected service kind '%.*s'",
          (int)fields[DEFINITION_KIND].value.size,
          fields[DEFINITION_KIND].value.data, (int)selection->kind.size,
          selection->kind.data);
    }
    const bool text =
        iree_string_view_equal(selection->kind, IREE_SV("text")) ||
        iree_string_view_equal(selection->kind, IREE_SV("sequence"));
    const uint32_t last_version =
        text || iree_string_view_equal(selection->kind, IREE_SV("speech")) ? 2
                                                                           : 1;
    if (selection->version > last_version) {
      return iree_make_status(
          IREE_STATUS_UNIMPLEMENTED,
          "selected service requires unsupported %.*s ABI version %u "
          "(current version %u)",
          (int)selection->kind.size, selection->kind.data, selection->version,
          last_version);
    }
    if (!fields[DEFINITION_KIND].value.data) {
      fields[DEFINITION_KIND].value = selection->kind;
    }
    loom_serve_model_configuration_field_t defaults[IREE_ARRAYSIZE(fields)];
    memcpy(defaults, fields, sizeof(fields));
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(defaults); ++i) {
      defaults[i].value = iree_string_view_empty();
    }
    loom_serve_model_configuration_fields_t default_context = {
        IREE_ARRAYSIZE(defaults), defaults};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
        selection->execution, loom_serve_model_configuration_field_visit,
        &default_context));
    const int facts[] = {DEFINITION_KIND,    DEFINITION_PREPARE,
                         DEFINITION_CONTROL, DEFINITION_SOURCES,
                         DEFINITION_WEIGHTS, DEFINITION_TOKENIZER,
                         DEFINITION_ASSETS,  DEFINITION_CHECKPOINT,
                         DEFINITION_ADAPTER, DEFINITION_IMAGE};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(facts); ++i) {
      if (defaults[facts[i]].value.data) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "canonical execution cannot redefine model "
                                "field '%s'",
                                defaults[facts[i]].name);
      }
    }
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(fields); ++i) {
      if (!fields[i].value.data) {
        fields[i].value = defaults[i].value;
      }
    }
    if (!fields[DEFINITION_OPTIONS].value.data) {
      fields[DEFINITION_OPTIONS].value = selection->options;
    }
  }
  if (!loom_service_kind_parse(fields[DEFINITION_KIND].value, &model->kind)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown model kind '%.*s'",
                            (int)fields[DEFINITION_KIND].value.size,
                            fields[DEFINITION_KIND].value.data);
  }
  if (model->sources.card) {
    const loom_model_selection_t* selection =
        loom_model_card_selection(model->sources.card);
    for (iree_host_size_t i = 0; i < selection->component_count; ++i) {
      const loom_model_component_t* component = &selection->components[i];
      if (model->kind != LOOM_SERVICE_KIND_TEXT ||
          !iree_string_view_equal(component->name, IREE_SV("image")) ||
          (component->version && component->version != 1)) {
        return iree_make_status(
            IREE_STATUS_UNIMPLEMENTED,
            "unsupported component '%.*s' ABI %u for service '%.*s'",
            (int)component->name.size, component->name.data, component->version,
            (int)selection->kind.size, selection->kind.data);
      }
    }
  }
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(fields); ++i) {
    if (fields[i].value.data && fields[i].kinds &&
        !(fields[i].kinds & (1u << model->kind))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model field '%s' does not apply to kind '%.*s'",
                              fields[i].name,
                              (int)fields[DEFINITION_KIND].value.size,
                              fields[DEFINITION_KIND].value.data);
    }
  }
  if (card) {
    const int facts[] = {DEFINITION_PREPARE,    DEFINITION_CONTROL,
                         DEFINITION_SOURCES,    DEFINITION_WEIGHTS,
                         DEFINITION_TOKENIZER,  DEFINITION_ASSETS,
                         DEFINITION_CHECKPOINT, DEFINITION_ADAPTER};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(facts); ++i) {
      if (fields[facts[i]].value.data) {
        return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "'%s' belongs to the referenced model card",
                                fields[facts[i]].name);
      }
    }
  } else {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_PREPARE], host_allocator, &model->sources.prepare));
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[DEFINITION_CONTROL], host_allocator, &model->sources.control));
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[DEFINITION_SOURCES].value,
        loom_serve_model_configuration_source_count, &model->sources.count));
    if (!model->sources.count) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model requires at least one source provider");
    }
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        host_allocator, model->sources.count, sizeof(*model->sources.values),
        (void**)&model->sources.values));
    IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
        fields[DEFINITION_SOURCES].value, loom_serve_model_configuration_source,
        model));
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_PENDING_REQUESTS], 1, IREE_HOST_SIZE_MAX,
      &model->pending_requests));
  model->variant_capacity =
      fields[DEFINITION_VARIANT_CAPACITY].kinds & (1u << model->kind) ? 16 : 0;
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_size(
      &fields[DEFINITION_VARIANT_CAPACITY], 0, INT32_MAX,
      &model->variant_capacity));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_duration_ms(
      &fields[DEFINITION_SCHEDULING_QUANTUM_MS], &model->scheduling_quantum));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_options(
      &fields[DEFINITION_OPTIONS], host_allocator, &model->options));
  if (model->kind == LOOM_SERVICE_KIND_TEXT ||
      model->kind == LOOM_SERVICE_KIND_SEQUENCE) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_text(
        fields, model->kind == LOOM_SERVICE_KIND_SEQUENCE, &model->sources,
        &model->text, host_allocator));
    return iree_ok_status();
  }
  if (model->kind == LOOM_SERVICE_KIND_IMAGE ||
      model->kind == LOOM_SERVICE_KIND_EMBEDDING ||
      model->kind == LOOM_SERVICE_KIND_DECISION) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_specialization_cache(
        fields[DEFINITION_SPECIALIZATION_CACHE].value,
        &model->specialization_cache));
  }
  if (model->kind == LOOM_SERVICE_KIND_IMAGE) {
    return loom_serve_model_configuration_image(fields, card, &model->image,
                                                host_allocator);
  }
  if (card) {
    return iree_ok_status();
  }
  return loom_serve_model_configuration_string(&fields[DEFINITION_ASSETS],
                                               host_allocator, &model->assets);
}

void loom_serve_model_configuration_deinitialize(
    loom_serve_model_configuration_t* model) {
  const iree_allocator_t host_allocator = model->host_allocator;
  iree_allocator_free(host_allocator, (void*)model->name.data);
  iree_allocator_free(host_allocator, (void*)model->device.data);
  iree_allocator_free(host_allocator, (void*)model->pool.data);
  iree_allocator_free(host_allocator, (void*)model->ring_pool.data);
  iree_allocator_free(host_allocator, (void*)model->state_pool.data);
  iree_allocator_free(host_allocator, (void*)model->document.data);
  if (model->resolved_sources) {
    loom_runtime_sources_free(model->resolved_sources, host_allocator);
  } else {
    iree_allocator_free(host_allocator,
                        (void*)model->sources.base_directory.data);
    iree_allocator_free(host_allocator, (void*)model->sources.prepare.data);
    iree_allocator_free(host_allocator, (void*)model->sources.control.data);
    loom_runtime_package_release(model->sources.package);
    for (iree_host_size_t i = 0;
         model->sources.values && i < model->sources.count; ++i) {
      iree_allocator_free(host_allocator, (void*)model->sources.values[i].data);
    }
    iree_allocator_free(host_allocator, (void*)model->sources.values);
    iree_allocator_free(host_allocator,
                        (void*)model->sources.reference.path.data);
    iree_allocator_free(host_allocator,
                        (void*)model->sources.reference.selector.preset.data);
    iree_allocator_free(host_allocator,
                        (void*)model->sources.reference.selector.service.data);
    iree_allocator_free(host_allocator,
                        (void*)model->sources.reference.selector.variant.data);
    iree_allocator_free(host_allocator,
                        (void*)model->sources.reference.selector.programs.data);
    iree_allocator_free(
        host_allocator,
        (void*)model->sources.reference.selector.partition.data);
  }
  iree_allocator_free(host_allocator, (void*)model->options.data);
  if (model->kind == LOOM_SERVICE_KIND_TEXT ||
      model->kind == LOOM_SERVICE_KIND_SEQUENCE) {
    iree_allocator_free(host_allocator, (void*)model->text.weights.data);
    iree_allocator_free(host_allocator, (void*)model->text.tokenizer.data);
    iree_allocator_free(host_allocator,
                        (void*)model->text.spill_directory.data);
    iree_allocator_free(host_allocator,
                        (void*)model->text.spill_file_prefix.data);
    iree_allocator_free(host_allocator, (void*)model->text.image.prepare.data);
    iree_allocator_free(host_allocator, (void*)model->text.image.control.data);
    iree_allocator_free(host_allocator, (void*)model->text.image.assets.data);
    iree_allocator_free(host_allocator, (void*)model->text.image.options.data);
  } else if (model->kind == LOOM_SERVICE_KIND_IMAGE) {
    iree_allocator_free(host_allocator, (void*)model->image.checkpoint.data);
    iree_allocator_free(host_allocator, (void*)model->image.adapter.data);
  } else {
    iree_allocator_free(host_allocator, (void*)model->assets.data);
  }
  memset(model, 0, sizeof(*model));
}

// Capture the launch directory once for each file so a downloaded catalog can
// move independently of its model files and the next process's working
// directory.
static iree_status_t loom_serve_configuration_absolute_base(
    iree_string_view_t directory, iree_allocator_t allocator, char** out_base) {
  if (loom_runtime_path_is_absolute(directory)) {
    return iree_file_path_join(directory, iree_string_view_empty(), allocator,
                               out_base);
  }
#if defined(IREE_PLATFORM_WINDOWS)
  wchar_t* wide = NULL;
  IREE_RETURN_IF_ERROR(iree_file_path_to_win32_absolute(
      directory.size ? directory : IREE_SV("."), allocator, &wide));
  int length = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1,
                                   NULL, 0, NULL, NULL);
  char* base = NULL;
  iree_status_t status =
      length
          ? iree_allocator_malloc(allocator, length, (void**)&base)
          : iree_make_status(iree_status_code_from_win32_error(GetLastError()),
                             "cannot encode deployment directory");
  if (iree_status_is_ok(status) &&
      !WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, wide, -1, base,
                           length, NULL, NULL)) {
    status = iree_make_status(iree_status_code_from_win32_error(GetLastError()),
                              "cannot encode deployment directory");
  }
  iree_allocator_free(allocator, wide);
  if (iree_status_is_ok(status)) {
    *out_base = base;
  } else {
    iree_allocator_free(allocator, base);
  }
  return status;
#else
  char* cwd = getcwd(NULL, 0);
  if (!cwd) {
    return iree_make_status(iree_status_code_from_errno(errno),
                            "cannot resolve deployment directory");
  }
  iree_status_t status = iree_file_path_join(iree_make_cstring_view(cwd),
                                             directory, allocator, out_base);
  free(cwd);
  return status;
#endif  // IREE_PLATFORM_WINDOWS
}

// The parsed spans still borrow the original object. Replace only its path
// base so source-owned options, selection and future fields round-trip intact.
static iree_status_t loom_serve_model_declaration_write(
    iree_string_view_t object, iree_string_view_t authored_base,
    iree_string_view_t base, iree_string_builder_t* builder) {
  if (base.size) {
    if (authored_base.data) {
      iree_host_size_t offset = authored_base.data - object.data - 1;
      IREE_RETURN_IF_ERROR(iree_string_builder_append_string(
          builder, iree_string_view_substr(object, 0, offset)));
      object = iree_string_view_remove_prefix(object,
                                              offset + authored_base.size + 2);
    } else {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(builder, "{\"base_directory\":"));
      object = iree_string_view_remove_prefix(object, 1);
    }
    loom_output_stream_t stream;
    loom_output_stream_for_builder(builder, &stream);
    IREE_RETURN_IF_ERROR(loom_json_write_escaped_string(&stream, base));
    if (!authored_base.data) {
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, ","));
    }
  }
  return iree_string_builder_append_string(builder, object);
}

static iree_status_t loom_serve_model_declaration_store(
    iree_string_view_t object, iree_string_view_t authored_base,
    loom_serve_model_configuration_t* model) {
  iree_string_builder_t builder;
  iree_string_builder_initialize(model->host_allocator, &builder);
  char* storage = NULL;
  iree_string_view_t base = model->sources.base_directory;
  iree_status_t status = iree_ok_status();
  if (base.size && !loom_runtime_path_is_absolute(base)) {
    status = loom_serve_configuration_absolute_base(base, model->host_allocator,
                                                    &storage);
    if (iree_status_is_ok(status)) {
      base = iree_make_cstring_view(storage);
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_model_declaration_write(object, authored_base, base,
                                                &builder);
  }
  iree_allocator_free(model->host_allocator, storage);
  if (iree_status_is_ok(status)) {
    iree_string_view_t view = iree_string_builder_view(&builder);
    char* data = iree_string_builder_take_storage(&builder);
    iree_host_size_t length =
        iree_json_compact_copy(view, /*preserve_trailing_commas=*/false, data);
    model->document = iree_make_string_view(data, length);
    if (!iree_unicode_utf8_validate(model->document)) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "model declaration must be UTF-8");
    }
  }
  iree_string_builder_deinitialize(&builder);
  return status;
}

static iree_status_t loom_serve_model_configuration_model_parse(
    iree_string_view_t json, iree_string_view_t document_directory,
    loom_runtime_package_t* package,
    const loom_runtime_sources_t* resolved_sources,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model) {
  *out_model =
      (loom_serve_model_configuration_t){.host_allocator = host_allocator,
                                         .device_index = IREE_HOST_SIZE_MAX,
                                         .pool_index = IREE_HOST_SIZE_MAX,
                                         .state_pool_index = IREE_HOST_SIZE_MAX,
                                         .pending_requests = 32};
  if (resolved_sources) {
    IREE_RETURN_IF_ERROR(loom_runtime_sources_clone(
        resolved_sources, host_allocator, &out_model->resolved_sources));
    out_model->sources = *out_model->resolved_sources;
  } else {
    out_model->sources.package = package;
    loom_runtime_package_retain(package);
  }
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&json, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&json));
  if (json.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing model JSON");
  }
  loom_serve_model_configuration_field_t fields[] = {
      {"name", IREE_JSON_VALUE_TYPE_STRING},
      {"definition", IREE_JSON_VALUE_TYPE_OBJECT},
      {"admission", IREE_JSON_VALUE_TYPE_STRING},
      {"base_directory", IREE_JSON_VALUE_TYPE_STRING},
      {"device", IREE_JSON_VALUE_TYPE_STRING},
      {"model", IREE_JSON_VALUE_TYPE_OBJECT},
      {"pool", IREE_JSON_VALUE_TYPE_STRING},
      {"shards", IREE_JSON_VALUE_TYPE_NUMBER},
      {"shard", IREE_JSON_VALUE_TYPE_NUMBER},
      {"sampling_decomposable", IREE_JSON_VALUE_TYPE_NUMBER},
      {"ring_pool", IREE_JSON_VALUE_TYPE_STRING},
      {"state_pool", IREE_JSON_VALUE_TYPE_STRING}};
  loom_serve_model_configuration_fields_t context = {IREE_ARRAYSIZE(fields),
                                                     fields};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_model_configuration_field_visit, &context));
  if (!fields[1].value.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model requires 'definition' object with a 'kind' field");
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
      &fields[0], host_allocator, &out_model->name));
  if (fields[4].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[4], host_allocator, &out_model->device));
  }
  if (fields[6].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[6], host_allocator, &out_model->pool));
  }
  if (fields[10].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[10], host_allocator, &out_model->ring_pool));
  }
  if (fields[11].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[11], host_allocator, &out_model->state_pool));
  }
  if (fields[5].value.data && !resolved_sources) {
    loom_serve_model_configuration_field_t reference_fields[] = {
        {"path", IREE_JSON_VALUE_TYPE_STRING},
        {"preset", IREE_JSON_VALUE_TYPE_STRING},
        {"service", IREE_JSON_VALUE_TYPE_STRING},
        {"variant", IREE_JSON_VALUE_TYPE_STRING},
        {"programs", IREE_JSON_VALUE_TYPE_STRING},
        {"partition", IREE_JSON_VALUE_TYPE_STRING}};
    loom_serve_model_configuration_fields_t reference_context = {
        IREE_ARRAYSIZE(reference_fields), reference_fields};
    IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
        fields[5].value, loom_serve_model_configuration_field_visit,
        &reference_context));
    loom_model_reference_t* reference = &out_model->sources.reference;
    iree_string_view_t* destinations[] = {&reference->path,
                                          &reference->selector.preset,
                                          &reference->selector.service,
                                          &reference->selector.variant,
                                          &reference->selector.programs,
                                          &reference->selector.partition};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(reference_fields); ++i) {
      if (i == 0 || reference_fields[i].value.data) {
        IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
            &reference_fields[i], host_allocator, destinations[i]));
      }
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_serve_model_configuration_validate_name(out_model->name));
  if (fields[2].value.data) {
    if (iree_string_view_equal(fields[2].value, IREE_SV("drained"))) {
      out_model->start_drained = true;
    } else if (!iree_string_view_equal(fields[2].value, IREE_SV("open"))) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "admission must be open or drained");
    }
  }
  if (!resolved_sources && fields[3].value.data) {
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_string(
        &fields[3], host_allocator, &out_model->sources.base_directory));
    if (!loom_runtime_path_is_absolute(out_model->sources.base_directory)) {
      char* base = NULL;
      IREE_RETURN_IF_ERROR(loom_runtime_path_resolve(
          document_directory, out_model->sources.base_directory, host_allocator,
          &base));
      iree_allocator_free(host_allocator,
                          (void*)out_model->sources.base_directory.data);
      out_model->sources.base_directory = iree_make_cstring_view(base);
    }
  } else if (!resolved_sources && document_directory.size) {
    char* base = NULL;
    IREE_RETURN_IF_ERROR(iree_file_path_join(
        document_directory, iree_string_view_empty(), host_allocator, &base));
    out_model->sources.base_directory = iree_make_cstring_view(base);
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_definition_parse(
      fields[1].value, out_model, host_allocator));
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_shards(
      &fields[7], &fields[8], &fields[9], host_allocator, out_model));
  // A separate exchange set is a property of a ring. Accepting it on a
  // whole-model deployment would declare storage nothing ever reserves from,
  // which reads as a working configuration and is not one.
  if (out_model->ring_pool.size && out_model->shard_count < 2) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model field 'ring_pool' requires 'shards'");
  }
  // Each shard would bound its publications by its own clock, and the peer
  // reduce needs every shard to plan the same packet.
  if (out_model->scheduling_quantum && out_model->shard_count > 1) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model field 'scheduling_quantum_ms' cannot apply to 'shards'");
  }
  const bool stateful = out_model->kind == LOOM_SERVICE_KIND_TEXT ||
                        out_model->kind == LOOM_SERVICE_KIND_SEQUENCE;
  if (!stateful && out_model->state_pool.size) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model field 'state_pool' is only for text and sequence models");
  }
  if (out_model->state_pool.size &&
      iree_string_view_equal(out_model->state_pool, out_model->pool)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "'state_pool' must name a pool other than 'pool'");
  }
  if (resolved_sources) {
    // Resolution changes the source namespace to the card's directory. The
    // restart declaration stays anchored to the original deployment.
    const loom_serve_model_configuration_field_t declaration = {.value =
                                                                    object};
    IREE_RETURN_IF_ERROR(loom_serve_model_configuration_options(
        &declaration, host_allocator, &out_model->document));
  } else {
    IREE_RETURN_IF_ERROR(
        loom_serve_model_declaration_store(object, fields[3].value, out_model));
  }
  if (out_model->sources.base_directory.size) {
    return iree_ok_status();
  }
  const bool retained = out_model->kind == LOOM_SERVICE_KIND_TEXT ||
                        out_model->kind == LOOM_SERVICE_KIND_SEQUENCE;
  if (package) {
    // The package resolves program and metadata locators. Only explicit
    // checkpoint files need a local base here; source-declared parameter paths
    // are checked when their preparation declarations are consumed.
    const iree_string_view_t checkpoint =
        retained                                     ? out_model->text.weights
        : out_model->kind == LOOM_SERVICE_KIND_IMAGE ? out_model->image.adapter
                                                     : iree_string_view_empty();
    if (checkpoint.size && !loom_runtime_path_is_absolute(checkpoint)) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "relative checkpoint paths require base_directory");
    }
    return iree_ok_status();
  }
  // Without a document base, every native-owned locator must stand alone.
  // Source-declared checkpoint/policy paths are checked when they are bound.
  const iree_string_view_t paths[] = {
      out_model->sources.reference.path,
      out_model->sources.prepare,
      out_model->sources.control,
      retained                                     ? out_model->text.weights
      : out_model->kind == LOOM_SERVICE_KIND_IMAGE ? out_model->image.checkpoint
                                                   : out_model->assets,
      out_model->kind == LOOM_SERVICE_KIND_TEXT    ? out_model->text.tokenizer
      : out_model->kind == LOOM_SERVICE_KIND_IMAGE ? out_model->image.adapter
                                                   : iree_string_view_empty(),
      out_model->kind == LOOM_SERVICE_KIND_TEXT ? out_model->text.image.prepare
                                                : iree_string_view_empty(),
      out_model->kind == LOOM_SERVICE_KIND_TEXT ? out_model->text.image.control
                                                : iree_string_view_empty(),
      out_model->kind == LOOM_SERVICE_KIND_TEXT ? out_model->text.image.assets
                                                : iree_string_view_empty()};
  for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(paths); ++i) {
    if (paths[i].size && !loom_runtime_path_is_absolute(paths[i])) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "relative model paths require base_directory");
    }
  }
  for (iree_host_size_t i = 0; i < out_model->sources.count; ++i) {
    if (!loom_runtime_path_is_absolute(out_model->sources.values[i])) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "relative source paths require base_directory");
    }
  }
  return iree_ok_status();
}

iree_status_t loom_serve_model_configuration_initialize(
    iree_string_view_t json, iree_string_view_t document_directory,
    loom_runtime_package_t* package, iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model) {
  iree_status_t status = loom_serve_model_configuration_model_parse(
      json, document_directory, package, NULL, host_allocator, out_model);
  if (!iree_status_is_ok(status)) {
    loom_serve_model_configuration_deinitialize(out_model);
  }
  return status;
}

iree_status_t loom_serve_model_configuration_resolve(
    const loom_serve_model_configuration_t* model,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model) {
  *out_model = (loom_serve_model_configuration_t){0};
  loom_runtime_sources_t* sources = NULL;
  IREE_RETURN_IF_ERROR(
      loom_runtime_sources_resolve(&model->sources, host_allocator, &sources));
  iree_status_t status = loom_serve_model_configuration_model_parse(
      model->document, iree_string_view_empty(), NULL, sources, host_allocator,
      out_model);
  loom_runtime_sources_free(sources, host_allocator);
  if (iree_status_is_ok(status)) {
    out_model->device_index = model->device_index;
    out_model->pool_index = model->pool_index;
    out_model->state_pool_index = model->state_pool_index;
    if (!out_model->device.size && model->device.size) {
      char* name = NULL;
      status = iree_allocator_clone(
          host_allocator,
          iree_make_const_byte_span(model->device.data, model->device.size),
          (void**)&name);
      out_model->device = iree_make_string_view(name, model->device.size);
    }
    if (iree_status_is_ok(status) && !out_model->pool.size &&
        model->pool.size) {
      char* name = NULL;
      status = iree_allocator_clone(
          host_allocator,
          iree_make_const_byte_span(model->pool.data, model->pool.size),
          (void**)&name);
      out_model->pool = iree_make_string_view(name, model->pool.size);
    }
    // The exchange set travels with the storage owner: both are bindings the
    // registration resolved before the card was, and a resolved declaration
    // that lost one would qualify its ring against the wrong pools.
    if (iree_status_is_ok(status) && !out_model->ring_pool.size &&
        model->ring_pool.size) {
      char* name = NULL;
      status =
          iree_allocator_clone(host_allocator,
                               iree_make_const_byte_span(model->ring_pool.data,
                                                         model->ring_pool.size),
                               (void**)&name);
      out_model->ring_pool = iree_make_string_view(name, model->ring_pool.size);
    }
    if (iree_status_is_ok(status) && !out_model->state_pool.size &&
        model->state_pool.size) {
      char* name = NULL;
      status = iree_allocator_clone(
          host_allocator,
          iree_make_const_byte_span(model->state_pool.data,
                                    model->state_pool.size),
          (void**)&name);
      out_model->state_pool =
          iree_make_string_view(name, model->state_pool.size);
    }
  }
  if (!iree_status_is_ok(status)) {
    loom_serve_model_configuration_deinitialize(out_model);
  }
  return status;
}

// A direct card uses its selected name and preset as an ordinary deployment.
static iree_status_t loom_serve_model_card_declaration(
    const loom_model_selection_t* selection, iree_string_view_t filename,
    iree_string_view_t directory, iree_string_builder_t* builder) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(builder, &stream);
  loom_json_object_writer_t deployment, reference, definition;
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &deployment));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &deployment, IREE_SV("base_directory"), directory));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &deployment, IREE_SV("name"), selection->model_id));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&deployment, IREE_SV("model")));
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &reference));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &reference, IREE_SV("path"), filename));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &reference, IREE_SV("preset"), selection->selector.preset));
  IREE_RETURN_IF_ERROR(loom_json_object_end(&reference));
  IREE_RETURN_IF_ERROR(
      loom_json_object_begin_field(&deployment, IREE_SV("definition")));
  IREE_RETURN_IF_ERROR(loom_json_object_begin(&stream, &definition));
  IREE_RETURN_IF_ERROR(loom_json_object_write_string_field(
      &definition, IREE_SV("kind"), selection->kind));
  IREE_RETURN_IF_ERROR(loom_json_object_end(&definition));
  return loom_json_object_end(&deployment);
}

static iree_status_t loom_serve_model_configuration_card(
    iree_string_view_t json, iree_string_view_t directory,
    iree_string_view_t filename, iree_string_view_t preset,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model) {
  *out_model =
      (loom_serve_model_configuration_t){.host_allocator = host_allocator,
                                         .device_index = IREE_HOST_SIZE_MAX,
                                         .pool_index = IREE_HOST_SIZE_MAX,
                                         .pending_requests = 32};
  const loom_model_selector_t selector = {.preset = preset};
  loom_model_card_t* card = NULL;
  iree_status_t status =
      loom_model_card_parse(json, &selector, host_allocator, &card);
  if (iree_status_is_ok(status)) {
    const loom_runtime_sources_t sources = {.base_directory = directory,
                                            .card = card};
    status = loom_runtime_sources_clone(&sources, host_allocator,
                                        &out_model->resolved_sources);
  }
  if (iree_status_is_ok(status)) {
    out_model->sources = *out_model->resolved_sources;
    const iree_string_view_t identity =
        loom_model_card_selection(card)->model_id;
    status = loom_serve_model_configuration_validate_name(identity);
    if (iree_status_is_ok(status)) {
      char* name = NULL;
      status = iree_allocator_clone(
          host_allocator,
          iree_make_const_byte_span(identity.data, identity.size),
          (void**)&name);
      if (iree_status_is_ok(status)) {
        out_model->name = iree_make_string_view(name, identity.size);
      }
    }
  }
  if (iree_status_is_ok(status)) {
    status = loom_serve_model_configuration_definition_parse(
        IREE_SV("{}"), out_model, host_allocator);
  }
  if (iree_status_is_ok(status)) {
    iree_string_builder_t builder;
    iree_string_builder_initialize(host_allocator, &builder);
    status = loom_serve_model_card_declaration(loom_model_card_selection(card),
                                               filename, directory, &builder);
    if (iree_status_is_ok(status)) {
      out_model->document = iree_string_builder_view(&builder);
      out_model->document.data = iree_string_builder_take_storage(&builder);
    }
    iree_string_builder_deinitialize(&builder);
  }
  loom_model_card_release(card);
  if (!iree_status_is_ok(status)) {
    loom_serve_model_configuration_deinitialize(out_model);
  }
  return status;
}

iree_status_t loom_serve_model_configuration_load(
    iree_string_view_t path, iree_string_view_t preset,
    iree_allocator_t host_allocator,
    loom_serve_model_configuration_t* out_model) {
  *out_model = (loom_serve_model_configuration_t){0};
  iree_io_file_contents_t* contents = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_read(path, host_allocator, &contents));
  char* base = NULL;
  const iree_string_view_t json =
      iree_make_string_view((const char*)contents->const_buffer.data,
                            contents->const_buffer.data_length);
  // Probe on a cursor so the selected parser still sees the whole file.
  // Portable cards must reject even a leading JSONC comment.
  iree_string_view_t object = json;
  iree_string_view_t revision = iree_string_view_empty();
  iree_status_t status = loom_serve_configuration_absolute_base(
      iree_file_path_dirname(path), host_allocator, &base);
  if (iree_status_is_ok(status)) {
    status = iree_json_consume_insignificant(&object);
  }
  if (iree_status_is_ok(status)) {
    status = iree_json_try_lookup_object_value(
        object, IREE_SV("schema_version"), &revision);
  }
  if (iree_status_is_ok(status)) {
    const iree_string_view_t directory = iree_make_cstring_view(base);
    if (revision.data) {
      status = loom_serve_model_configuration_card(
          json, directory, iree_file_path_basename(path), preset,
          host_allocator, out_model);
    } else if (preset.size) {
      status = iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT,
          "--preset requires a model card; a deployment selects model.preset");
    } else {
      status = loom_serve_model_configuration_initialize(
          json, directory, NULL, host_allocator, out_model);
    }
  }
  iree_allocator_free(host_allocator, base);
  iree_io_file_contents_free(contents);
  return status;
}

typedef struct loom_serve_catalog_reader_t {
  // Owns the configuration array and each successfully decoded declaration.
  iree_allocator_t allocator;
  // Entries up to count are initialized and owned by the reader.
  loom_serve_model_configuration_t* entries;
  // Number of initialized entries, including during failure cleanup.
  iree_host_size_t count;
} loom_serve_catalog_reader_t;

static iree_status_t loom_serve_catalog_read_entry(void* self,
                                                   iree_host_size_t index,
                                                   iree_json_value_type_t type,
                                                   iree_string_view_t value) {
  loom_serve_catalog_reader_t* reader = self;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "models[%zu] must be a deployment object", index);
  }
  IREE_RETURN_IF_ERROR(loom_serve_model_configuration_initialize(
                           value, iree_string_view_empty(), NULL,
                           reader->allocator, &reader->entries[index]),
                       "models[%zu]", index);
  ++reader->count;
  return iree_ok_status();
}

static iree_status_t loom_serve_catalog_parse(
    iree_string_view_t json, iree_host_size_t capacity,
    loom_serve_catalog_reader_t* reader) {
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&json, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&json));
  if (json.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing model catalog JSON");
  }
  loom_serve_model_configuration_field_t fields[] = {
      {"schema_version", IREE_JSON_VALUE_TYPE_NUMBER},
      {"models", IREE_JSON_VALUE_TYPE_ARRAY}};
  loom_serve_model_configuration_fields_t context = {IREE_ARRAYSIZE(fields),
                                                     fields};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_serve_model_configuration_field_visit, &context));
  if (!iree_string_view_equal(fields[0].value, IREE_SV("1")) ||
      !fields[1].value.data) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model catalog requires schema_version 1 and a models array");
  }
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(fields[1].value, &count));
  if (count > capacity) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "startup models exceed model_capacity");
  }
  if (!count) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(reader->allocator, count,
                                                   sizeof(*reader->entries),
                                                   (void**)&reader->entries));
  return iree_json_enumerate_array_typed(fields[1].value,
                                         loom_serve_catalog_read_entry, reader);
}

iree_status_t loom_serve_model_catalog_load(
    iree_string_view_t path, iree_host_size_t capacity,
    iree_allocator_t allocator, iree_host_size_t* out_count,
    loom_serve_model_configuration_t** out_entries) {
  *out_count = 0;
  *out_entries = NULL;
  iree_io_file_contents_t* contents = NULL;
  IREE_RETURN_IF_ERROR(iree_io_file_contents_read(path, allocator, &contents));
  loom_serve_catalog_reader_t reader = {.allocator = allocator};
  iree_status_t status = loom_serve_catalog_parse(
      iree_make_string_view((const char*)contents->const_buffer.data,
                            contents->const_buffer.data_length),
      capacity, &reader);
  iree_io_file_contents_free(contents);
  if (iree_status_is_ok(status)) {
    *out_count = reader.count;
    *out_entries = reader.entries;
  } else {
    for (iree_host_size_t i = 0; i < reader.count; ++i) {
      loom_serve_model_configuration_deinitialize(&reader.entries[i]);
    }
    iree_allocator_free(allocator, reader.entries);
  }
  return status;
}

iree_status_t loom_serve_model_configuration_resolve_device(
    const loom_serve_model_configuration_t* model,
    iree_string_view_list_t device_names, iree_host_size_t* out_device_index) {
  if (!model->device.size) {
    if (device_names.count != 1) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "model '%.*s' requires an explicit device "
                              "name for a %zu-device group",
                              (int)model->name.size, model->name.data,
                              device_names.count);
    }
    *out_device_index = 0;
    return iree_ok_status();
  }
  for (iree_host_size_t i = 0; i < device_names.count; ++i) {
    if (iree_string_view_equal(model->device, device_names.values[i])) {
      *out_device_index = i;
      return iree_ok_status();
    }
  }
  return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                          "model '%.*s' selects unknown device '%.*s'",
                          (int)model->name.size, model->name.data,
                          (int)model->device.size, model->device.data);
}

iree_status_t loom_serve_model_configuration_resolve_pool(
    const loom_serve_model_configuration_t* model, iree_host_size_t pool_count,
    const loom_runtime_pool_binding_t* pools, iree_host_size_t device_index,
    iree_host_size_t* out_pool_index) {
  iree_host_size_t owners = 0;
  iree_host_size_t index = pool_count;
  for (iree_host_size_t i = 0; i < pool_count; ++i) {
    if (model->pool.size ? iree_string_view_equal(model->pool, pools[i].name)
                         : !pools[i].region) {
      index = owners++ ? index : i;
    }
  }
  if (!model->pool.size && owners != 1) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model '%.*s' requires an explicit pool name "
                            "with %zu configured pools",
                            (int)model->name.size, model->name.data, owners);
  }
  if (index == pool_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "model '%.*s' selects unknown pool '%.*s'",
                            (int)model->name.size, model->name.data,
                            (int)model->pool.size, model->pool.data);
  }
  if (pools[index].region) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "pool '%.*s' is a fixed state region; model '%.*s' names it as "
        "'state_pool', and 'pool' holds weights and workspace",
        (int)pools[index].name.size, pools[index].name.data,
        (int)model->name.size, model->name.data);
  }
  if (!(pools[index].device_mask & (UINT64_C(1) << device_index))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "pool '%.*s' does not include model '%.*s' execution device",
        (int)pools[index].name.size, pools[index].name.data,
        (int)model->name.size, model->name.data);
  }
  *out_pool_index = index;
  return iree_ok_status();
}

iree_status_t loom_serve_model_configuration_resolve_state_pool(
    const loom_serve_model_configuration_t* model, iree_host_size_t pool_count,
    const loom_runtime_pool_binding_t* pools, iree_host_size_t device_index,
    iree_host_size_t* out_pool_index) {
  *out_pool_index = IREE_HOST_SIZE_MAX;
  if (model->kind != LOOM_SERVICE_KIND_TEXT &&
      model->kind != LOOM_SERVICE_KIND_SEQUENCE) {
    return iree_ok_status();
  }
  iree_host_size_t regions = 0;
  iree_host_size_t index = pool_count;
  for (iree_host_size_t i = 0; i < pool_count; ++i) {
    if (model->state_pool.size
            ? iree_string_view_equal(model->state_pool, pools[i].name)
            : pools[i].region &&
                  (pools[i].device_mask & (UINT64_C(1) << device_index))) {
      index = regions++ ? index : i;
    }
  }
  if (!model->state_pool.size && regions != 1) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model '%.*s' requires 'state_pool', the fixed pool with memory_bytes "
        "holding its K/V state; %zu such pools include its device",
        (int)model->name.size, model->name.data, regions);
  }
  if (index == pool_count) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "model '%.*s' selects unknown state_pool '%.*s'", (int)model->name.size,
        model->name.data, (int)model->state_pool.size, model->state_pool.data);
  }
  if (!pools[index].region) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "state_pool '%.*s' must use \"pool_backing\":\"fixed\" and set "
        "memory_bytes, the size of the K/V region committed at load",
        (int)pools[index].name.size, pools[index].name.data);
  }
  if (!(pools[index].device_mask & (UINT64_C(1) << device_index))) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "state_pool '%.*s' does not include model '%.*s' execution device",
        (int)pools[index].name.size, pools[index].name.data,
        (int)model->name.size, model->name.data);
  }
  *out_pool_index = index;
  return iree_ok_status();
}

iree_status_t loom_serve_text_configuration_resolve_spill(
    const loom_serve_text_configuration_t* text, iree_string_view_t name,
    iree_host_size_t shard_index, uint64_t host_memory_bytes, uint64_t identity,
    loom_runtime_snapshot_store_options_t* out_options) {
  *out_options = (loom_runtime_snapshot_store_options_t){0};
  if (!text->spill_directory.size) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(
      loom_runtime_spill_directory_validate(text->spill_directory));
  const uint64_t reported_host_memory =
      text->spill_ram_bytes_set ? 0 : host_memory_bytes;
  uint64_t budget = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_spill_resolve_ram_budget(
      (uint32_t)text->spill_ram_percent, text->spill_ram_bytes_set,
      text->spill_ram_bytes, reported_host_memory, &budget));
  uint64_t filesystem_bytes = 0;
  if (!text->spill_disk_bytes_set) {
    IREE_RETURN_IF_ERROR(
        loom_runtime_spill_filesystem_query(text->spill_directory,
                                            &filesystem_bytes),
        "unable to size the disk budget; set 'spill_disk_bytes' explicitly");
  }
  uint64_t disk_budget = 0;
  IREE_RETURN_IF_ERROR(loom_runtime_spill_resolve_ram_budget(
      (uint32_t)text->spill_disk_percent, text->spill_disk_bytes_set,
      text->spill_disk_bytes, filesystem_bytes, &disk_budget));
  if (!disk_budget) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "a spill directory needs a nonzero disk budget");
  }
  *out_options = (loom_runtime_snapshot_store_options_t){
      .directory = text->spill_directory,
      .prefix = text->spill_file_prefix.size ? text->spill_file_prefix : name,
      .shard = (uint32_t)shard_index,
      .identity = identity,
      .ram_budget_bytes = budget,
      .disk_budget_bytes = disk_budget,
      .host_memory_bytes = reported_host_memory,
  };
  IREE_RETURN_IF_ERROR(loom_runtime_spill_prefix_validate(out_options->prefix),
                       "spill file prefix from the deployment name");
  return iree_ok_status();
}
