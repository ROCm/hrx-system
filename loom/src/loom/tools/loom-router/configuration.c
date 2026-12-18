// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/configuration.h"

#include <inttypes.h>
#include <math.h>
#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "iree/io/file_contents.h"

typedef enum loom_router_configuration_field_e {
  LOOM_ROUTER_FIELD_LISTEN = 0,
  LOOM_ROUTER_FIELD_INSTANCES,
  LOOM_ROUTER_FIELD_TOKEN_SCALE,
  LOOM_ROUTER_FIELD_MAX_SKEW,
  LOOM_ROUTER_FIELD_REPREFILL_TOKENS,
  LOOM_ROUTER_FIELD_AFFINITY_CAPACITY,
  LOOM_ROUTER_FIELD_TIMEOUT_MS,
  LOOM_ROUTER_FIELD_COOLOFF_MS,
  LOOM_ROUTER_FIELD_PROBE_INTERVAL_MS,
  LOOM_ROUTER_FIELD_CONNECTIONS,
  LOOM_ROUTER_FIELD_COUNT,
} loom_router_configuration_field_t;

static const char* const loom_router_configuration_field_names[] = {
    "listen",      "instances",        "token_scale",
    "max_skew",    "reprefill_tokens", "affinity_capacity",
    "timeout_ms",  "cooloff_ms",       "probe_interval_ms",
    "connections",
};

typedef struct loom_router_configuration_integer_t {
  int64_t minimum;
  int64_t maximum;
  int64_t default_value;
} loom_router_configuration_integer_t;

static const loom_router_configuration_integer_t
    loom_router_configuration_integers[] = {
        [LOOM_ROUTER_FIELD_MAX_SKEW] = {0, INT32_MAX, 2},
        [LOOM_ROUTER_FIELD_REPREFILL_TOKENS] = {0, INT64_MAX / 2, 4096},
        [LOOM_ROUTER_FIELD_AFFINITY_CAPACITY] = {1, 1 << 24, 10000},
        [LOOM_ROUTER_FIELD_TIMEOUT_MS] = {1, INT64_MAX / 1000000, 600000},
        [LOOM_ROUTER_FIELD_COOLOFF_MS] = {0, INT64_MAX / 1000000, 10000},
        [LOOM_ROUTER_FIELD_PROBE_INTERVAL_MS] = {1, INT64_MAX / 1000000, 1000},
        [LOOM_ROUTER_FIELD_CONNECTIONS] = {1, 4096, 64},
};

typedef struct loom_router_configuration_parser_t {
  // Output under construction; deinitialization owns partial storage.
  loom_router_configuration_t* configuration;
  // Next unused byte of input-sized decoded string storage.
  char* next_string;
  // Raw values by field; null data marks omission.
  iree_string_view_t fields[LOOM_ROUTER_FIELD_COUNT];
} loom_router_configuration_parser_t;

static iree_status_t loom_router_configuration_string(
    loom_router_configuration_parser_t* parser, iree_string_view_t escaped,
    iree_string_view_t* out_value) {
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(escaped, escaped.size,
                                                 parser->next_string, &length));
  const iree_string_view_t value =
      iree_make_string_view(parser->next_string, length);
  if (!length || memchr(value.data, 0, length) ||
      !iree_unicode_utf8_validate(value)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "must be a nonempty UTF-8 string without NUL");
  }
  parser->next_string += length;
  *out_value = value;
  return iree_ok_status();
}

static iree_status_t loom_router_configuration_root(void* self,
                                                    iree_string_view_t key,
                                                    iree_json_value_type_t type,
                                                    iree_string_view_t value) {
  loom_router_configuration_parser_t* parser = self;
  iree_host_size_t i = 0;
  while (i < LOOM_ROUTER_FIELD_COUNT &&
         !iree_string_view_equal(
             key, iree_make_cstring_view(
                      loom_router_configuration_field_names[i]))) {
    ++i;
  }
  if (i == LOOM_ROUTER_FIELD_COUNT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unknown router configuration field '%.*s'",
                            (int)key.size, key.data);
  }
  const iree_json_value_type_t expected_type =
      i == LOOM_ROUTER_FIELD_LISTEN      ? IREE_JSON_VALUE_TYPE_STRING
      : i == LOOM_ROUTER_FIELD_INSTANCES ? IREE_JSON_VALUE_TYPE_ARRAY
                                         : IREE_JSON_VALUE_TYPE_NUMBER;
  if (parser->fields[i].data || type != expected_type) {
    return iree_make_status(
        IREE_STATUS_INVALID_ARGUMENT,
        "duplicate or wrongly typed router configuration field '%s'",
        loom_router_configuration_field_names[i]);
  }
  parser->fields[i] = value;
  return iree_ok_status();
}

static iree_status_t loom_router_configuration_integer(
    const loom_router_configuration_parser_t* parser,
    loom_router_configuration_field_t field, int64_t* out_value) {
  const loom_router_configuration_integer_t range =
      loom_router_configuration_integers[field];
  const iree_string_view_t value = parser->fields[field];
  if (!value.data) {
    *out_value = range.default_value;
    return iree_ok_status();
  }
  iree_status_t status = iree_json_parse_int64(value, out_value);
  if (iree_status_is_ok(status) &&
      (*out_value < range.minimum || *out_value > range.maximum)) {
    status = iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "router configuration field '%s' must be an "
                            "integer in [%" PRId64 ", %" PRId64 "]",
                            loom_router_configuration_field_names[field],
                            range.minimum, range.maximum);
  }
  return iree_ok_status();
}

static iree_status_t loom_router_configuration_positive_number(
    iree_string_view_t value, double* out_value) {
  iree_status_t status = iree_json_parse_double(value, out_value);
  if (iree_status_is_ok(status) && (!isfinite(*out_value) || *out_value <= 0)) {
    status = iree_status_from_code(IREE_STATUS_OUT_OF_RANGE);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "must be a positive finite number");
  }
  return iree_ok_status();
}

typedef struct loom_router_instance_parser_t {
  // Shared decoder owning string storage.
  loom_router_configuration_parser_t* parser;
  // Instance under construction.
  loom_router_instance_configuration_t* instance;
  // Position in the instances array, reported by every error.
  iree_host_size_t index;
  // Raw values for name, address, models and weight.
  iree_string_view_t values[4];
} loom_router_instance_parser_t;

static const char* const loom_router_instance_field_names[] = {
    "name", "address", "models", "weight"};

static iree_status_t loom_router_instance_field(void* self,
                                                iree_string_view_t key,
                                                iree_json_value_type_t type,
                                                iree_string_view_t value) {
  loom_router_instance_parser_t* entry = self;
  iree_host_size_t i = 0;
  while (
      i < IREE_ARRAYSIZE(loom_router_instance_field_names) &&
      !iree_string_view_equal(
          key, iree_make_cstring_view(loom_router_instance_field_names[i]))) {
    ++i;
  }
  if (i == IREE_ARRAYSIZE(loom_router_instance_field_names)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "instances[%zu]: unknown field '%.*s'",
                            entry->index, (int)key.size, key.data);
  }
  const iree_json_value_type_t expected_type =
      i < 2    ? IREE_JSON_VALUE_TYPE_STRING
      : i == 2 ? IREE_JSON_VALUE_TYPE_ARRAY
               : IREE_JSON_VALUE_TYPE_NUMBER;
  if (entry->values[i].data || type != expected_type) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "instances[%zu]: duplicate or wrongly typed field "
                            "'%s'",
                            entry->index, loom_router_instance_field_names[i]);
  }
  entry->values[i] = value;
  return iree_ok_status();
}

static iree_status_t loom_router_instance_model(void* self,
                                                iree_host_size_t index,
                                                iree_json_value_type_t type,
                                                iree_string_view_t value) {
  loom_router_instance_parser_t* entry = self;
  loom_router_instance_configuration_t* instance = entry->instance;
  iree_string_view_t* models = (iree_string_view_t*)instance->models.values;
  iree_status_t status =
      type == IREE_JSON_VALUE_TYPE_STRING
          ? loom_router_configuration_string(entry->parser, value,
                                             &models[index])
          : iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "must be a string");
  for (iree_host_size_t i = 0; i < index && iree_status_is_ok(status); ++i) {
    if (iree_string_view_equal(models[i], models[index])) {
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT, "is a duplicate");
    }
  }
  if (iree_status_is_ok(status)) {
    instance->models.count = index + 1;
  }
  return iree_status_annotate_f(status, "instances[%zu] field 'models'[%zu]",
                                entry->index, index);
}

static iree_status_t loom_router_instance_decode(
    loom_router_instance_parser_t* entry) {
  loom_router_configuration_t* configuration = entry->parser->configuration;
  loom_router_instance_configuration_t* instance = entry->instance;
  for (iree_host_size_t i = 0; i < 2; ++i) {
    if (!entry->values[i].data) {
      return iree_make_status(
          IREE_STATUS_INVALID_ARGUMENT, "instances[%zu]: missing field '%s'",
          entry->index, loom_router_instance_field_names[i]);
    }
  }
  IREE_RETURN_IF_ERROR(loom_router_configuration_string(
                           entry->parser, entry->values[0], &instance->name),
                       "instances[%zu] field 'name'", entry->index);
  for (iree_host_size_t i = 0; i < entry->index; ++i) {
    if (iree_string_view_equal(configuration->instances[i].name,
                               instance->name)) {
      return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                              "instances[%zu] field 'name': duplicate "
                              "instance name '%.*s'",
                              entry->index, (int)instance->name.size,
                              instance->name.data);
    }
  }
  IREE_RETURN_IF_ERROR(
      loom_router_configuration_string(entry->parser, entry->values[1],
                                       &instance->address_text),
      "instances[%zu] field 'address'", entry->index);
  IREE_RETURN_IF_ERROR(iree_async_address_from_string(instance->address_text,
                                                      &instance->address),
                       "instances[%zu] field 'address'", entry->index);
  instance->weight = 1;
  if (entry->values[3].data) {
    IREE_RETURN_IF_ERROR(loom_router_configuration_positive_number(
                             entry->values[3], &instance->weight),
                         "instances[%zu] field 'weight'", entry->index);
  }
  if (!entry->values[2].data) {
    return iree_ok_status();
  }
  iree_host_size_t model_count = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(entry->values[2], &model_count));
  if (!model_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "instances[%zu] field 'models' must name at least "
                            "one model; omit it to learn models from probes",
                            entry->index);
  }
  iree_string_view_t* models = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc_array(configuration->host_allocator, model_count,
                                  sizeof(*models), (void**)&models));
  instance->models.values = models;
  iree_status_t status = iree_json_enumerate_array_typed(
      entry->values[2], loom_router_instance_model, entry);
  if (!iree_status_is_ok(status)) {
    iree_allocator_free(configuration->host_allocator, models);
    instance->models = (iree_string_view_list_t){0};
  }
  return status;
}

static iree_status_t loom_router_configuration_instance(
    void* self, iree_host_size_t index, iree_json_value_type_t type,
    iree_string_view_t value) {
  loom_router_configuration_parser_t* parser = self;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "instances[%zu] must be an object", index);
  }
  loom_router_instance_parser_t entry = {
      .parser = parser,
      .instance = &parser->configuration->instances[index],
      .index = index,
  };
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      value, loom_router_instance_field, &entry));
  IREE_RETURN_IF_ERROR(loom_router_instance_decode(&entry));
  parser->configuration->instance_count = index + 1;
  return iree_ok_status();
}

static iree_status_t loom_router_configuration_decode(
    loom_router_configuration_parser_t* parser) {
  loom_router_configuration_t* configuration = parser->configuration;
  if (!parser->fields[LOOM_ROUTER_FIELD_LISTEN].data) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "router configuration requires 'listen'");
  }
  IREE_RETURN_IF_ERROR(loom_router_configuration_string(
                           parser, parser->fields[LOOM_ROUTER_FIELD_LISTEN],
                           &configuration->listen),
                       "router configuration field 'listen'");
  iree_async_address_t listen_address;
  IREE_RETURN_IF_ERROR(
      iree_async_address_from_string(configuration->listen, &listen_address),
      "router configuration field 'listen'");
  int64_t values[LOOM_ROUTER_FIELD_COUNT] = {0};
  for (int field = LOOM_ROUTER_FIELD_MAX_SKEW; field < LOOM_ROUTER_FIELD_COUNT;
       ++field) {
    IREE_RETURN_IF_ERROR(loom_router_configuration_integer(
        parser, (loom_router_configuration_field_t)field, &values[field]));
  }
  configuration->policy = (loom_router_policy_t){
      .max_skew = values[LOOM_ROUTER_FIELD_MAX_SKEW],
      .reprefill_tokens = values[LOOM_ROUTER_FIELD_REPREFILL_TOKENS],
      .token_scale = 8192,
  };
  if (parser->fields[LOOM_ROUTER_FIELD_TOKEN_SCALE].data) {
    IREE_RETURN_IF_ERROR(loom_router_configuration_positive_number(
                             parser->fields[LOOM_ROUTER_FIELD_TOKEN_SCALE],
                             &configuration->policy.token_scale),
                         "router configuration field 'token_scale'");
  }
  configuration->affinity_capacity =
      (iree_host_size_t)values[LOOM_ROUTER_FIELD_AFFINITY_CAPACITY];
  configuration->timeout = values[LOOM_ROUTER_FIELD_TIMEOUT_MS] * 1000000;
  configuration->cooloff = values[LOOM_ROUTER_FIELD_COOLOFF_MS] * 1000000;
  configuration->probe_interval =
      values[LOOM_ROUTER_FIELD_PROBE_INTERVAL_MS] * 1000000;
  configuration->connections =
      (iree_host_size_t)values[LOOM_ROUTER_FIELD_CONNECTIONS];
  const iree_string_view_t instances =
      parser->fields[LOOM_ROUTER_FIELD_INSTANCES];
  iree_host_size_t instance_count = 0;
  if (instances.data) {
    IREE_RETURN_IF_ERROR(iree_json_array_length(instances, &instance_count));
  }
  if (!instance_count) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "router configuration field 'instances' must list "
                            "at least one instance");
  }
  IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
      configuration->host_allocator, instance_count,
      sizeof(*configuration->instances), (void**)&configuration->instances));
  memset(configuration->instances, 0,
         instance_count * sizeof(*configuration->instances));
  return iree_json_enumerate_array_typed(
      instances, loom_router_configuration_instance, parser);
}

iree_status_t loom_router_configuration_initialize(
    iree_string_view_t json, iree_allocator_t host_allocator,
    loom_router_configuration_t* out_configuration) {
  *out_configuration = (loom_router_configuration_t){0};
  const iree_host_size_t storage_size = json.size;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&json, &object));
  IREE_RETURN_IF_ERROR(iree_json_consume_insignificant(&json));
  if (json.size) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "trailing router configuration JSON");
  }
  loom_router_configuration_parser_t parser = {.configuration =
                                                   out_configuration};
  IREE_RETURN_IF_ERROR(iree_json_enumerate_object_typed(
      object, loom_router_configuration_root, &parser));
  out_configuration->host_allocator = host_allocator;
  iree_status_t status = iree_allocator_malloc(
      host_allocator, storage_size, (void**)&out_configuration->strings);
  if (iree_status_is_ok(status)) {
    parser.next_string = out_configuration->strings;
    status = loom_router_configuration_decode(&parser);
  }
  if (!iree_status_is_ok(status)) {
    loom_router_configuration_deinitialize(out_configuration);
  }
  return status;
}

iree_status_t loom_router_configuration_load(
    iree_string_view_t path, iree_allocator_t host_allocator,
    loom_router_configuration_t* out_configuration) {
  *out_configuration = (loom_router_configuration_t){0};
  iree_io_file_contents_t* contents = NULL;
  IREE_RETURN_IF_ERROR(
      iree_io_file_contents_read(path, host_allocator, &contents));
  iree_status_t status = loom_router_configuration_initialize(
      iree_make_string_view((const char*)contents->const_buffer.data,
                            contents->const_buffer.data_length),
      host_allocator, out_configuration);
  iree_io_file_contents_free(contents);
  return iree_status_annotate_f(status, "router configuration '%.*s'",
                                (int)path.size, path.data);
}

void loom_router_configuration_deinitialize(
    loom_router_configuration_t* configuration) {
  for (iree_host_size_t i = 0; i < configuration->instance_count; ++i) {
    iree_allocator_free(configuration->host_allocator,
                        (void*)configuration->instances[i].models.values);
  }
  iree_allocator_free(configuration->host_allocator, configuration->instances);
  iree_allocator_free(configuration->host_allocator, configuration->strings);
  memset(configuration, 0, sizeof(*configuration));
}
