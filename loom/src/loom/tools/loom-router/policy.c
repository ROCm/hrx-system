// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "loom/tools/loom-router/policy.h"

#include <string.h>

#include "iree/base/internal/json.h"
#include "iree/base/internal/unicode.h"
#include "loom/util/digest.h"
#include "loom/util/json.h"

double loom_router_load(const loom_router_policy_t* policy,
                        const loom_router_instance_view_t* view) {
  return ((double)view->pending + (double)view->tokens / policy->token_scale) /
         view->weight;
}

static bool loom_router_is_candidate(const loom_router_instance_view_t* view,
                                     bool any_healthy) {
  return view->eligible && (view->healthy || !any_healthy);
}

static iree_host_size_t loom_router_least_loaded(
    const loom_router_policy_t* policy,
    const loom_router_instance_view_t* views, iree_host_size_t count,
    bool any_healthy, iree_host_size_t excluded) {
  iree_host_size_t best = LOOM_ROUTER_NO_HOME;
  double best_load = 0;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (i == excluded || !loom_router_is_candidate(&views[i], any_healthy)) {
      continue;
    }
    const double load = loom_router_load(policy, &views[i]);
    if (best == LOOM_ROUTER_NO_HOME || load < best_load) {
      best = i;
      best_load = load;
    }
  }
  return best;
}

loom_router_placement_t loom_router_place(
    const loom_router_policy_t* policy,
    const loom_router_instance_view_t* views, iree_host_size_t count,
    iree_host_size_t home, int64_t tokens, bool movable) {
  bool any_healthy = false;
  for (iree_host_size_t i = 0; i < count; ++i) {
    any_healthy |= views[i].eligible && views[i].healthy;
  }
  if (home >= count) {
    return (loom_router_placement_t){
        loom_router_least_loaded(policy, views, count, any_healthy,
                                 LOOM_ROUTER_NO_HOME),
        LOOM_ROUTER_PLACEMENT_NEW};
  }
  if (!loom_router_is_candidate(&views[home], any_healthy)) {
    return (loom_router_placement_t){
        loom_router_least_loaded(policy, views, count, any_healthy,
                                 LOOM_ROUTER_NO_HOME),
        LOOM_ROUTER_PLACEMENT_HOME_DOWN};
  }
  const iree_host_size_t other =
      loom_router_least_loaded(policy, views, count, any_healthy, home);
  if (other != LOOM_ROUTER_NO_HOME && movable &&
      tokens < policy->reprefill_tokens) {
    const double skew = (double)views[home].pending / views[home].weight -
                        (double)views[other].pending / views[other].weight;
    if (skew > (double)policy->max_skew) {
      return (loom_router_placement_t){other, LOOM_ROUTER_PLACEMENT_SKEW_MOVE};
    }
  }
  return (loom_router_placement_t){home, LOOM_ROUTER_PLACEMENT_AFFINITY};
}

static bool loom_router_fallback_precedes(
    const loom_router_policy_t* policy,
    const loom_router_instance_view_t* views, iree_host_size_t lhs,
    iree_host_size_t rhs) {
  if (views[lhs].healthy != views[rhs].healthy) {
    return views[lhs].healthy;
  }
  const double lhs_load = loom_router_load(policy, &views[lhs]);
  const double rhs_load = loom_router_load(policy, &views[rhs]);
  return lhs_load != rhs_load ? lhs_load < rhs_load : lhs < rhs;
}

iree_host_size_t loom_router_fallback_order(
    const loom_router_policy_t* policy,
    const loom_router_instance_view_t* views, iree_host_size_t count,
    iree_host_size_t first, iree_host_size_t* out_order) {
  iree_host_size_t length = 0;
  out_order[length++] = first;
  for (iree_host_size_t i = 0; i < count; ++i) {
    if (i == first || !views[i].eligible) {
      continue;
    }
    iree_host_size_t position = length++;
    while (position > 1 && loom_router_fallback_precedes(
                               policy, views, i, out_order[position - 1])) {
      out_order[position] = out_order[position - 1];
      --position;
    }
    out_order[position] = i;
  }
  return length;
}

typedef struct loom_router_json_field_t {
  // Raw key matched exactly, without unescaping.
  iree_string_view_t key;
  iree_json_value_type_t type;
  // Raw value; strings exclude their quotes.
  iree_string_view_t value;
  bool found;
} loom_router_json_field_t;

static iree_status_t loom_router_json_field_visit(void* self,
                                                  iree_string_view_t key,
                                                  iree_json_value_type_t type,
                                                  iree_string_view_t value) {
  loom_router_json_field_t* field = self;
  if (!iree_string_view_equal(key, field->key)) {
    return iree_ok_status();
  }
  field->type = type;
  field->value = value;
  field->found = true;
  return iree_status_from_code(IREE_STATUS_CANCELLED);
}

static iree_status_t loom_router_json_field(
    iree_string_view_t object, const char* key,
    loom_router_json_field_t* out_field) {
  *out_field = (loom_router_json_field_t){.key = iree_make_cstring_view(key)};
  return iree_json_enumerate_object_typed(object, loom_router_json_field_visit,
                                          out_field);
}

static iree_status_t loom_router_append_unescaped(
    iree_string_builder_t* builder, iree_string_view_t escaped) {
  char* buffer = NULL;
  iree_host_size_t capacity = 0;
  IREE_RETURN_IF_ERROR(iree_string_builder_reserve_for_append(
      builder, escaped.size, &buffer, &capacity));
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(
      iree_json_unescape_string(escaped, capacity, buffer, &length));
  iree_string_builder_commit_append(builder, length);
  return iree_ok_status();
}

static iree_status_t loom_router_append_quoted(iree_string_builder_t* builder,
                                               iree_string_view_t value) {
  loom_output_stream_t stream;
  loom_output_stream_for_builder(builder, &stream);
  return loom_json_write_escaped_string(&stream, value);
}

static iree_status_t loom_router_append_canonical(
    iree_string_builder_t* builder, iree_json_value_type_t type,
    iree_string_view_t value);

typedef struct loom_router_canonical_member_t {
  // Unescaped key bytes, borrowed from the object's key storage.
  iree_host_size_t key_offset;
  iree_host_size_t key_length;
  iree_json_value_type_t type;
  iree_string_view_t value;
} loom_router_canonical_member_t;

typedef struct loom_router_canonical_object_t {
  iree_string_builder_t keys;
  loom_router_canonical_member_t* members;
  iree_host_size_t count;
} loom_router_canonical_object_t;

static iree_status_t loom_router_canonical_count(void* self,
                                                 iree_string_view_t key,
                                                 iree_json_value_type_t type,
                                                 iree_string_view_t value) {
  ++((loom_router_canonical_object_t*)self)->count;
  return iree_ok_status();
}

static iree_status_t loom_router_canonical_collect(void* self,
                                                   iree_string_view_t key,
                                                   iree_json_value_type_t type,
                                                   iree_string_view_t value) {
  loom_router_canonical_object_t* object = self;
  loom_router_canonical_member_t* member = &object->members[object->count++];
  member->key_offset = iree_string_builder_size(&object->keys);
  IREE_RETURN_IF_ERROR(loom_router_append_unescaped(&object->keys, key));
  member->key_length =
      iree_string_builder_size(&object->keys) - member->key_offset;
  member->type = type;
  member->value = value;
  return iree_ok_status();
}

static bool loom_router_canonical_precedes(
    const char* keys, const loom_router_canonical_member_t* lhs,
    const loom_router_canonical_member_t* rhs) {
  const iree_host_size_t length =
      lhs->key_length < rhs->key_length ? lhs->key_length : rhs->key_length;
  const int order =
      memcmp(keys + lhs->key_offset, keys + rhs->key_offset, length);
  return order ? order < 0 : lhs->key_length < rhs->key_length;
}

static void loom_router_canonical_sort(loom_router_canonical_object_t* object) {
  const char* keys = iree_string_builder_buffer(&object->keys);
  for (iree_host_size_t i = 1; i < object->count; ++i) {
    const loom_router_canonical_member_t member = object->members[i];
    iree_host_size_t j = i;
    while (j > 0 && loom_router_canonical_precedes(keys, &member,
                                                   &object->members[j - 1])) {
      object->members[j] = object->members[j - 1];
      --j;
    }
    object->members[j] = member;
  }
}

static iree_status_t loom_router_append_canonical_object(
    iree_string_builder_t* builder, iree_string_view_t value) {
  loom_router_canonical_object_t object = {0};
  iree_string_builder_initialize(builder->allocator, &object.keys);
  iree_status_t status = iree_json_enumerate_object_typed(
      value, loom_router_canonical_count, &object);
  const iree_host_size_t count = object.count;
  if (iree_status_is_ok(status) && count) {
    status = iree_allocator_malloc_array(builder->allocator, count,
                                         sizeof(*object.members),
                                         (void**)&object.members);
  }
  if (iree_status_is_ok(status) && count) {
    object.count = 0;
    status = iree_json_enumerate_object_typed(
        value, loom_router_canonical_collect, &object);
  }
  if (iree_status_is_ok(status)) {
    loom_router_canonical_sort(&object);
    status = iree_string_builder_append_cstring(builder, "{");
  }
  for (iree_host_size_t i = 0; i < object.count && iree_status_is_ok(status);
       ++i) {
    const loom_router_canonical_member_t* member = &object.members[i];
    if (i) {
      status = iree_string_builder_append_cstring(builder, ",");
    }
    if (iree_status_is_ok(status)) {
      status = loom_router_append_quoted(
          builder,
          iree_make_string_view(
              iree_string_builder_buffer(&object.keys) + member->key_offset,
              member->key_length));
    }
    if (iree_status_is_ok(status)) {
      status = iree_string_builder_append_cstring(builder, ":");
    }
    if (iree_status_is_ok(status)) {
      status =
          loom_router_append_canonical(builder, member->type, member->value);
    }
  }
  if (iree_status_is_ok(status)) {
    status = iree_string_builder_append_cstring(builder, "}");
  }
  iree_allocator_free(builder->allocator, object.members);
  iree_string_builder_deinitialize(&object.keys);
  return status;
}

static iree_status_t loom_router_canonical_element(void* self,
                                                   iree_host_size_t index,
                                                   iree_json_value_type_t type,
                                                   iree_string_view_t value) {
  iree_string_builder_t* builder = self;
  if (index) {
    IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, ","));
  }
  return loom_router_append_canonical(builder, type, value);
}

static iree_status_t loom_router_append_canonical(
    iree_string_builder_t* builder, iree_json_value_type_t type,
    iree_string_view_t value) {
  switch (type) {
    case IREE_JSON_VALUE_TYPE_STRING: {
      iree_string_builder_t text;
      iree_string_builder_initialize(builder->allocator, &text);
      iree_status_t status = loom_router_append_unescaped(&text, value);
      if (iree_status_is_ok(status)) {
        status =
            loom_router_append_quoted(builder, iree_string_builder_view(&text));
      }
      iree_string_builder_deinitialize(&text);
      return status;
    }
    case IREE_JSON_VALUE_TYPE_OBJECT:
      return loom_router_append_canonical_object(builder, value);
    case IREE_JSON_VALUE_TYPE_ARRAY:
      IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(builder, "["));
      IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
          value, loom_router_canonical_element, builder));
      return iree_string_builder_append_cstring(builder, "]");
    default:
      return iree_string_builder_append_string(builder, value);
  }
}

typedef struct loom_router_chat_t {
  // Text of the message being visited.
  iree_string_builder_t text;
  // First system and user message texts.
  iree_string_builder_t first[2];
  bool found[2];
  iree_host_size_t characters;
} loom_router_chat_t;

static iree_status_t loom_router_chat_message(void* self,
                                              iree_host_size_t index,
                                              iree_json_value_type_t type,
                                              iree_string_view_t value) {
  loom_router_chat_t* chat = self;
  if (type != IREE_JSON_VALUE_TYPE_OBJECT) {
    return iree_ok_status();
  }
  loom_router_json_field_t content;
  IREE_RETURN_IF_ERROR(loom_router_json_field(value, "content", &content));
  iree_string_builder_reset(&chat->text);
  if (content.found && content.type == IREE_JSON_VALUE_TYPE_STRING) {
    IREE_RETURN_IF_ERROR(
        loom_router_append_unescaped(&chat->text, content.value));
  } else if (content.found) {
    IREE_RETURN_IF_ERROR(
        loom_router_append_canonical(&chat->text, content.type, content.value));
  }
  const iree_string_view_t text = iree_string_builder_view(&chat->text);
  chat->characters += iree_unicode_utf8_codepoint_count(text);
  loom_router_json_field_t role;
  IREE_RETURN_IF_ERROR(loom_router_json_field(value, "role", &role));
  if (!role.found || role.type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_ok_status();
  }
  const iree_host_size_t slot =
      iree_string_view_equal(role.value, IREE_SV("system")) ? 0
      : iree_string_view_equal(role.value, IREE_SV("user")) ? 1
                                                            : 2;
  if (slot < 2 && !chat->found[slot]) {
    chat->found[slot] = true;
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_string(&chat->first[slot], text));
  }
  return iree_ok_status();
}

static iree_status_t loom_router_chat_parse(iree_string_view_t body,
                                            loom_router_chat_t* chat,
                                            bool* out_parsed) {
  *out_parsed = false;
  iree_string_view_t object;
  iree_status_t status = iree_json_consume_object(&body, &object);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return iree_ok_status();
  }
  loom_router_json_field_t messages;
  IREE_RETURN_IF_ERROR(loom_router_json_field(object, "messages", &messages));
  if (!messages.found || messages.type != IREE_JSON_VALUE_TYPE_ARRAY) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_json_enumerate_array_typed(
      messages.value, loom_router_chat_message, chat));
  *out_parsed = true;
  return iree_ok_status();
}

static iree_status_t loom_router_chat_key(loom_router_chat_t* chat,
                                          iree_string_builder_t* out_key) {
  iree_string_builder_reset(&chat->text);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(&chat->text, "["));
  for (iree_host_size_t i = 0; i < 2; ++i) {
    if (i) {
      IREE_RETURN_IF_ERROR(
          iree_string_builder_append_cstring(&chat->text, ","));
    }
    IREE_RETURN_IF_ERROR(
        chat->found[i]
            ? loom_router_append_quoted(
                  &chat->text, iree_string_builder_view(&chat->first[i]))
            : iree_string_builder_append_cstring(&chat->text, "null"));
  }
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(&chat->text, "]"));
  const iree_string_view_t blob = iree_string_builder_view(&chat->text);
  loom_sha256_t digest;
  loom_sha256_compute(iree_make_const_byte_span(blob.data, blob.size), &digest);
  IREE_RETURN_IF_ERROR(iree_string_builder_append_cstring(out_key, "h:"));
  for (iree_host_size_t i = 0; i < sizeof(digest.bytes); ++i) {
    IREE_RETURN_IF_ERROR(
        iree_string_builder_append_format(out_key, "%02x", digest.bytes[i]));
  }
  return iree_ok_status();
}

iree_status_t loom_router_chat_identity(iree_string_view_t body,
                                        iree_string_view_t session_id,
                                        iree_string_builder_t* out_key,
                                        int64_t* out_tokens) {
  iree_string_builder_reset(out_key);
  *out_tokens = 0;
  const iree_allocator_t allocator = out_key->allocator;
  loom_router_chat_t chat = {0};
  iree_string_builder_initialize(allocator, &chat.text);
  iree_string_builder_initialize(allocator, &chat.first[0]);
  iree_string_builder_initialize(allocator, &chat.first[1]);
  bool parsed = false;
  iree_status_t status = loom_router_chat_parse(body, &chat, &parsed);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    status = iree_ok_status();
    parsed = false;
  }
  if (parsed) {
    *out_tokens = (int64_t)(chat.characters / 4);
    if (session_id.size) {
      status = iree_string_builder_append_cstring(out_key, "sid:");
      if (iree_status_is_ok(status)) {
        status = iree_string_builder_append_string(out_key, session_id);
      }
    } else {
      status = loom_router_chat_key(&chat, out_key);
    }
  }
  iree_string_builder_deinitialize(&chat.first[1]);
  iree_string_builder_deinitialize(&chat.first[0]);
  iree_string_builder_deinitialize(&chat.text);
  return status;
}

iree_status_t loom_router_body_model(iree_string_view_t body,
                                     iree_string_builder_t* out_model) {
  iree_string_builder_reset(out_model);
  iree_string_view_t object;
  iree_status_t status = iree_json_consume_object(&body, &object);
  loom_router_json_field_t model = {0};
  if (iree_status_is_ok(status)) {
    status = loom_router_json_field(object, "model", &model);
  }
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return iree_ok_status();
  }
  if (!model.found || model.type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_ok_status();
  }
  status = loom_router_append_unescaped(out_model, model.value);
  if (!iree_status_is_ok(status)) {
    iree_string_builder_reset(out_model);
  }
  return status;
}

typedef struct loom_router_status_parser_t {
  loom_router_status_report_t* report;
  char* next_string;
} loom_router_status_parser_t;

static iree_status_t loom_router_status_count(iree_string_view_t object,
                                              const char* key,
                                              iree_host_size_t* out_count) {
  loom_router_json_field_t field;
  IREE_RETURN_IF_ERROR(loom_router_json_field(object, key, &field));
  *out_count = 0;
  if (!field.found) {
    return iree_ok_status();
  }
  uint64_t count = 0;
  iree_status_t status =
      field.type == IREE_JSON_VALUE_TYPE_NUMBER
          ? iree_json_parse_uint64(field.value, &count)
          : iree_status_from_code(IREE_STATUS_INVALID_ARGUMENT);
  if (!iree_status_is_ok(status)) {
    iree_status_ignore(status);
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "status field '%s' must be a nonnegative integer",
                            key);
  }
  *out_count = (iree_host_size_t)count;
  return iree_ok_status();
}

static iree_status_t loom_router_status_phase(iree_string_view_t object,
                                              const char* key,
                                              const char* expected,
                                              bool* out_matches) {
  loom_router_json_field_t field;
  IREE_RETURN_IF_ERROR(loom_router_json_field(object, key, &field));
  *out_matches =
      !field.found ||
      (field.type == IREE_JSON_VALUE_TYPE_STRING &&
       iree_string_view_equal(field.value, iree_make_cstring_view(expected)));
  return iree_ok_status();
}

static iree_status_t loom_router_status_model(void* self,
                                              iree_host_size_t index,
                                              iree_json_value_type_t type,
                                              iree_string_view_t value) {
  loom_router_status_parser_t* parser = self;
  loom_router_status_report_t* report = parser->report;
  loom_router_json_field_t id;
  if (type == IREE_JSON_VALUE_TYPE_OBJECT) {
    IREE_RETURN_IF_ERROR(loom_router_json_field(value, "id", &id));
  }
  if (type != IREE_JSON_VALUE_TYPE_OBJECT || !id.found ||
      id.type != IREE_JSON_VALUE_TYPE_STRING) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "status data[%zu] requires a string 'id'", index);
  }
  loom_router_model_report_t* model = &report->models[report->model_count];
  iree_host_size_t length = 0;
  IREE_RETURN_IF_ERROR(iree_json_unescape_string(id.value, id.value.size,
                                                 parser->next_string, &length));
  model->id = iree_make_string_view(parser->next_string, length);
  parser->next_string += length;
  bool registered = true;
  loom_router_json_field_t loom;
  IREE_RETURN_IF_ERROR(loom_router_json_field(value, "loom", &loom));
  if (loom.found && loom.type == IREE_JSON_VALUE_TYPE_OBJECT) {
    IREE_RETURN_IF_ERROR(loom_router_status_phase(loom.value, "registration",
                                                  "ready", &registered));
  }
  bool open = true;
  loom_router_json_field_t status;
  IREE_RETURN_IF_ERROR(loom_router_json_field(value, "status", &status));
  if (status.found && status.type == IREE_JSON_VALUE_TYPE_OBJECT) {
    IREE_RETURN_IF_ERROR(
        loom_router_status_phase(status.value, "admission", "open", &open));
    static const char* const counts[] = {"queued_requests", "active_requests",
                                         "held_requests"};
    for (iree_host_size_t i = 0; i < IREE_ARRAYSIZE(counts); ++i) {
      iree_host_size_t count = 0;
      IREE_RETURN_IF_ERROR(
          loom_router_status_count(status.value, counts[i], &count));
      report->pending += count;
    }
  }
  model->ready = registered && open;
  ++report->model_count;
  return iree_ok_status();
}

static iree_status_t loom_router_status_decode(
    iree_string_view_t body, loom_router_status_parser_t* parser) {
  loom_router_status_report_t* report = parser->report;
  iree_string_view_t object;
  IREE_RETURN_IF_ERROR(iree_json_consume_object(&body, &object));
  loom_router_json_field_t data;
  IREE_RETURN_IF_ERROR(loom_router_json_field(object, "data", &data));
  if (!data.found || data.type != IREE_JSON_VALUE_TYPE_ARRAY) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "status document requires a 'data' array");
  }
  iree_host_size_t count = 0;
  IREE_RETURN_IF_ERROR(iree_json_array_length(data.value, &count));
  if (count) {
    IREE_RETURN_IF_ERROR(iree_allocator_malloc_array(
        report->host_allocator, count, sizeof(*report->models),
        (void**)&report->models));
  }
  return iree_json_enumerate_array_typed(data.value, loom_router_status_model,
                                         parser);
}

iree_status_t loom_router_status_report_initialize(
    iree_string_view_t body, iree_allocator_t host_allocator,
    loom_router_status_report_t* out_report) {
  *out_report = (loom_router_status_report_t){.host_allocator = host_allocator};
  loom_router_status_parser_t parser = {.report = out_report};
  iree_status_t status = iree_allocator_malloc(host_allocator, body.size + 1,
                                               (void**)&out_report->strings);
  if (iree_status_is_ok(status)) {
    parser.next_string = out_report->strings;
    status = loom_router_status_decode(body, &parser);
  }
  if (!iree_status_is_ok(status)) {
    loom_router_status_report_deinitialize(out_report);
  }
  return status;
}

void loom_router_status_report_deinitialize(
    loom_router_status_report_t* report) {
  iree_allocator_free(report->host_allocator, report->models);
  iree_allocator_free(report->host_allocator, report->strings);
  memset(report, 0, sizeof(*report));
}
